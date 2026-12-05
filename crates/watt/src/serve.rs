//! Serving with nothing but the project's spec JSON and a champion: the same JSONL rows the
//! tape sync writes go in ([`Server::observe_row`]), picks with their exact logging
//! propensities come out, sampled as training's off-policy scoring expects (ε-greedy around the
//! champion's argmax, ε = the spec's `explore_eps`, `0` when unset). No project code.
//!
//! ```ignore
//! use watt::serve::Server;
//! use watt::Rng;
//!
//! let server = Server::new(&std::fs::read_to_string("spec.json")?, &std::fs::read("champion.safetensors")?)?;
//! let mut rng = Rng::from_seed(seed);
//! for line in rows { server.observe_row(line)?; }   // every row, as the tape sync writes it
//!
//! // An act: log `index` as the choice and `propensity` in the act's propensity field.
//! if let Some(c) = server.choose("my_act", entity, &mut rng) { /* apply c.index, log c.propensity */ }
//! // A rank head: the decision row and its feasible candidate rows; log the propensity on the pick.
//! match server.rank("my_rank", Some(want_row), &offer_rows, &mut rng)? {
//!     Some((k, propensity)) => { /* place offer_rows[k], log propensity */ }
//!     None => { /* no champion score: the hand rule */ }
//! }
//! server.install(&new_champion_bytes)?;                 // hot reload
//! ```

use watt_rl_sdk::event::DynEvent;
use watt_rl_sdk::meta_rank::{sample_factored, FactoredDraw};
use watt_rl_sdk::mind::{Act, Mind};
use watt_rl_sdk::schema::spec::{ActDef, ProjectSpec, RowFormat};
use watt_rl_sdk::{epsilon_greedy, rank_propose, Rng};

use crate::rows::parse_row;

/// Entity states a [`Server::new`] holds.
pub const DEFAULT_MAX_ENTITIES: usize = 1 << 16;

/// One act's pick: the choice and the probability the sampling gave it (log it as the act's
/// propensity).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Choice {
    pub index: usize,
    pub propensity: f64,
}

/// A [`Mind`] fed spec-format rows (see the module docs).
pub struct Server {
    spec: ProjectSpec,
    fmt: RowFormat,
    eps: f64,
    mind: Mind,
}

impl Server {
    /// [`Self::with_capacity`] holding [`DEFAULT_MAX_ENTITIES`] entity states.
    ///
    /// # Errors
    /// See [`Self::with_capacity`].
    pub fn new(spec_json: &str, champion: &[u8]) -> Result<Self, String> {
        Self::with_capacity(spec_json, champion, DEFAULT_MAX_ENTITIES)
    }

    /// Serve `champion` (trained on this spec) on rows of the spec in `spec_json`.
    ///
    /// # Errors
    /// A bad spec, one without a row format, or a champion that does not match it.
    pub fn with_capacity(spec_json: &str, champion: &[u8], max: usize) -> Result<Self, String> {
        let spec = ProjectSpec::from_json(spec_json).map_err(|e| format!("{e:?}"))?;
        let fmt = spec.rows.clone().ok_or("the spec declares no row format")?;
        let mind = Mind::new(&spec, &spec, champion, max).map_err(|e| e.to_string())?;
        let eps = spec.explore_eps.unwrap_or(0.0);
        Ok(Self {
            spec,
            fmt,
            eps,
            mind,
        })
    }

    /// Parse one row; a global record steps the global tier.
    fn parse(&self, line: &str) -> Result<DynEvent, String> {
        parse_row(&self.spec, &self.fmt, line)
    }

    /// Step the row's entity (or the global tier) with one row, as the tape sync writes it.
    ///
    /// # Errors
    /// A bad row, or a kind the champion does not know.
    pub fn observe_row(&self, line: &str) -> Result<(), String> {
        let ev = self.parse(line)?;
        let r = if ev.global {
            self.mind.observe_global(&ev)
        } else {
            self.mind.observe(&ev)
        };
        r.map_err(|e| e.to_string())
    }

    fn act(&self, name: &str) -> Option<(&ActDef, Act)> {
        let def = self.spec.acts.iter().find(|a| a.name == name)?;
        Some((def, self.mind.act(name)?))
    }

    /// Pick a choice of the single-discrete act `act` for `entity`: the champion's argmax
    /// ([`Mind::choose`]), uniform with probability ε. `None` for an unknown or factored act
    /// ([`Self::choose_factored`]) or an entity the champion has not seen. 0 allocations.
    #[must_use]
    pub fn choose(&self, act: &str, entity: u64, rng: &mut Rng) -> Option<Choice> {
        let (def, a) = self.act(act)?;
        if !def.factors.is_empty() {
            return None;
        }
        let best = self.mind.choose(a, entity, &mut [])?;
        let (index, propensity) = epsilon_greedy(usize::from(best), def.width(), self.eps, rng)?;
        Some(Choice { index, propensity })
    }

    /// Pick every factor of the factored act `act` for `entity`, one factor at a time
    /// ([`sample_factored`]): the per-factor choices, each factor's propensity (log them in the
    /// factors' propensity fields) and their product. `None` as for [`Self::choose`].
    #[must_use]
    pub fn choose_factored(&self, act: &str, entity: u64, rng: &mut Rng) -> Option<FactoredDraw> {
        let (def, a) = self.act(act)?;
        if def.factors.is_empty() {
            return None;
        }
        let mut scores = vec![0.0; def.width()];
        self.mind.choose(a, entity, &mut scores)?;
        let mut rest = scores.as_slice();
        let per: Vec<&[f32]> = (def.factors.iter())
            .map(|f| {
                let (s, r) = rest.split_at(f.choices.len());
                rest = r;
                s
            })
            .collect();
        Some(sample_factored(&per, self.eps, rng, |_, c, _| c))
    }

    /// The policy probabilities of `act` for `entity` into `out` ([`Mind::probs`]); returns the
    /// number of choices. 0 allocations.
    #[must_use]
    pub fn probs(&self, act: &str, entity: u64, out: &mut [f32]) -> Option<usize> {
        self.mind.probs(self.mind.act(act)?, entity, out)
    }

    /// Propose one of `offer_rows` with the rank head `head` ([`rank_propose`] at ε), after
    /// observing `want_row` (the decision) when given. `Ok(None)`: an unknown head, no offers
    /// or no finite score (use the hand rule).
    ///
    /// # Errors
    /// A bad row, or a policy step that fails.
    pub fn rank(
        &self,
        head: &str,
        want_row: Option<&str>,
        offer_rows: &[&str],
        rng: &mut Rng,
    ) -> Result<Option<(usize, f64)>, String> {
        let Some(h) = self.mind.head(head) else {
            return Ok(None);
        };
        let want = want_row.map(|w| self.parse(w)).transpose()?;
        let offers = offer_rows
            .iter()
            .map(|r| self.parse(r))
            .collect::<Result<Vec<_>, _>>()?;
        rank_propose(&self.mind, want.as_ref(), &offers, h, self.eps, rng)
            .map_err(|e| e.to_string())
    }

    /// Swap in a new champion trained on this spec (every entity state restarts); returns the
    /// generation now serving.
    ///
    /// # Errors
    /// A bad checkpoint, or one that does not match the spec.
    pub fn install(&self, champion: &[u8]) -> Result<u64, String> {
        self.mind
            .install(&self.spec, champion, None)
            .map_err(|e| e.to_string())
    }

    /// The runtime, for anything this wrapper does not cover.
    #[must_use]
    pub fn mind(&self) -> &Mind {
        &self.mind
    }
}
