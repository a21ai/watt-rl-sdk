//! Posts control-plane events to Watt when they happen (never on a timer), retrying transient
//! `429`/`5xx`/transport failures and failing loudly on any error.

use watt_rl_sdk::wire::{CapabilityManifest, ChampionInstalled, DatasetEvent, LedgerRow};

use crate::auth::WattConfig;

/// Minimal project/model summary returned by `GET /v1/projects`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectSummary {
    pub project: String,
    pub model: String,
}

/// Watt control-plane client.
#[derive(Debug, Clone)]
pub struct WattControlClient {
    agent: ureq::Agent,
    base_url: String,
    auth_header: String,
}

impl WattControlClient {
    /// Client for `cfg`.
    #[must_use]
    pub fn new(cfg: &WattConfig) -> Self {
        Self {
            agent: cfg.agent(),
            base_url: cfg.base_url.clone(),
            auth_header: format!("Bearer {}", cfg.api_key),
        }
    }

    fn post(&self, endpoint: &str, body: &str) -> Result<(), String> {
        const POST_BACKOFF_MS: [u64; 3] = [200, 600, 1500];
        let url = format!("{}{endpoint}", self.base_url);
        crate::dataset::with_retry(&format!("POST {endpoint}"), &POST_BACKOFF_MS, || {
            Ok(self
                .agent
                .post(&url)
                .set("Authorization", &self.auth_header)
                .set("Content-Type", "application/json")
                .send_string(body)
                .map(drop))
        })
    }

    /// # Errors
    /// Invalid manifest, HTTP errors, or transport failures.
    pub fn post_manifest(&self, m: &CapabilityManifest) -> Result<(), String> {
        m.validate().map_err(|e| e.to_string())?;
        self.post("/v1/rl/manifest", &m.to_json())
    }

    /// # Errors
    /// See [`Self::post_manifest`].
    pub fn post_champion_installed(&self, e: &ChampionInstalled) -> Result<(), String> {
        e.validate().map_err(|e| e.to_string())?;
        self.post("/v1/rl/champions", &e.to_json())
    }

    /// The project's ledger as Watt stores it (`GET /v1/projects/{p}/experiments`).
    ///
    /// # Errors
    /// Transport/HTTP errors or rows that fail the strict contract.
    pub fn fetch_ledger(
        &self,
        project: &str,
        model: Option<&str>,
    ) -> Result<Vec<LedgerRow>, String> {
        let body = self
            .get(&format!("/v1/projects/{project}/experiments"), model)?
            .unwrap_or_else(|| "[]".to_string());
        watt_rl_sdk::wire::parse_ledger_rows(&body).map_err(|e| e.to_string())
    }

    /// Every project model Watt knows (`GET /v1/projects`, `{ project, model }` each).
    ///
    /// # Errors
    /// Transport/HTTP errors or entries missing `project` / `model` strings.
    pub fn fetch_projects(&self) -> Result<Vec<ProjectSummary>, String> {
        use watt_rl_sdk::schema::json::{parse, Value};
        let body = self
            .get("/v1/projects", None)?
            .unwrap_or_else(|| "[]".to_string());
        let v = parse(&body).map_err(|e| format!("GET /v1/projects: {e}"))?;
        let Value::Arr(items) = &v else {
            return Err("GET /v1/projects: expected a JSON array".into());
        };
        items
            .iter()
            .enumerate()
            .map(|(i, item)| {
                let Value::Obj(fields) = item else {
                    return Err(format!("GET /v1/projects[{i}]: expected a JSON object"));
                };
                let str_field = |name: &str| {
                    fields
                        .iter()
                        .find(|(k, _)| k == name)
                        .and_then(|(_, v)| match v {
                            Value::Str(s) => Some(s.clone()),
                            _ => None,
                        })
                        .ok_or_else(|| {
                            format!("GET /v1/projects[{i}]: missing string field `{name}`")
                        })
                };
                Ok(ProjectSummary {
                    project: str_field("project")?,
                    model: str_field("model")?,
                })
            })
            .collect()
    }

    /// The ledgers of every project model ([`Self::fetch_projects`] then
    /// [`Self::fetch_ledger`] each), for fleet-wide meta-learning.
    ///
    /// # Errors
    /// See [`Self::fetch_projects`] and [`Self::fetch_ledger`].
    pub fn fetch_all_ledgers(&self) -> Result<Vec<LedgerRow>, String> {
        let mut rows = Vec::new();
        for p in self.fetch_projects()? {
            rows.extend(self.fetch_ledger(&p.project, Some(&p.model))?);
        }
        Ok(rows)
    }

    /// `GET {path}?model=`: `Ok(None)` on 404.
    fn get(&self, path: &str, model: Option<&str>) -> Result<Option<String>, String> {
        let mut url = format!("{}{path}", self.base_url);
        if let Some(m) = model {
            url.push_str("?model=");
            crate::dataset::push_pct_encoded(&mut url, m);
        }
        match self
            .agent
            .get(&url)
            .set("Authorization", &self.auth_header)
            .call()
        {
            // Not `into_string`: it refuses bodies over 10 MB, and a long ledger is bigger.
            Ok(resp) => {
                let mut body = String::new();
                std::io::Read::read_to_string(&mut resp.into_reader(), &mut body)
                    .map(|_| Some(body))
                    .map_err(|e| format!("GET {url}: read: {e}"))
            }
            Err(ureq::Error::Status(404, _)) => Ok(None),
            Err(e) => Err(crate::auth::format_ureq_error(&format!("GET {url}"), e)),
        }
    }

    /// # Errors
    /// See [`Self::post_manifest`].
    pub fn post_dataset(&self, e: &DatasetEvent) -> Result<(), String> {
        e.validate().map_err(|e| e.to_string())?;
        self.post("/v1/rl/datasets", &e.to_json())
    }

    /// The latest spec stored for `model` of `project` (`GET /v1/projects/{p}/spec?model=M`):
    /// the one a `watt-rl spec push` or a sync posted last. `None` when Watt has none.
    ///
    /// # Errors
    /// Transport/HTTP errors or a spec that fails the strict contract.
    pub fn fetch_spec(
        &self,
        project: &str,
        model: &str,
    ) -> Result<Option<watt_rl_sdk::schema::spec::ProjectSpec>, String> {
        self.get(&format!("/v1/projects/{project}/spec"), Some(model))?
            .map(|body| {
                watt_rl_sdk::schema::spec::ProjectSpec::from_json(&body)
                    .map_err(|e| format!("{project}/{model} spec: {e}"))
            })
            .transpose()
    }

    /// Post the project spec (`POST /v1/rl/specs`); Watt stores it by `version_id`.
    ///
    /// # Errors
    /// See [`Self::post_manifest`].
    pub fn post_spec(&self, s: &watt_rl_sdk::schema::spec::ProjectSpec) -> Result<(), String> {
        s.validate().map_err(|e| e.to_string())?;
        self.post("/v1/rl/specs", &s.to_json())
    }
}
