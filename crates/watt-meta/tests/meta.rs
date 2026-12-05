//! watt-meta builds from the synthetic ledger, every head labels, and each outcome's live path
//! is the heuristic planner.
use watt::ledger::{runs, synthetic, Kind, Run};
use watt::{value, HeadLabels, Project};
use watt_rl_sdk::meta_rank::Available;

/// Every knob available: the draws as before availability gated them.
const SIM: Available = Available { simulator: true };

#[test]
fn builds_and_every_head_labels() {
    let ev = runs(&synthetic());
    let dir = std::env::temp_dir().join(format!("watt_meta_{}", std::process::id()));
    let (spec, tape) = watt_meta::project(&ev).build_local(&dir).unwrap();
    assert_eq!(
        spec.head_names(),
        [
            "beats_incumbent",
            "beats_incumbent_in_flight",
            "margin",
            "next_config"
        ]
    );
    // Pinned: grammar additions must not move existing specs. Moved from b052b2f40c42c4e7 by
    // the heuristic live fields, `propensity` and the re-added `next_config` act; then from
    // bca2e5af17d33873 by `beats_incumbent` (replacing `promoted`) and the `Beat` event kind;
    // then from 9c9283c202dfe0bd by the fair baselines: the `heuristic_p_beats` event field
    // (`beats_incumbent`'s live path, was `heuristic_p_beat`) and `heuristic_elo_gain`
    // (`elo_gain`'s, E[label], replacing `heuristic_elo`); then from 8ee1e89403d84de8 by the
    // 1 s latency budget (was 50 ms: every full model was a teacher, only students promoted);
    // then from f34c93dca1f1f654 by the dense `margin` head (replacing `elo_gain`, ~always 0
    // so never judged: friction #42) and the `margin` / `heuristic_margin` event fields
    // (appended after `next`: the other slots never move); then from e5a08da8ee35f729 by the
    // `EpochEnd` kind with its four curve slots (`epoch`, `train_loss`, `val_metric`,
    // `wall_ms`, appended after `heuristic_margin`) and the `beats_incumbent_in_flight` head
    // (the beat judged at every `EpochEnd`); then from b1a8f78c6a668ee7 by `target_only` on the
    // label, live-path and propensity fields (`elo_delta`, `elo_per_gpu_min`, `score`,
    // `heuristic_p_beats`, `heuristic_elo_gain`, `propensity`, `margin`, `heuristic_margin`):
    // on the tape, no model input column (docs/INPUT_LAYOUT.md). The tape layout (slots) is
    // unchanged; the model input shrinks from 35 to 27 columns. Then from db0dc64649a846d9 by
    // `heuristic_p_beat` (the planner's P(promotion)) becoming `target_only` too: no heuristic
    // field is a model input (27 to 26 columns, slots unchanged). The per-candidate entities
    // (`<model>#<candidate>`, the model as `#[watt(group)]`: one decision point per job) are
    // not in the spec (an entity / group id has no slot) and move nothing by themselves. Then
    // from 97a675df6d1b0ff3 by the `RunEnded` kind (appended last: the other kind indices never
    // move) and every window closing at it (`until(RunEnded)`, was `until(RunStarted)`: a
    // candidate name that never recurred and a model's last run were never labelled). Then
    // from fcee3764c6b03717 by `.explore(0.3)`: the planner's sweep epsilon as data
    // (`explore_eps`); tape and heads unchanged. Then from ca819e6f5a13fd4e by the next_config
    // reward: Elo gain only (elo_delta, was elo_per_gpu_min: GPU minutes are not comparable
    // across hardware; owner's reward). Then from 626767a0867388dd by the run context: the
    // `dataset_span_ms` slot (a model input, appended after `wall_ms`: 35 to 36 slots, 26 to 27
    // columns) and the `text` field, CONTEXT_DIM (160) wide: the raw identifiers `node`,
    // `device`, `spec_version`, `trainer_build`, `simulator` as a hashed code
    // (`meta_rank::context_embedding`). The text width is fixed, so this spec is the same
    // whether or not the history carries any context (checked below). Then from
    // 6e787e8851ff3be7 by the `sim` bool slot (simulator training, the planner's `Feature::Sim`
    // candidate; a model input appended after `dataset_span_ms`: 36 to 37 slots, 27 to 28
    // columns). Then from 96e49d307237d456 by the factored `next_config` act (was the 5-way
    // `next` change menu): one factor per config knob (`pick_arch`, `pick_hidden`,
    // `pick_layers`, `pick_epochs`, `pick_lr`, `pick_moe_experts`, `pick_attn_every`,
    // `pick_distill`, `pick_sim`: category fields appended last, 33 slots: 37 to 70 slots and
    // 28 to 61 columns; masked out of the input at the decision), 56 700 joint choices. Then
    // from 2acb289e6af89842 by the `RunProposed` kind (appended last: the other kind indices
    // never move) and `next_config` deciding there (was `RunStarted`, whose raw config knobs
    // were model inputs: the act read its own choice). Slots, columns and outcome heads are
    // unchanged. Then from db2f408f7f1eb2b4 by per-factor IPS for `next_config` (the joint
    // IPS matched 0 of 199 lockbox decisions: never judged): the 9 `pick_<knob>_p` per-factor
    // propensity fields (numbers appended last, targets: 70 to 79 slots, 61 columns unchanged)
    // and each factor's `propensity` naming its own.
    // Then from fc6f99456acee2cf by the next_config reward: `margin` (the dense form of Elo
    // gain: the job's lockbox margin over the incumbent, closed at RunEnded; owner's reward,
    // was elo_delta, zero except on promotions).
    // Then from 27fa61e57e5a8a0c by the `pick_act_teacher` factor (the act teacher off/on,
    // `wt02.no_act_teacher`; a category field and its `pick_act_teacher_p` propensity target,
    // appended last: 79 to 82 slots, 61 to 63 columns), 113 400 joint choices: past the u16
    // joint index, so the trainer must advertise `spec::WIDE_JOINT_INDEX`.
    // Then from d98033b1f9da75a7 by removing `next` (the hand-derived change from the model's
    // previous run, a 5-way category input: 82 to 77 slots, 63 to 58 columns). No head read it.
    // Then from 10edbdea836b1948 by dropping `.explore(0.3)`: Meta proposes by drawing from its
    // own policy (`meta_rank::Proposer`), so the spec carries no `explore_eps`; tape and heads
    // unchanged.
    assert_eq!(spec.version_id(), "dde56a354961d325");
    assert_eq!(spec.explore_eps, None);
    assert_eq!((spec.events.obs_dim, spec.input_schema().dim), (77, 58));
    assert!(spec.events.fields.iter().all(|f| f.name != "next"));
    for f in &spec.acts[0].factors {
        assert_eq!(
            f.propensity.as_deref(),
            Some(format!("{}_p", f.field).as_str())
        );
    }
    assert_eq!(
        spec.events.emb_dim as usize,
        watt_rl_sdk::meta_rank::CONTEXT_DIM
    );
    let mut with_context = synthetic();
    for r in &mut with_context {
        r.node = Some("aspen-005".into());
        r.trainer_build = Some("b1".into());
        r.dataset_span_ms = Some(86_400_000);
    }
    let dir2 = dir.join("context");
    let (ctx_spec, _) = watt_meta::project(&runs(&with_context))
        .build_local(&dir2)
        .unwrap();
    assert_eq!(ctx_spec.version_id(), spec.version_id());
    assert!(
        spec.target_warnings().is_empty(),
        "{:?}",
        spec.target_warnings()
    );
    let live: Vec<Option<&str>> = spec.outcomes.iter().map(|o| o.live.as_deref()).collect();
    assert_eq!(
        live,
        [
            Some("heuristic_p_beats"),
            Some("heuristic_p_beats"),
            Some("heuristic_margin")
        ]
    );
    assert_eq!(spec.acts[0].propensity.as_deref(), Some("propensity"));
    let counts = watt::label_counts(&spec, &ev, tape.last_ts_ms).unwrap();
    assert!(
        counts.iter().all(|n| *n > 0),
        "labelled per head: {counts:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Labels off the most common value, over every entity.
fn off_mode(labels: &[(u64, Vec<HeadLabels>)], head: usize) -> (usize, usize) {
    let mut all: Vec<u32> = Vec::new();
    for (_, heads) in labels {
        let HeadLabels::Outcome(l) = &heads[head] else {
            panic!("outcome head")
        };
        all.extend(l.iter().flatten().map(|v| v.to_bits()));
    }
    all.sort_unstable();
    let mode = all
        .chunk_by(|a, b| a == b)
        .map(<[u32]>::len)
        .max()
        .unwrap_or(0);
    (all.len() - mode, all.len())
}

/// The old `elo_gain` head next to `margin`, on the same events.
fn both(runs: &[Run]) -> Project<&[Run]> {
    let until = |v: watt::Outcome| v.until(Kind::RunEnded).at(Kind::RunStarted);
    Project::new("meta-both", "Both")
        .events(runs)
        .outcome(
            "elo_gain",
            until(value("elo_delta").sum()).live("heuristic_elo_gain"),
        )
        .outcome(
            "margin",
            until(value("margin").sum()).live("heuristic_margin"),
        )
}

#[test]
fn margin_is_dense_where_elo_gain_is_not() {
    let ev = runs(&synthetic());
    let dir = std::env::temp_dir().join(format!("watt_meta_dense_{}", std::process::id()));
    let (spec, tape) = both(&ev).build_local(&dir).unwrap();
    let labels = watt::labels(&spec, &ev, tape.last_ts_ms).unwrap();
    let (elo_off, elo_n) = off_mode(&labels, 0);
    let (margin_off, margin_n) = off_mode(&labels, 1);
    println!("elo_gain {elo_off}/{elo_n} off the mode, margin {margin_off}/{margin_n}");
    assert!(margin_off >= 30, "margin: {margin_off} of {margin_n}");
    assert!(
        margin_off > elo_off,
        "elo_gain {elo_off}, margin {margin_off}"
    );
    // The label is the verdict's margin: positive exactly for the runs whose job beat (the
    // `Beat` after the verdict reads as 0 and adds nothing).
    let positive: usize = labels
        .iter()
        .map(|(_, heads)| match &heads[1] {
            HeadLabels::Outcome(l) => l.iter().flatten().filter(|v| **v > 0.0).count(),
            _ => 0,
        })
        .sum();
    // Every finished run closes at its own `RunEnded` (an entity's last run included), so
    // every `Beat` is in exactly one labelled window.
    let beats = ev.iter().filter(|e| e.kind == Kind::Beat).count();
    assert!(beats > 0);
    assert_eq!(positive, beats);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `beats_incumbent_in_flight`: every `EpochEnd` of a run (and nothing else) carries that run's
/// beat, so it holds as many labels as there are closed runs' curve points.
#[test]
fn in_flight_head_labels_every_epoch_with_its_runs_beat() {
    let ev = runs(&synthetic());
    let dir = std::env::temp_dir().join(format!("watt_meta_flight_{}", std::process::id()));
    let (spec, tape) = watt_meta::project(&ev).build_local(&dir).unwrap();
    let labels = watt::labels(&spec, &ev, tape.last_ts_ms).unwrap();
    let mut checked = 0;
    for (entity, heads) in &labels {
        let HeadLabels::Outcome(l) = &heads[1] else {
            panic!("outcome head")
        };
        let mine: Vec<&Run> = ev
            .iter()
            .filter(|e| watt::Event::entity(*e) == *entity)
            .collect();
        for (i, (e, l)) in mine.iter().zip(l).enumerate() {
            let rest = &mine[i + 1..];
            // Every run here is finished: each `EpochEnd` has its run's `RunEnded` ahead.
            let end = rest.iter().position(|n| n.kind == Kind::RunEnded);
            match (e.kind, end) {
                (Kind::EpochEnd, Some(n)) => {
                    let beat = rest[..n].iter().any(|n| n.kind == Kind::Beat);
                    assert_eq!(*l, Some(f32::from(u8::from(beat))));
                    checked += 1;
                }
                (Kind::EpochEnd, None) => panic!("an EpochEnd outside a finished run"),
                _ => assert_eq!(*l, None, "only EpochEnd is its decision point"),
            }
        }
    }
    assert!(checked > 900, "{checked}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// (d) A Gen-2-shaped Meta champion (pinned fixture): trained on the 29-slot ledger stream (no
/// `margin` / `heuristic_margin`, no curve fields, no `Beat` / `EpochEnd` kinds, no targets),
/// a checkpoint from before the embedded input schema. On today's tape (35 slots, 27 model
/// inputs) it loads, serves bit-identically on the fields it knows, refuses only the kinds it
/// never saw, rescores, and ranks planner candidates.
#[test]
fn a_gen2_shaped_champion_serves_todays_tape_bit_identically() {
    use watt::ledger::PickArch::{Auto, DeltaNet, MinGru};
    use watt::{occurs, Event};
    use watt_rl_sdk::mind::{synthetic_champion, Mind};
    use watt_rl_sdk::schema::score::{SlotEvent, TapeEvent};

    let rows = synthetic();
    let ev = runs(&rows);
    let dir = std::env::temp_dir().join(format!("watt_meta_gen2_{}", std::process::id()));
    let (now, _) = watt_meta::project(&ev).build_local(&dir).unwrap();
    let until = |v: watt::Outcome| v.until(Kind::RunStarted).at(Kind::RunStarted);
    let (mut gen2, _) = Project::new("watt-meta", "Meta")
        .events(&ev[..])
        .outcome(
            "promoted",
            occurs(Kind::Promoted)
                .until(Kind::RunStarted)
                .at(Kind::RunStarted)
                .live("heuristic_p_beat"),
        )
        .outcome(
            "elo_gain",
            until(value("elo_delta").sum()).live("heuristic_elo_gain"),
        )
        .act(
            "next_config",
            Kind::RunStarted,
            // Gen 2's act read the `next` change menu, a field `Run` no longer has: built on
            // `pick_arch`, then given Gen 2's `next` field and choices below.
            "pick_arch",
            &[MinGru, DeltaNet, Auto],
            value("elo_per_gpu_min").sum().until(Kind::RunStarted),
        )
        .propensity("propensity")
        .build_local(&dir)
        .unwrap();
    // The Gen-2 stream: today's minus what came after, every field an input.
    let later = [
        "margin",
        "heuristic_margin",
        "epoch",
        "train_loss",
        "val_metric",
        "wall_ms",
        "dataset_span_ms",
        "sim",
        "text",
    ];
    let e = &mut gen2.events;
    // Gen 2 read no text (the run context came later).
    e.emb_dim = 0;
    e.kinds
        .retain(|k| !["Beat", "EpochEnd", "RunEnded", "RunProposed"].contains(&k.as_str()));
    e.fields
        .retain(|f| !later.contains(&f.name.as_str()) && !f.name.starts_with("pick_"));
    // Gen 2's `next` input (the hand-derived change from the model's previous run, removed
    // from `Run`) right after `propensity`, its slot as it was; its act chose over it.
    let menu = ["Bigger", "Smaller", "SameMoreEpochs", "MoeOn", "SwaOff"].map(String::from);
    let at = e
        .fields
        .iter()
        .position(|f| f.name == "propensity")
        .unwrap()
        + 1;
    let mut next = e.fields[at - 1].clone();
    (next.name, next.ty, next.width) = (
        "next".into(),
        watt_rl_sdk::schema::spec::FieldType::Category,
        5,
    );
    next.variants = menu.to_vec();
    e.fields.insert(at, next);
    (gen2.acts[0].field, gen2.acts[0].choices) = ("next".into(), menu.to_vec());
    let e = &mut gen2.events;
    let mut slot = 0;
    for f in e
        .fields
        .iter_mut()
        .filter(|f| f.width > 0 && f.name != "text")
    {
        f.target_only = None;
        f.slot = slot;
        slot += f.width;
    }
    e.obs_dim = slot;
    gen2.validate().unwrap();
    assert_eq!((gen2.events.obs_dim, gen2.input_schema().dim), (29, 29));
    // Pinned: the fixture spec itself must not drift. Moved from 26ca3c54116f9fe9 only by
    // today's `schema_hash` it copies (the appended `RunEnded` kind); kinds, slots and heads
    // are unchanged. Then from 8cd64737f29da270 only by today's `schema_hash` (the appended
    // `dataset_span_ms` field; the fixture drops it and the `text` field: Gen 2 read neither).
    // Then from 10a198217a16173d only by today's `schema_hash` (the appended `sim` field,
    // dropped here too). Then from cb3d4af01b599744 only by today's `schema_hash` (the appended
    // `pick_*` choice fields of the factored `next_config`, dropped here too). Then from
    // 96b5667c71c2adf0 only by today's `schema_hash` (the appended `RunProposed` kind, dropped
    // here too). Then from 19454441c61b1166 only by today's `schema_hash` (the appended
    // `pick_<knob>_p` per-factor propensity fields, dropped here too). Then from
    // 4cd1e573815d7f0c only by today's `schema_hash` (the appended `pick_act_teacher` and
    // `pick_act_teacher_p` fields, dropped here too). Then from 0480146cbaaa57ed only by
    // today's `schema_hash` (`next` removed from `Run`; the fixture adds it back as Gen 2 had
    // it: with the old `schema_hash` 6be55d7d02ad4114 it is 0480146cbaaa57ed again).
    assert_eq!(gen2.version_id(), "f8f835d096a7c267");
    let legacy = (
        watt_rl_sdk::schema::export::INPUT_SCHEMA.to_string(),
        String::new(),
    );
    let champion = synthetic_champion(&gen2, &[legacy]);

    // Reference: the champion on its own 29-slot layout, slots copied by name by hand.
    let old_slots = |r: &Run| -> Option<(u16, Vec<f32>)> {
        let mut x = vec![0.0f32; now.events.obs_dim as usize];
        r.encode(&mut x);
        let k = gen2
            .events
            .kinds
            .iter()
            .position(|k| *k == now.events.kinds[usize::from(r.kind())])?;
        let mut y = vec![0.0f32; 29];
        // A field today's tape lacks (`next`) stays 0: missing, as the gather reads it.
        for f in &gen2.events.fields {
            let Some(g) = now.events.fields.iter().find(|g| g.name == f.name) else {
                continue;
            };
            let (a, b, w) = (f.slot as usize, g.slot as usize, f.width as usize);
            y[a..a + w].copy_from_slice(&x[b..b + w]);
        }
        Some((u16::try_from(k).unwrap(), y))
    };
    let old = Mind::new(&gen2, &gen2, &champion, 64).unwrap();
    let new = Mind::new(&now, &gen2, &champion, 64).unwrap();
    let heads = ["promoted", "elo_gain"].map(|h| (old.head(h).unwrap(), new.head(h).unwrap()));
    let acts = (
        old.act("next_config").unwrap(),
        new.act("next_config").unwrap(),
    );
    let (mut served, mut refused) = (0, 0);
    let (mut a, mut b) = ([0.0f32; 5], [0.0f32; 5]);
    for r in &ev {
        let Some((kind, slots)) = old_slots(r) else {
            assert!(
                new.observe(r).is_err(),
                "{:?} is a kind Gen 2 never saw",
                r.kind
            );
            refused += 1;
            continue;
        };
        let o = watt_rl_sdk::event::DynEvent::new(
            &gen2.events,
            r.entity(),
            r.ts_ms,
            &gen2.events.kinds[usize::from(kind)],
            &[],
        )
        .unwrap();
        old.observe(&Slots(o, slots)).unwrap();
        new.observe(r).unwrap();
        for (ho, hn) in heads {
            let (po, pn) = (old.p(ho, r.entity()), new.p(hn, r.entity()));
            assert_eq!(po.map(f32::to_bits), pn.map(f32::to_bits));
        }
        assert_eq!(
            old.choose(acts.0, r.entity(), &mut a),
            new.choose(acts.1, r.entity(), &mut b)
        );
        assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
        served += 1;
    }
    assert!(
        served > 100 && refused > 0,
        "served {served}, refused {refused}"
    );

    // Rescored on today's lockbox: shared heads by name, today's heads are new.
    let feats: Vec<Vec<f32>> = ev
        .iter()
        .map(|r| {
            let mut x = vec![0.0f32; now.events.obs_dim as usize];
            r.encode(&mut x);
            x
        })
        .collect();
    let lockbox: Vec<TapeEvent<'_>> = ev
        .iter()
        .zip(&feats)
        .map(|(r, x)| TapeEvent {
            tenant: watt_rl_sdk::mind::tenant_id(r.entity()),
            group: None,
            global: false,
            event: SlotEvent {
                schema: &now.events,
                kind: r.kind(),
                ts_ms: r.ts_ms,
                features: x,
            },
        })
        .collect();
    let rs = watt_rl_sdk::rescore::champion_rescore(&gen2, &champion, &now, &lockbox, &[]).unwrap();
    assert_eq!(rs.unread, refused);
    // `next_config` is factored today (was Gen 2's 5-way menu): a new head, never compared
    // with the menu.
    assert_eq!(
        rs.map.added,
        [
            "beats_incumbent",
            "beats_incumbent_in_flight",
            "margin",
            "next_config"
        ]
    );
    assert!(
        rs.heads[3].is_none(),
        "the factored next_config is a new head"
    );

    // The planner's Meta ranking on today's stream.
    let mut cand = watt_rl_sdk::planner::ConfigFeatures::unknown("wt02", Some(90_000));
    (cand.arch, cand.hidden, cand.layers) = (Some("mingru".into()), Some(128), Some(4));
    let s = watt::ledger::meta_scores(&now, &gen2, &champion, &rows, "p-a/Alpha", &[cand]).unwrap();
    assert!(s[0].is_finite(), "{s:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A Gen-2-layout event: `DynEvent` metadata with its 29 slots.
struct Slots(watt_rl_sdk::event::DynEvent, Vec<f32>);

impl watt::Event for Slots {
    const FIELDS: &'static [watt_rl_sdk::event::FieldDesc] = &[];
    const KINDS: &'static [&'static str] = &[];
    const OBS_DIM: usize = usize::MAX;
    fn entity(&self) -> u64 {
        self.0.entity
    }
    fn ts_ms(&self) -> i64 {
        self.0.ts_ms
    }
    fn kind(&self) -> u16 {
        self.0.kind
    }
    fn encode(&self, slot: &mut [f32]) {
        slot.fill(0.0);
        slot[..self.1.len()].copy_from_slice(&self.1);
    }
    fn text(&self) -> Option<(f32, &[i8])> {
        None
    }
}

/// `next_config` is factored over the raw knobs: each finished run's label is its own knobs'
/// bins (one choice per factor, by name) and its Elo gain, with the planner's propensity.
#[test]
fn factored_next_config_labels_are_each_runs_own_bins_and_margin() {
    use watt::Category;
    let ev = runs(&synthetic());
    let dir = std::env::temp_dir().join(format!("watt_meta_factored_{}", std::process::id()));
    let (spec, tape) = watt_meta::project(&ev).build_local(&dir).unwrap();
    let act = &spec.acts[0];
    let fields: Vec<&str> = act.factors.iter().map(|f| f.field.as_str()).collect();
    assert_eq!(
        fields,
        [
            "pick_arch",
            "pick_hidden",
            "pick_layers",
            "pick_epochs",
            "pick_lr",
            "pick_moe_experts",
            "pick_attn_every",
            "pick_distill",
            "pick_sim",
            "pick_act_teacher"
        ]
    );
    assert!(act.field.is_empty() && act.choices.is_empty());
    let sizes: Vec<usize> = act.factors.iter().map(|f| f.choices.len()).collect();
    assert_eq!(sizes.iter().product::<usize>(), 113_400);
    let labels = watt::labels(&spec, &ev, tape.last_ts_ms).unwrap();
    let mut checked = 0;
    for (entity, heads) in &labels {
        let HeadLabels::FactoredAct(l) = &heads[3] else {
            panic!("factored act head")
        };
        let mine: Vec<&Run> = ev
            .iter()
            .filter(|e| watt::Event::entity(*e) == *entity)
            .collect();
        for (i, (e, l)) in mine.iter().zip(l).enumerate() {
            if e.kind != Kind::RunProposed {
                assert!(l.is_none(), "only RunProposed decides");
                continue;
            }
            let l = l.as_ref().expect("every synthetic run is finished");
            // The decision point carries no raw knob: they are on the run's RunStarted, next.
            assert_eq!(
                (e.hidden, e.lr, e.arch),
                (None, None, watt::ledger::Arch::Other)
            );
            let started = mine[i + 1];
            assert_eq!(started.kind, Kind::RunStarted);
            // The synthetic knobs (watt::ledger::synthetic), binned by hand: hidden 32..=512
            // in powers of two (32 is below the smallest bin), 4 layers, 8..=11 epochs (nearest
            // 20), lr 1.8e-3, no MoE / SWA / teacher / simulator, the act teacher on (the
            // wt02 default: `no_act_teacher` false).
            let hidden = format!("H{}", started.hidden.unwrap().max(64));
            let arch = if e.model == "p-b/Beta" {
                "DeltaNet"
            } else {
                "MinGru"
            };
            let want = [
                arch, &hidden, "L4", "E20", "Lr18e4", "Moe0", "Swa0", "Off", "Off", "On",
            ];
            let got: Vec<&str> = act
                .factors
                .iter()
                .zip(&l.choices)
                .map(|(f, c)| f.choices[usize::from(*c)].as_str())
                .collect();
            assert_eq!(got, want, "{e:?}");
            assert_eq!(
                e.pick_hidden.map(|h| h.index()),
                Some(l.choices[1]),
                "the event's own pick"
            );
            // The reward: the run's lockbox margin up to its own RunEnded (its verdict's margin).
            let end = mine[i..]
                .iter()
                .position(|n| n.kind == Kind::RunEnded)
                .unwrap();
            let margin: f64 = mine[i..i + end].iter().filter_map(|n| n.margin).sum();
            assert!(
                (f64::from(l.reward) - margin).abs() < 1e-3,
                "{} vs {margin}",
                l.reward
            );
            // A run the planner logged no propensity for reads 0 (a missing number): IPS gives
            // it no weight.
            let p = e.propensity.map_or(0.0, |p| p as f32);
            assert!((l.propensity - p).abs() < 1e-6, "{} {p}", l.propensity);
            // No per-factor propensity logged (no `propensities`, no joint propensity of 1, no
            // candidate set): excluded from the per-factor IPS.
            assert!(l.propensities.is_empty());
            checked += 1;
        }
    }
    assert_eq!(checked, 120, "one label per finished run");
    // The labels are the ones the act had at `RunStarted` (same choices, reward and propensity
    // per run, in order): only the decision point moved.
    let mut before = spec.clone();
    before.acts[0].kind = "RunStarted".into();
    let old = watt::labels(&before, &ev, tape.last_ts_ms).unwrap();
    let decided = |labels: &[(u64, Vec<HeadLabels>)]| -> Vec<(u64, Vec<_>)> {
        labels
            .iter()
            .map(|(id, heads)| {
                let HeadLabels::FactoredAct(l) = &heads[3] else {
                    panic!("factored act head")
                };
                (*id, l.iter().flatten().cloned().collect())
            })
            .collect()
    };
    assert_eq!(decided(&labels), decided(&old));

    // End to end: the champion rescore scores the factored act by per-factor IPS over the
    // decisions with per-factor propensities. Odd days log Meta's per-knob propensities
    // (`LedgerRow::propensities`), days 0 mod 4 a deterministic slot (joint propensity 1:
    // every factor 1), days 2 mod 4 nothing per factor (not judged). The logged vectors have
    // the first 9 knobs only (`meta_rank::LOGGED_KNOBS`, before `act_teacher`): that knob reads
    // 1 (the proposal kept the base's teacher).
    use watt_rl_sdk::schema::score::{factored_rows, factored_value, SlotEvent, TapeEvent};
    let logged = [0.9, 0.5, 0.8, 1.0, 0.7, 1.0, 1.0, 1.0, 0.6];
    let mut rows = synthetic();
    for r in &mut rows {
        match r.generation.unwrap() % 4 {
            1 | 3 => r.propensities = Some(logged.to_vec()),
            0 => r.propensity = Some(1.0),
            _ => {}
        }
    }
    let ev = runs(&rows);
    let feats: Vec<Vec<f32>> = ev
        .iter()
        .map(|r| {
            let mut x = vec![0.0f32; spec.events.obs_dim as usize];
            watt::Event::encode(r, &mut x);
            x
        })
        .collect();
    let lockbox: Vec<TapeEvent<'_>> = ev
        .iter()
        .zip(&feats)
        .map(|(r, x)| TapeEvent {
            tenant: watt_rl_sdk::mind::tenant_id(watt::Event::entity(r)),
            group: None,
            global: false,
            event: SlotEvent {
                schema: &spec.events,
                kind: watt::Event::kind(r),
                ts_ms: r.ts_ms,
                features: x,
            },
        })
        .collect();
    let compiled = spec.compile().unwrap();
    let tl = compiled.tape_labels(&lockbox, tape.last_ts_ms);
    let HeadLabels::FactoredAct(y) = &tl[3] else {
        panic!("factored act head")
    };
    let (mut meta, mut fixed, mut none) = (0, 0, 0);
    for (e, l) in ev.iter().zip(y) {
        let Some(l) = l else { continue };
        if e.pick_hidden_p.is_none() {
            assert!(
                l.propensities.is_empty(),
                "no per-factor propensity: not judged"
            );
            none += 1;
        } else if e.propensity == Some(1.0) {
            assert_eq!(l.propensities, vec![1.0; 10]);
            fixed += 1;
        } else {
            assert_eq!(l.propensities.len(), 10);
            for (got, want) in l.propensities.iter().zip(logged.iter().chain([&1.0])) {
                assert!((f64::from(*got) - want).abs() < 1e-4, "{got} vs {want}");
            }
            meta += 1;
        }
    }
    assert_eq!((meta, fixed, none), (60, 30, 30));
    let champion = watt_rl_sdk::mind::synthetic_champion(&spec, &[]);
    let rs =
        watt_rl_sdk::rescore::champion_rescore(&spec, &champion, &spec, &lockbox, &[]).unwrap();
    let scores = watt_rl_sdk::rescore::champion_scores(&compiled, &rs, &lockbox, &tl, None);
    let preds = rs.heads[3].as_ref().expect("next_config rescored");
    let (cs, ls): (Vec<&[u16]>, Vec<_>) = y
        .iter()
        .enumerate()
        .filter_map(|(i, l)| Some((preds.choices(i)?, l.as_ref()?)))
        .unzip();
    assert_eq!(cs.len(), 120);
    assert_eq!(
        factored_rows(&ls),
        90,
        "the decisions with per-factor propensities"
    );
    let want = factored_value(&cs, &ls);
    assert!(want.is_finite());
    assert_eq!(scores[3], Some(want));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Per-factor IPS over the factored act is unbiased and has rows: logged by `sample_factored`
/// (per-factor ε-greedy around a logging greedy, with the per-factor propensities it reports)
/// on watt-meta's factor sizes, the per-factor value of a target that changes one factor
/// matches its true value, every factor matches thousands of decisions where the joint IPS
/// matches a handful, and the target ranks above the logger.
#[test]
fn per_factor_ips_of_a_synthetic_logged_policy_matches_the_true_value() {
    use watt_rl_sdk::meta_rank::sample_factored;
    use watt_rl_sdk::rng::Rng;
    use watt_rl_sdk::schema::score::{
        factored_live_value, factored_rows, factored_value, FactoredActLabel,
    };
    let ev = runs(&synthetic()[..12]);
    let dir = std::env::temp_dir().join(format!("watt_meta_ips_{}", std::process::id()));
    let (spec, _) = watt_meta::project(&ev).build_local(&dir).unwrap();
    let sizes: Vec<usize> = spec.acts[0]
        .factors
        .iter()
        .map(|f| f.choices.len())
        .collect();
    let eps = 0.5;
    // Logging scores: argmax at choice 0 of every factor.
    let logging: Vec<Vec<f32>> = sizes
        .iter()
        .map(|&n| (0..n).map(|c| if c == 0 { 1.0 } else { 0.0 }).collect())
        .collect();
    let scores: Vec<&[f32]> = logging.iter().map(Vec::as_slice).collect();
    // Reward: additive over factors, and hidden choice 2 pays 1.
    let reward = |c: &[usize]| -> f64 {
        let add: f64 = c.iter().map(|&x| 0.1 * x as f64).sum();
        add + if c[1] == 2 { 1.0 } else { 0.0 }
    };
    // The target: the logging greedy except hidden 2.
    let mut target = vec![0u16; sizes.len()];
    target[1] = 2;
    // Truth: V_f = E[r | factor f set by the target, the others as logged]; the score is the
    // mean over factors. Under the logger factor g is uniform w.p. eps, else 0.
    let mean_c = |n: usize| eps * (n as f64 - 1.0) / 2.0;
    let p_hidden2 = eps / sizes[1] as f64;
    let truth = (0..sizes.len())
        .map(|f| {
            let others: f64 = (0..sizes.len())
                .filter(|&g| g != f)
                .map(|g| 0.1 * mean_c(sizes[g]))
                .sum();
            let own = 0.1 * f64::from(target[f]);
            let bonus = if f == 1 { 1.0 } else { p_hidden2 };
            others + own + bonus
        })
        .sum::<f64>()
        / sizes.len() as f64;
    let logger_truth: f64 = sizes.iter().map(|&n| 0.1 * mean_c(n)).sum::<f64>() + p_hidden2;
    let mut rng = Rng::from_seed(7);
    let n = 20_000;
    let mut ls = Vec::with_capacity(n);
    for _ in 0..n {
        let d = sample_factored(&scores, eps, &mut rng, |_, c, _| c);
        let prod: f64 = d.propensities.iter().product();
        assert!((prod - d.propensity).abs() < 1e-12);
        ls.push(FactoredActLabel {
            choices: d.choices.iter().map(|&x| x as u16).collect(),
            reward: reward(&d.choices) as f32,
            propensity: d.propensity as f32,
            propensities: d.propensities.iter().map(|&p| p as f32).collect(),
        });
    }
    let cs = vec![target.clone(); n];
    let ips = factored_value(&cs, &ls);
    assert!(
        (ips - truth).abs() < 0.05 * truth,
        "IPS {ips} vs true {truth}"
    );
    let live = factored_live_value(&ls);
    assert!(
        (live - logger_truth).abs() < 0.05 * logger_truth,
        "{live} vs {logger_truth}"
    );
    assert!(ips > live, "the target ranks above the logger");
    assert_eq!(factored_rows(&ls), n as u64);
    // Every factor matches a sizeable share of the decisions (~(1-eps) + eps/n_f for a greedy
    // choice, eps/n_f otherwise), an order of magnitude more than the joint target (~n / 350
    // here, and 1 in 56 700 for a uniform logger).
    let min_hits = (0..target.len())
        .map(|f| ls.iter().filter(|l| l.choices[f] == target[f]).count())
        .min()
        .unwrap();
    let joint_hits = ls.iter().filter(|l| l.choices == target).count();
    assert!(min_hits > n / 20, "{min_hits} matches");
    assert!(
        min_hits > 10 * joint_hits,
        "{min_hits} vs {joint_hits} joint"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// The loops minimum halting needs, read from `REQUIRES`.
fn halting_loops_min() -> i128 {
    watt_rl_sdk::schema::REQUIRES
        .iter()
        .find_map(|r| match r.needs {
            watt_rl_sdk::schema::Need::AtLeast {
                key: "loops", min, ..
            } if r.key == "halting" => Some(min),
            _ => None,
        })
        .unwrap()
}

/// `meta_rank::Proposer` decodes the champion's factored act into a config whose job packs with
/// its base, and the propensity it logs is the probability of drawing that config.
#[test]
fn propose_decodes_a_packable_job_with_its_sampling_probability() {
    use std::collections::HashMap;
    use watt_rl_sdk::meta_rank::Proposer;
    use watt_rl_sdk::planner::{
        features_from_job, job_from_features, pack, CandidateScore, ConfigFeatures, PlannedJob,
    };
    use watt_rl_sdk::rng::Rng;
    use watt_rl_sdk::schema::TrainJobSpec;
    let rows = synthetic();
    let ev = runs(&rows);
    let dir = std::env::temp_dir().join(format!("watt_meta_propose_{}", std::process::id()));
    let (spec, _) = watt_meta::project(&ev).build_local(&dir).unwrap();
    let champion = watt_rl_sdk::mind::synthetic_champion(&spec, &[]);
    let mut base = TrainJobSpec::wt02_default("p-a", 0);
    base.name = "p-a-meta".into();
    if let Some(w) = base.wt02.as_mut() {
        (w.hidden, w.layers, w.epochs) = (Some(128), Some(4), Some(40));
        (w.lr, w.arch) = (Some(1.8e-3), Some("mingru".into()));
    }
    let model = "p-a/Alpha";
    let planned = |job: TrainJobSpec| {
        let features = features_from_job(&job, None);
        PlannedJob {
            job,
            features,
            score: CandidateScore {
                index: 0,
                p_beat: 0.0,
                expected_elo_gain: 0.0,
                gpu_minutes: 0.0,
                score: 0.0,
                evidence: 0.0,
                prior_weight: None,
            },
            propensity: None,
        }
    };
    let draw_on = |spec: &watt::ProjectSpec, base: &TrainJobSpec, seed: u64| {
        let mut rng = Rng::from_seed(seed);
        let p = Proposer::new(spec, spec, &champion, &rows, model, base, SIM)
            .expect("a proposal")
            .draw(&mut rng);
        // One per-factor propensity per knob (`LedgerRow::propensities`), the joint their
        // product (every knob is a factor of watt-meta's act).
        assert_eq!(p.propensities.len(), watt_rl_sdk::meta_rank::KNOBS.len());
        let prod: f64 = p.propensities.iter().product();
        assert!(
            (prod - p.propensity).abs() < 1e-12,
            "{prod} vs {}",
            p.propensity
        );
        (p.features, p.propensity, p.propensities)
    };
    let draw = |spec: &watt::ProjectSpec, seed: u64| draw_on(spec, &base, seed);
    let key = |f: &ConfigFeatures| f.to_json();
    // #71: the proposal's job sets, and renders, only fields its backbone reads, and breaks no
    // `REQUIRES` rule.
    let reads_only_on = |base: &TrainJobSpec, f: &ConfigFeatures| {
        let job = job_from_features(base, f, SIM);
        let c = job.wt02.as_ref().unwrap();
        let arch = c.arch.as_deref();
        assert_eq!(c.unread(arch), Vec::<&str>::new(), "{arch:?}");
        assert_eq!(c.unmet(), None, "{arch:?}");
        let args = job.to_cli_args().unwrap();
        for field in watt_rl_sdk::schema::Wt02TrainConfig::FIELDS {
            if let (Some(flag), false) = (
                field.cli,
                watt_rl_sdk::schema::backbone_reads(arch, field.key),
            ) {
                assert!(!args.iter().any(|a| a == flag), "{flag} under {arch:?}");
            }
        }
        arch.map(str::to_string)
    };
    let reads_only = |f: &ConfigFeatures| reads_only_on(&base, f);
    let mut archs = std::collections::BTreeSet::new();

    // A draw from the champion's own policy (no ε in the spec): the same seed draws the same
    // config with the same propensities.
    assert_eq!(spec.explore_eps, None);
    let (g, p, ps) = draw(&spec, 1);
    let again = draw(&spec, 1);
    assert_eq!((key(&again.0), again.1, again.2), (key(&g), p, ps));

    // Per factor, the policy's probability of the drawn choice, except factors that collapse
    // (probability 1): no teacher in the base, so `distill` is always off; a knob the backbone
    // does not read is dropped (MoE and SWA under `mingru`; hidden, layers, MoE and SWA under
    // `auto`, whose recipe sets them): `BACKBONES`. A finite softmax never puts all of a live
    // factor's mass on one choice.
    let mut teacher_arms = [false; 2];
    // Also from a base with halting + VoD on and loops unset (the trainer's 1): under a drawn
    // DeltaNet arch halting keeps, with loops turned on at `REQUIRES`' minimum; the drawn arch
    // is binding, so under `mingru` (which cannot carry it) it is dropped.
    let mut halting_base = base.clone();
    if let Some(w) = halting_base.wt02.as_mut() {
        (w.halting, w.vod_head, w.loops) = (Some("pondernet".into()), true, None);
    }
    let halting_base = &halting_base;
    for (seed, base) in (0..8)
        .map(|s| (s, &base))
        .chain((0..6).map(|s| (s, halting_base)))
    {
        let (f, p, ps) = draw_on(&spec, base, seed);
        archs.insert(reads_only_on(base, &f));
        let w = job_from_features(base, &f, SIM).wt02.unwrap();
        let deltanet = matches!(f.arch.as_deref(), Some("deltanet" | "auto"));
        if std::ptr::eq(base, halting_base) && deltanet {
            assert_eq!(
                (w.halting.as_deref(), w.vod_head),
                (Some("pondernet"), true)
            );
            assert_eq!(w.loops.map(i128::from), Some(halting_loops_min()));
        } else {
            assert_eq!((w.halting, w.vod_head), (None, false));
            assert_eq!(
                w.loops,
                base.wt02.as_ref().unwrap().loops,
                "loops untouched"
            );
        }
        // A knob the drawn arch cannot read, or whose `REQUIRES` arch need it does not meet
        // (`sim` needs MinGRU), is dropped: every choice of it is one config.
        let unread = |knob: &str| {
            use watt_rl_sdk::schema::Fields as _;
            let mut c = watt_rl_sdk::schema::Wt02TrainConfig::empty();
            c.arch.clone_from(&f.arch);
            !watt_rl_sdk::schema::backbone_reads(f.arch.as_deref(), knob)
                || (c.set_cli(knob, None) && c.unmet().is_some())
        };
        // The act-teacher factor reaches the job: `On` trains with it, `Off` sets
        // `wt02.no_act_teacher`.
        let teacher = f.act_teacher.expect("a wt02 base has the knob");
        teacher_arms[usize::from(teacher)] = true;
        assert_eq!(
            job_from_features(base, &f, SIM)
                .wt02
                .unwrap()
                .no_act_teacher,
            !teacher
        );
        // Per factor: in (0, 1), or 1 for a factor that collapses (distill, an unread MoE /
        // SWA); the joint is their product (`draw_on`).
        for (knob, q) in watt_rl_sdk::meta_rank::KNOBS.iter().zip(&ps) {
            if *knob == "distill" || unread(knob) {
                assert!((q - 1.0).abs() < 1e-12, "{knob}: {q} collapses");
            } else {
                assert!(*q > 0.0 && *q < 1.0, "{knob}: {q}");
            }
        }
        assert!(p > 0.0 && p < 1.0, "{p}");
        assert_eq!(f.distill, Some(false));
        if unread("moe_experts") {
            assert_eq!((f.moe_experts, f.attn_every), (None, None));
        }
        if f.arch.as_deref() == Some("auto") {
            assert_eq!((f.hidden, f.layers), (None, None), "auto sizes itself");
        }
        // A valid job that packs with its base, and the ledger bins it back to the same config.
        let job = job_from_features(base, &f, SIM);
        assert_eq!(features_from_job(&job, None).to_json(), {
            let mut g = f.clone();
            g.n_records = None;
            g.to_json()
        });
        let canon_base = job_from_features(base, &features_from_job(base, None), SIM);
        let (a, b) = (planned(canon_base), planned(job));
        assert!(pack(&[&a, &b]).is_some(), "{f:?}");
    }
    assert_eq!(teacher_arms, [true; 2], "both act-teacher arms drawn");

    // The logged propensity is each config's draw frequency.
    let n = 300;
    let mut seen: HashMap<String, (usize, f64)> = HashMap::new();
    for seed in 0..n {
        let (f, p, _) = draw(&spec, 1000 + seed);
        archs.insert(reads_only(&f));
        let e = seen.entry(key(&f)).or_insert((0, p));
        e.0 += 1;
        assert!((e.1 - p).abs() < 1e-12, "one config, one propensity");
    }
    assert!(
        archs.contains(&Some("mingru".into())) && archs.contains(&Some("deltanet".into())),
        "both backbones drawn: {archs:?}"
    );
    let (count, p) = seen.values().max_by_key(|(c, _)| *c).copied().unwrap();
    let expect = p * n as f64;
    let sd = (n as f64 * p * (1.0 - p)).sqrt();
    assert!(
        (count as f64 - expect).abs() < 4.0 * sd,
        "drawn {count} of {n}, propensity {p} (expected {expect:.1} ± {sd:.1})"
    );
    // From the loops-1 halting base: the halting config (a DeltaNet arch,
    // loops at the table minimum) is drawn, and its logged propensity is its canonical draw
    // frequency (every raw choice that trains it summed).
    let mut halting: HashMap<String, (usize, f64)> = HashMap::new();
    for seed in 0..n {
        let (f, p, _) = draw_on(&spec, halting_base, 5000 + seed);
        let w = job_from_features(halting_base, &f, SIM).wt02.unwrap();
        if w.halting.is_some() {
            assert_eq!(w.loops.map(i128::from), Some(halting_loops_min()));
            let e = halting.entry(key(&f)).or_insert((0, p));
            e.0 += 1;
            assert!((e.1 - p).abs() < 1e-12, "one config, one propensity");
        }
    }
    let (count, p) = halting
        .values()
        .max_by_key(|(c, _)| *c)
        .copied()
        .expect("halting drawn");
    let (expect, sd) = (p * n as f64, (n as f64 * p * (1.0 - p)).sqrt());
    assert!(
        (count as f64 - expect).abs() < 4.0 * sd,
        "halting drawn {count} of {n}, propensity {p} (expected {expect:.1} ± {sd:.1})"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// The act never reads its own choice. Perturbing one run's raw config knobs (arch, hidden,
/// layers, epochs, lr, MoE, SWA, simulator training, its GPU cost) leaves every input the act
/// head reads at that run's decision point (`RunProposed`) and all its outputs bit-identical
/// (the chosen `pick_*` bins differ, and the act mask zeroes them), while the outcome heads at
/// the run's `RunStarted` see the config (their outputs move). The old decision point
/// (`RunStarted`) would have leaked: the act's outputs there move too.
#[test]
fn next_config_never_reads_its_own_choice() {
    use watt::Event;
    use watt_rl_sdk::mind::{synthetic_champion, Mind};
    use watt_rl_sdk::schema::export as key;
    use watt_rl_sdk::schema::TrainJobSpec;
    let rows = synthetic();
    let mut perturbed = rows.clone();
    let target = "p-a-j20";
    for r in perturbed
        .iter_mut()
        .filter(|r| r.job_id.as_deref() == Some(target))
    {
        let mut job = TrainJobSpec::from_json(r.job_spec.as_deref().unwrap()).unwrap();
        let w = job.wt02.as_mut().unwrap();
        (w.hidden, w.layers, w.epochs, w.lr) = (Some(512), Some(8), Some(60), Some(3.6e-3));
        (w.moe_experts, w.attn_every, w.sim) = (Some(8), Some(2), Some(true));
        w.arch = Some("deltanet".into());
        r.job_spec = Some(job.to_json());
        r.gpu_minutes = Some(99.0);
    }
    let (a, b) = (runs(&rows), runs(&perturbed));
    assert_eq!(a.len(), b.len());
    let dir = std::env::temp_dir().join(format!("watt_meta_act_leak_{}", std::process::id()));
    let (spec, _) = watt_meta::project(&a).build_local(&dir).unwrap();
    assert_eq!(spec.acts[0].kind, "RunProposed");
    let mask = [(
        key::ACT_MASK.to_string(),
        key::ACT_MASK_DECISION.to_string(),
    )];
    let champion = synthetic_champion(&spec, &mask);
    // The perturbed run's decision point (both streams list it at the same index).
    let at = a
        .iter()
        .position(|e| {
            e.kind == Kind::RunProposed
                && e.model == "p-a/Alpha"
                && rows
                    .iter()
                    .any(|r| r.job_id.as_deref() == Some(target) && r.ts_ms == e.ts_ms + 1)
        })
        .unwrap();
    assert_eq!(
        (b[at].kind, b[at + 1].kind),
        (Kind::RunProposed, Kind::RunStarted)
    );
    let slots = |e: &Run| {
        let mut x = vec![0f32; spec.events.obs_dim as usize];
        e.encode(&mut x);
        x
    };
    // Every slot of the decision event but the chosen bins is identical; the choice differs.
    let picks: Vec<std::ops::Range<usize>> = spec
        .events
        .fields
        .iter()
        .filter(|f| f.name.starts_with("pick_"))
        .map(|f| f.slot as usize..(f.slot + f.width) as usize)
        .collect();
    let (xa, xb) = (slots(&a[at]), slots(&b[at]));
    let outside = |x: &[f32]| -> Vec<u32> {
        (0..x.len())
            .filter(|i| !picks.iter().any(|r| r.contains(i)))
            .map(|i| x[i].to_bits())
            .collect()
    };
    assert_eq!(outside(&xa), outside(&xb));
    assert_ne!(xa, xb, "the chosen bins differ");
    assert_ne!(
        slots(&a[at + 1]),
        slots(&b[at + 1]),
        "RunStarted carries the config"
    );
    assert!(a[..at]
        .iter()
        .zip(&b[..at])
        .all(|(x, y)| slots(x) == slots(y) && x.ts_ms == y.ts_ms));

    let entity = a[at].entity();
    let step = |ev: &[Run], upto: usize| {
        let mind = Mind::new(&spec, &spec, &champion, 64).unwrap();
        for e in &ev[..=upto] {
            mind.observe(e).unwrap();
        }
        let act = mind.act("next_config").unwrap();
        let mut out = vec![f32::NAN; spec.acts[0].width()];
        assert!(mind.choose(act, entity, &mut out).is_some());
        let heads = ["beats_incumbent", "margin"]
            .map(|h| mind.p(mind.head(h).unwrap(), entity).map(f32::to_bits));
        (out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), heads)
    };
    let bits = |v: &[u32]| v.iter().any(|x| f32::from_bits(*x).is_finite());
    let (act_a, _) = step(&a, at);
    let (act_b, _) = step(&b, at);
    assert!(bits(&act_a));
    assert_eq!(act_a, act_b, "the act's outputs at RunProposed");
    let (started_a, heads_a) = step(&a, at + 1);
    let (started_b, heads_b) = step(&b, at + 1);
    assert_ne!(
        heads_a, heads_b,
        "outcome heads see the config at RunStarted"
    );
    assert_ne!(
        started_a, started_b,
        "RunStarted as the decision point leaked the choice"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Serving matches training: a `Proposer` steps the champion to a `RunProposed` that carries no
/// config, so the base job's knobs (only the defaults the choices decode onto) never reach the
/// act: two bases differing in every factored knob draw the same config, seed for seed, with
/// the same propensity (the act's policy is the same).
#[test]
fn propose_reads_no_base_knob() {
    use watt_rl_sdk::meta_rank::Proposer;
    use watt_rl_sdk::rng::Rng;
    use watt_rl_sdk::schema::TrainJobSpec;
    let rows = synthetic();
    let ev = runs(&rows);
    let dir = std::env::temp_dir().join(format!("watt_meta_propose_base_{}", std::process::id()));
    let (spec, _) = watt_meta::project(&ev).build_local(&dir).unwrap();
    let mask = [(
        watt_rl_sdk::schema::export::ACT_MASK.to_string(),
        watt_rl_sdk::schema::export::ACT_MASK_DECISION.to_string(),
    )];
    let champion = watt_rl_sdk::mind::synthetic_champion(&spec, &mask);
    let base = |hidden, layers, epochs, lr, arch: &str| {
        let mut b = TrainJobSpec::wt02_default("p-a", 0);
        if let Some(w) = b.wt02.as_mut() {
            (w.hidden, w.layers, w.epochs, w.lr) =
                (Some(hidden), Some(layers), Some(epochs), Some(lr));
            w.arch = Some(arch.into());
        }
        b
    };
    let draw = |b: &TrainJobSpec| {
        Proposer::new(&spec, &spec, &champion, &rows, "p-a/Alpha", b, SIM)
            .expect("a proposal")
            .draw(&mut Rng::from_seed(1))
    };
    let (a, b) = (
        draw(&base(128, 4, 40, 1.8e-3, "mingru")),
        draw(&base(512, 8, 20, 3.6e-3, "deltanet")),
    );
    let (f1, p1, f2, p2) = (a.features, a.propensity, b.features, b.propensity);
    assert_eq!(p1, p2);
    assert_eq!(f1.to_json(), f2.to_json());
    let _ = std::fs::remove_dir_all(&dir);
}

/// `--print-spec` prints the spec of the fetched ledger without syncing, and an unknown flag is
/// refused instead of falling through to a live sync (`watt-rl spec build` runs `-- --print-spec`).
#[test]
fn print_spec_builds_from_the_ledger_and_unknown_flags_never_sync() {
    fn ledger() -> Result<Vec<Run>, String> {
        Ok(runs(&synthetic()))
    }
    fn no_fetch() -> Result<Vec<Run>, String> {
        panic!("fetched the live ledger")
    }
    fn no_load(_: &str) -> Result<Vec<Run>, String> {
        panic!("loaded rows")
    }
    let args = |a: &[&str]| a.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
    let json = watt::cli(
        &args(&["--print-spec"]),
        watt_meta::project,
        ledger,
        no_load,
    )
    .unwrap();
    let spec = watt::ProjectSpec::from_json(&json).unwrap();
    let dir = std::env::temp_dir().join(format!("watt_meta_ps_{}", std::process::id()));
    let (built, _) = watt_meta::project(&runs(&synthetic()))
        .build_local(&dir)
        .unwrap();
    assert_eq!(spec.version_id(), built.version_id());
    for bad in [&["--print"][..], &["--local", "only-one"], &["--sync", "x"]] {
        assert!(watt::cli(&args(bad), watt_meta::project, no_fetch, no_load).is_err());
    }
}

/// #76: without a simulator (`Available::default()`, Mission Control's `simulator_available`
/// false: the spec has none) no draw sets `sim`, at ε = 1 or the spec's ε: `pick_sim` collapses
/// to off, its factor's propensity 1, and the logged propensity stays each canonical config's
/// draw frequency. With one, `sim` is drawn.
#[test]
fn propose_never_draws_sim_without_a_simulator() {
    use std::collections::HashMap;
    use watt_rl_sdk::meta_rank::{Proposer, KNOBS};
    use watt_rl_sdk::planner::job_from_features;
    use watt_rl_sdk::rng::Rng;
    use watt_rl_sdk::schema::TrainJobSpec;
    let rows = synthetic();
    let ev = runs(&rows);
    let dir = std::env::temp_dir().join(format!("watt_meta_no_sim_{}", std::process::id()));
    let (spec, _) = watt_meta::project(&ev).build_local(&dir).unwrap();
    let champion = watt_rl_sdk::mind::synthetic_champion(&spec, &[]);
    let mut base = TrainJobSpec::wt02_default("p-a", 0);
    base.name = "p-a-meta".into();
    if let Some(w) = base.wt02.as_mut() {
        (w.hidden, w.layers, w.epochs) = (Some(128), Some(4), Some(40));
        (w.lr, w.arch) = (Some(1.8e-3), Some("mingru".into()));
    }
    let model = "p-a/Alpha";
    let none = Available::default();
    let sim_at = KNOBS.iter().position(|k| *k == "sim").unwrap();
    let proposer = |s, available| {
        Proposer::new(s, s, &champion, &rows, model, &base, available).expect("a proposer")
    };
    let (off, on) = (proposer(&spec, none), proposer(&spec, SIM));
    let mut drawn_on = false;
    for seed in 0..64 {
        let p = off.draw(&mut Rng::from_seed(seed));
        assert!(!p.features.sim, "seed {seed}");
        assert!(job_from_features(&base, &p.features, none)
            .wt02
            .unwrap()
            .sim
            .is_none());
        assert_eq!(p.propensities[sim_at], 1.0, "pick_sim collapsed");
        // With a simulator `pick_sim` is live wherever the drawn arch can train it: drawn, or
        // its off choice logged with probability below 1.
        let q = on.draw(&mut Rng::from_seed(seed));
        drawn_on |= q.features.sim || q.propensities[sim_at] < 1.0;
    }
    assert!(drawn_on, "with a simulator, sim is drawable");
    // One canonical config, one propensity, and it is the draw frequency.
    let at_spec = proposer(&spec, none);
    let n = 300;
    let mut seen: HashMap<String, (usize, f64)> = HashMap::new();
    for seed in 0..n {
        let p = at_spec.draw(&mut Rng::from_seed(7000 + seed));
        assert!(!p.features.sim);
        assert_eq!(p.propensities[sim_at], 1.0);
        let e = seen
            .entry(p.features.to_json())
            .or_insert((0, p.propensity));
        e.0 += 1;
        assert!(
            (e.1 - p.propensity).abs() < 1e-12,
            "one config, one propensity"
        );
    }
    let (count, p) = seen.values().max_by_key(|(c, _)| *c).copied().unwrap();
    let (expect, sd) = (p * n as f64, (n as f64 * p * (1.0 - p)).sqrt());
    assert!(
        (count as f64 - expect).abs() < 4.0 * sd,
        "drawn {count} of {n}, propensity {p} (expected {expect:.1} ± {sd:.1})"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A Meta proposal that cannot be made says why (`ProposeError`, a failed slot's `reason` and
/// `reason_class` in `mixture_sweep`), never a silent `None`: a champion that does not load
/// (`model`), a model with no run (`data`), a champion spec without a factored act (`model`).
#[test]
fn a_failed_proposal_is_a_typed_reason() {
    use watt_rl_sdk::meta_rank::{ProposeError, Proposer};
    use watt_rl_sdk::schema::control::ReasonClass;
    use watt_rl_sdk::schema::TrainJobSpec;
    let rows = synthetic();
    let ev = runs(&rows);
    let dir = std::env::temp_dir().join(format!("watt_meta_propose_err_{}", std::process::id()));
    let (spec, _) = watt_meta::project(&ev).build_local(&dir).unwrap();
    let champion = watt_rl_sdk::mind::synthetic_champion(&spec, &[]);
    let base = TrainJobSpec::wt02_default("p-a", 0);
    let new = |s: &watt::ProjectSpec, c: &[u8], m: &str| {
        Proposer::new(s, s, c, &rows, m, &base, SIM).map(|_| ())
    };
    assert_eq!(new(&spec, &champion, "p-a/Alpha"), Ok(()));
    let junk = new(&spec, b"junk", "p-a/Alpha").unwrap_err();
    assert!(matches!(junk, ProposeError::Replay(_)), "{junk:?}");
    assert_eq!(junk.class(), ReasonClass::Model);
    assert!(
        junk.to_string().starts_with("ledger replay failed: "),
        "{junk}"
    );
    let none = new(&spec, &champion, "p-x/None").unwrap_err();
    assert_eq!(none, ProposeError::NoHistory);
    assert_eq!(none.class(), ReasonClass::Data);
    assert_eq!(none.to_string(), "model has no run in the ledger");
    let mut menu = spec.clone();
    menu.acts.clear();
    let menu_champion = watt_rl_sdk::mind::synthetic_champion(&menu, &[]);
    assert_eq!(
        new(&menu, &menu_champion, "p-a/Alpha"),
        Err(ProposeError::NoFactoredAct)
    );
    assert_eq!(ProposeError::NoFactoredAct.class(), ReasonClass::Model);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A sweep that mixes Meta's draws with the heuristic's (`meta_rank::mixture_sweep`) on the
/// real act: a lone Meta slot logs exactly the draw's own propensities (and a config's
/// propensity, looked up after the fact, is the one its draw logged); a mixed sweep trains
/// each config once, every pick with a positive propensity whose per-knob factors multiply
/// to it.
#[test]
fn mixture_sweep_logs_the_mixture_propensity_on_the_real_act() {
    use watt_rl_sdk::meta_rank::{mixture_sweep, Chooser, Proposer};
    use watt_rl_sdk::planner::{features_from_job, CandidateScore, PlannedJob, SweepBudget};
    use watt_rl_sdk::rng::Rng;
    use watt_rl_sdk::schema::TrainJobSpec;
    let rows = synthetic();
    let ev = runs(&rows);
    let dir = std::env::temp_dir().join(format!("watt_meta_mixture_{}", std::process::id()));
    let (spec, _) = watt_meta::project(&ev).build_local(&dir).unwrap();
    let champion = watt_rl_sdk::mind::synthetic_champion(&spec, &[]);
    let mut base = TrainJobSpec::wt02_default("p-a", 0);
    base.name = "p-a-meta".into();
    if let Some(w) = base.wt02.as_mut() {
        (w.hidden, w.layers, w.epochs) = (Some(128), Some(4), Some(40));
        (w.lr, w.arch) = (Some(1.8e-3), Some("mingru".into()));
    }
    let proposer =
        Proposer::new(&spec, &spec, &champion, &rows, "p-a/Alpha", &base, SIM).expect("a proposer");
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * a.abs().max(1.0);
    for seed in 0..8 {
        let budget = SweepBudget { max_jobs: 1, seed };
        let sweep = mixture_sweep(
            Some((Ok(&proposer), 1)),
            &[],
            budget,
            &mut Rng::from_seed(seed),
        );
        let own = proposer.draw(&mut Rng::from_seed(seed));
        assert_eq!(sweep.picks.len(), 1);
        let pick = &sweep.picks[0];
        assert_eq!(pick.chooser, Chooser::Meta);
        assert_eq!(pick.job.features.to_json(), own.features.to_json());
        assert!(close(pick.job.propensity.unwrap(), own.propensity));
        let per = pick.propensities.as_ref().unwrap();
        for (a, b) in per.iter().zip(&own.propensities) {
            assert!(close(*a, *b), "{a} vs {b}");
        }
        let (rho, per) = sweep.propensity(&own.features);
        assert!(close(rho, own.propensity), "{rho} vs {}", own.propensity);
        for (a, b) in per.unwrap().iter().zip(&own.propensities) {
            assert!(close(*a, *b), "{a} vs {b}");
        }
    }
    // Heuristic candidates: the base and three variants of it.
    let planned: Vec<PlannedJob> = [(128, 4), (256, 4), (128, 8), (64, 2)]
        .iter()
        .enumerate()
        .map(|(i, &(h, l))| {
            let mut job = base.clone();
            job.name = format!("p-a-c{i}");
            if let Some(w) = job.wt02.as_mut() {
                (w.hidden, w.layers) = (Some(h), Some(l));
            }
            let features = features_from_job(&job, None);
            PlannedJob {
                job,
                features,
                score: CandidateScore {
                    index: i as u64,
                    p_beat: 0.3,
                    expected_elo_gain: 1.0,
                    gpu_minutes: 1.0,
                    score: 0.3,
                    evidence: 2.0,
                    prior_weight: Some(2.0),
                },
                propensity: None,
            }
        })
        .collect();
    for seed in 0..4 {
        let budget = SweepBudget { max_jobs: 4, seed };
        let sweep = mixture_sweep(
            Some((Ok(&proposer), 2)),
            &planned,
            budget,
            &mut Rng::from_seed(seed),
        );
        assert!(
            sweep.picks.len() <= 4 && sweep.picks.len() >= 3,
            "{}",
            sweep.picks.len()
        );
        for (i, p) in sweep.picks.iter().enumerate() {
            let rho = p.job.propensity.unwrap();
            assert!(rho > 0.0 && rho <= 1.0, "{rho}");
            let prod: f64 = p.propensities.as_ref().unwrap().iter().product();
            assert!((prod - rho).abs() <= 1e-9, "{prod} vs {rho}");
            for q in &sweep.picks[..i] {
                assert_ne!(
                    q.job.features.to_json(),
                    p.job.features.to_json(),
                    "trains once"
                );
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
