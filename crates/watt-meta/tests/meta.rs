//! watt-meta builds from the synthetic ledger, every head labels, and each outcome's live path
//! is the heuristic planner.
use watt::ledger::{runs, synthetic, Kind, Run};
use watt::{value, HeadLabels, Project};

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
    // columns).
    assert_eq!(spec.version_id(), "96e49d307237d456");
    assert_eq!(spec.explore_eps, Some(0.3));
    assert_eq!((spec.events.obs_dim, spec.input_schema().dim), (37, 28));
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

/// Labels off the most common value (`score::off_mode`'s count), over every entity.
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
    use watt::ledger::NextConfig::{Bigger, MoeOn, SameMoreEpochs, Smaller, SwaOff};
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
            "next",
            &[Bigger, Smaller, SameMoreEpochs, MoeOn, SwaOff],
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
        .retain(|k| k != "Beat" && k != "EpochEnd" && k != "RunEnded");
    e.fields.retain(|f| !later.contains(&f.name.as_str()));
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
    // dropped here too).
    assert_eq!(gen2.version_id(), "cb3d4af01b599744");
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
        for f in &gen2.events.fields {
            let g = now.events.fields.iter().find(|g| g.name == f.name).unwrap();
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
    assert_eq!(
        rs.map.added,
        ["beats_incumbent", "beats_incumbent_in_flight", "margin"]
    );
    assert!(rs.heads[3].is_some(), "next_config is shared");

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
