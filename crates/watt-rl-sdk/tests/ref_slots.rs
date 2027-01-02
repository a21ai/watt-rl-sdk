//! Causal stop-gradient `ref_slots` integration tests:
//! - zero-alloc `Mind::observe` with multi-shard `ref_slots` (GLOBAL + entity refs)
//! - strict `ts_ref < ts_event` same-millisecond causality (zero same-ms leakage)
//! - 1-hop DAG bit-for-bit parity between chronological `Mind::observe` and 2-pass parallel
//!   `champion_rescore_with_refs`
//! - cross-spec lockbox rescore (`refs: off` Gen N-1 champion on `refs: on` Gen N lockbox)
//! - `DeltaNetPolicy` and `MultiHeadPolicy` `event.ref.weight` safetensors roundtrip.

use std::alloc::System;

use watt_alloc_count::{assert_installed, count as count_allocs, Counting};
use watt_rl_sdk::deltanet::{DeltaNetLayer, DeltaNetPolicy};
use watt_rl_sdk::event::{Category, Event, EventField, FieldDesc};
use watt_rl_sdk::mind::{synthetic_champion, Mind};
use watt_rl_sdk::{
    champion_rescore, champion_rescore_with_refs, EventEmbeddings, EventInput, HeadKind, HeadPreds,
    MultiHeadPolicy, EVENT_DT_FEATURES, GLOBAL_ENTITY_ID, MAX_REF_SLOTS, REF_CTX_DIM,
};
use watt_train_schema::score::{SlotEvent, TapeEvent};
use watt_train_schema::spec::{ActDef, EventSchema, FieldSpec, FieldType, OutcomeDef, ProjectSpec};

#[global_allocator]
static ALLOC: Counting<System> = Counting(System);

const OBS: usize = 3;

#[derive(Clone, Copy)]
enum Kind {
    Macro,
    Wallet,
    Token,
}
impl Category for Kind {
    const VARIANTS: &'static [&'static str] = &["Macro", "Wallet", "Token"];
    fn index(self) -> u16 {
        self as u16
    }
}

#[derive(Clone, Copy)]
struct RefRow {
    entity: u64,
    global: bool,
    ts: i64,
    kind: Kind,
    x: [f32; OBS],
    refs: [Option<u64>; 2],
    refs_len: usize,
}

const fn num(name: &'static str) -> FieldDesc {
    FieldDesc {
        name,
        ty: FieldType::Number,
        width: 1,
        variants: <f32 as EventField>::variants,
        target: false,
    }
}

impl Event for RefRow {
    const FIELDS: &'static [FieldDesc] = &[num("a"), num("b"), num("c")];
    const KINDS: &'static [&'static str] = Kind::VARIANTS;
    const OBS_DIM: usize = OBS;
    fn entity(&self) -> u64 {
        self.entity
    }
    fn ts_ms(&self) -> i64 {
        self.ts
    }
    fn kind(&self) -> u16 {
        self.kind.index()
    }
    fn encode(&self, slot: &mut [f32]) {
        slot[..OBS].copy_from_slice(&self.x);
    }
    fn text(&self) -> Option<(f32, &[i8])> {
        None
    }
    fn global(&self) -> bool {
        self.global
    }
    fn refs(&self) -> &[Option<u64>] {
        &self.refs[..self.refs_len]
    }
}

fn make_spec(ref_slots: &[&str]) -> ProjectSpec {
    let f = |name: &str, ty: FieldType, slot: u32, width: u32, variants: &[&str]| FieldSpec {
        name: name.into(),
        ty,
        slot,
        width,
        variants: variants.iter().map(|s| (*s).to_string()).collect(),
        target_only: None,
    };
    ProjectSpec {
        schema: 1,
        project: "ref-test".into(),
        model: "Ontology".into(),
        events: EventSchema {
            kinds: Kind::VARIANTS.iter().map(|s| (*s).to_string()).collect(),
            fields: vec![
                f("a", FieldType::Number, 0, 1, &[]),
                f("b", FieldType::Number, 1, 1, &[]),
                f("act_c", FieldType::Category, 2, 2, &["Skip", "Buy"]),
            ],
            obs_dim: 4,
            emb_dim: 0,
            emb_model: None,
            schema_hash: "0001".into(),
            ref_slots: ref_slots.iter().map(|s| (*s).to_string()).collect(),
            target_only_kinds: Vec::new(),
        },
        outcomes: vec![OutcomeDef {
            name: "win".into(),
            query: "occurs(Token).within(1h)".into(),
            quantiles: Vec::new(),
            live: None,
            scope: None,
            critical: None,
        }],
        acts: vec![ActDef {
            name: "trade".into(),
            kind: "Token".into(),
            field: "act_c".into(),
            choices: vec!["Skip".into(), "Buy".into()],
            reward: "value(a).last().within(1h)".into(),
            ..ActDef::default()
        }],
        ranks: Vec::new(),
        simulator: None,
        latency_us: None,
        rows: None,
        explore_eps: None,
        ensemble_k: None,
        ensemble_beta: None,
    }
}

#[test]
fn observe_with_refs_is_zero_alloc() {
    assert_installed();
    let spec = make_spec(&["global", "wallet"]);
    let champ = synthetic_champion(&spec, &[]);
    let mind = Mind::new(&spec, &champ, 256).unwrap();

    // Warm up every shard so Slab / Shard::ensure allocations are completed.
    for e in 0u64..128 {
        let r = RefRow {
            entity: e,
            global: e == 0,
            ts: 100,
            kind: if e == 0 { Kind::Macro } else { Kind::Wallet },
            x: [0.1, -0.2, 1.0],
            refs: [None, None],
            refs_len: 0,
        };
        mind.observe(&r).unwrap();
    }

    let ((), allocs) = count_allocs(|| {
        for i in 0..1000u64 {
            let ts = 200 + (i as i64) * 10;
            if i % 10 == 0 {
                let g = RefRow {
                    entity: 0,
                    global: true,
                    ts,
                    kind: Kind::Macro,
                    x: [(i as f32) * 0.01, 0.5, 0.0],
                    refs: [None, None],
                    refs_len: 0,
                };
                mind.observe(&g).unwrap();
            }
            let wallet = 1 + (i % 16);
            let w = RefRow {
                entity: wallet,
                global: false,
                ts,
                kind: Kind::Wallet,
                x: [0.3, (i as f32) * -0.02, 1.0],
                refs: [None, None],
                refs_len: 0,
            };
            mind.observe(&w).unwrap();
            let token = 32 + (i % 64);
            let t = RefRow {
                entity: token,
                global: false,
                ts: ts + 5,
                kind: Kind::Token,
                x: [0.7, 0.2, 0.0],
                refs: [Some(u64::from(GLOBAL_ENTITY_ID)), Some(wallet)],
                refs_len: 2,
            };
            mind.observe(&t).unwrap();
        }
    });
    assert_eq!(allocs, 0, "Mind::observe with ref_slots allocated {allocs}");
}

#[test]
fn same_ms_ref_has_zero_leakage() {
    let spec = make_spec(&["global", "wallet"]);
    let champ = synthetic_champion(&spec, &[]);
    let head = "win";

    // Run A: wallet 7 has events at ts=100, ts=200 (two of them!), then token 99 arrives at ts=200
    // referencing wallet 7. Strictly causal (< 200) means token 99 MUST only see wallet 7's ts=100 state!
    let m_with_same_ms = Mind::new(&spec, &champ, 64).unwrap();
    let h1 = m_with_same_ms.head(head).unwrap();
    m_with_same_ms
        .observe(&RefRow {
            entity: 7,
            global: false,
            ts: 100,
            kind: Kind::Wallet,
            x: [1.0, 0.5, 0.0],
            refs: [None, None],
            refs_len: 0,
        })
        .unwrap();
    m_with_same_ms
        .observe(&RefRow {
            entity: 7,
            global: false,
            ts: 200,
            kind: Kind::Wallet,
            x: [-4.0, 3.0, 1.0],
            refs: [None, None],
            refs_len: 0,
        })
        .unwrap();
    m_with_same_ms
        .observe(&RefRow {
            entity: 7,
            global: false,
            ts: 200,
            kind: Kind::Wallet,
            x: [5.0, -5.0, 0.0],
            refs: [None, None],
            refs_len: 0,
        })
        .unwrap();
    m_with_same_ms
        .observe(&RefRow {
            entity: 99,
            global: false,
            ts: 200,
            kind: Kind::Token,
            x: [0.2, 0.4, 1.0],
            refs: [None, Some(7)],
            refs_len: 2,
        })
        .unwrap();
    let p_at_200 = m_with_same_ms.p(h1, 99).unwrap();

    // Run B: wallet 7 ONLY has the ts=100 event (no ts=200 events). Token 99 at ts=200 must match bit-for-bit!
    let m_strict_prior = Mind::new(&spec, &champ, 64).unwrap();
    let h2 = m_strict_prior.head(head).unwrap();
    m_strict_prior
        .observe(&RefRow {
            entity: 7,
            global: false,
            ts: 100,
            kind: Kind::Wallet,
            x: [1.0, 0.5, 0.0],
            refs: [None, None],
            refs_len: 0,
        })
        .unwrap();
    m_strict_prior
        .observe(&RefRow {
            entity: 99,
            global: false,
            ts: 200,
            kind: Kind::Token,
            x: [0.2, 0.4, 1.0],
            refs: [None, Some(7)],
            refs_len: 2,
        })
        .unwrap();
    let p_prior_only = m_strict_prior.p(h2, 99).unwrap();
    assert_eq!(
        p_at_200.to_bits(),
        p_prior_only.to_bits(),
        "same-ms ref leaked: {p_at_200} vs {p_prior_only}"
    );

    // At ts=201 (strictly after ts=200), token 100 DOES see wallet 7's updated ts=200 state!
    m_with_same_ms
        .observe(&RefRow {
            entity: 100,
            global: false,
            ts: 201,
            kind: Kind::Token,
            x: [0.2, 0.4, 1.0],
            refs: [None, Some(7)],
            refs_len: 2,
        })
        .unwrap();
    m_strict_prior
        .observe(&RefRow {
            entity: 100,
            global: false,
            ts: 201,
            kind: Kind::Token,
            x: [0.2, 0.4, 1.0],
            refs: [None, Some(7)],
            refs_len: 2,
        })
        .unwrap();
    assert_ne!(
        m_with_same_ms.p(h1, 100).unwrap().to_bits(),
        m_strict_prior.p(h2, 100).unwrap().to_bits(),
        "ts=201 should see wallet 7's ts=200 state"
    );
}

#[test]
fn dag_mind_observe_matches_two_pass_champion_rescore_bit_for_bit() {
    let spec = make_spec(&["global", "wallet"]);
    let champ = synthetic_champion(&spec, &[]);

    // Build >= 2_400 chronological events across GLOBAL (0), 8 wallets (1..=8), and 32 tokens (100..132)
    // so the parallel Pass-1 + Pass-2 std::thread::scope path in champion_rescore_with_refs runs!
    struct Rec {
        tenant: u32,
        global: bool,
        kind: u16,
        ts: i64,
        feats: [f32; 4],
        refs: Vec<(u8, u32)>,
    }
    let mut recs = Vec::with_capacity(2_400);
    for i in 0..2_400usize {
        let ts = 1_000 + ((i / 2) as i64) * 5; // deliberate same-ms pairs!
        let rec = if i % 15 == 0 {
            Rec {
                tenant: GLOBAL_ENTITY_ID,
                global: true,
                kind: Kind::Macro.index(),
                ts,
                feats: [((i as f32) * 0.03).sin(), 0.25, 1.0, 0.0],
                refs: Vec::new(),
            }
        } else if i % 4 == 0 {
            let w = 1 + (i % 8) as u32;
            Rec {
                tenant: w,
                global: false,
                kind: Kind::Wallet.index(),
                ts,
                feats: [((i as f32) * 0.07).cos(), -0.4, 0.0, 1.0],
                refs: Vec::new(),
            }
        } else {
            let tok = 100 + (i % 32) as u32;
            let w = 1 + (i % 8) as u32;
            let refs = match i % 3 {
                0 => vec![(0, GLOBAL_ENTITY_ID), (1, w)],
                1 => vec![(1, w)],
                _ => vec![(0, GLOBAL_ENTITY_ID)],
            };
            Rec {
                tenant: tok,
                global: false,
                kind: Kind::Token.index(),
                ts,
                feats: [((i as f32) * 0.05).sin(), 0.6, 1.0, 0.0],
                refs,
            }
        };
        recs.push(rec);
    }

    // 1. Chronological live serving via Mind::observe().
    let mind = Mind::new(&spec, &champ, 256 * 16).unwrap();
    let h_win = mind.head("win").unwrap();
    let a_trade = mind.act("trade").unwrap();
    let mut live_win = vec![f32::NAN; recs.len()];
    let mut live_act = vec![watt_rl_sdk::rescore::NO_CHOICE; recs.len()];
    let mut act_scores = [0.0f32; 2];
    for (i, r) in recs.iter().enumerate() {
        let mut refs_arr = [None; MAX_REF_SLOTS];
        let mut refs_len = 0;
        for &(slot, tid) in &r.refs {
            refs_arr[usize::from(slot)] = Some(u64::from(tid));
            refs_len = refs_len.max(usize::from(slot) + 1);
        }
        struct LiveEv<'a> {
            r: &'a Rec,
            refs: [Option<u64>; MAX_REF_SLOTS],
            refs_len: usize,
        }
        impl Event for LiveEv<'_> {
            const FIELDS: &'static [FieldDesc] = &[];
            const KINDS: &'static [&'static str] = &[];
            const OBS_DIM: usize = 4;
            fn entity(&self) -> u64 {
                u64::from(self.r.tenant)
            }
            fn ts_ms(&self) -> i64 {
                self.r.ts
            }
            fn kind(&self) -> u16 {
                self.r.kind
            }
            fn encode(&self, slot: &mut [f32]) {
                slot[..4].copy_from_slice(&self.r.feats);
            }
            fn text(&self) -> Option<(f32, &[i8])> {
                None
            }
            fn global(&self) -> bool {
                self.r.global
            }
            fn refs(&self) -> &[Option<u64>] {
                &self.refs[..self.refs_len]
            }
        }
        let ev = LiveEv {
            r,
            refs: refs_arr,
            refs_len,
        };
        mind.observe(&ev).unwrap();
        if !r.global {
            live_win[i] = mind.p(h_win, u64::from(r.tenant)).unwrap();
            live_act[i] = mind
                .choose(a_trade, u64::from(r.tenant), &mut act_scores)
                .unwrap();
        }
    }

    // 2. 2-pass parallel DAG rescore via champion_rescore_with_refs().
    let lockbox: Vec<TapeEvent<'_>> = recs
        .iter()
        .map(|r| TapeEvent {
            tenant: r.tenant,
            group: None,
            global: r.global,
            event: SlotEvent {
                schema: &spec.events,
                kind: r.kind,
                ts_ms: r.ts,
                features: &r.feats,
            },
        })
        .collect();
    let ref_slices: Vec<&[(u8, u32)]> = recs.iter().map(|r| r.refs.as_slice()).collect();
    let rescored =
        champion_rescore_with_refs(&spec, &champ, &spec, &lockbox, &[], &ref_slices).unwrap();
    assert_eq!(rescored.unread, 0);

    let Some(HeadPreds::Value(res_win)) = &rescored.heads[0] else {
        panic!("expected value head 0");
    };
    let Some(HeadPreds::Act {
        choices: res_act, ..
    }) = &rescored.heads[1]
    else {
        panic!("expected act head 1");
    };
    for i in 0..recs.len() {
        if recs[i].global {
            assert!(res_win[i].is_nan());
            continue;
        }
        assert_eq!(
            res_win[i].to_bits(),
            live_win[i].to_bits(),
            "row {i} (tenant={} ts={}) win mismatch: rescore={} vs live={}",
            recs[i].tenant,
            recs[i].ts,
            res_win[i],
            live_win[i]
        );
        assert_eq!(res_act[i], live_act[i], "row {i} act mismatch");
    }

    // Confirm refs actually changed predictions compared to passing empty refs!
    let without_refs = champion_rescore(&spec, &champ, &spec, &lockbox, &[]).unwrap();
    let Some(HeadPreds::Value(no_ref_win)) = &without_refs.heads[0] else {
        panic!("expected value head 0");
    };
    let diffs = (0..recs.len())
        .filter(|&i| !recs[i].global && res_win[i].to_bits() != no_ref_win[i].to_bits())
        .count();
    assert!(
        diffs > 100,
        "expected refs to influence token predictions, got {diffs} diffs"
    );

    // 3. Cross-spec rescore: Gen N-1 champion (NO ref_slots) rescored on Gen N lockbox (WITH refs).
    let old_spec = make_spec(&[]);
    let old_champ = synthetic_champion(&old_spec, &[]);
    let old_with_refs =
        champion_rescore_with_refs(&old_spec, &old_champ, &spec, &lockbox, &[], &ref_slices)
            .unwrap();
    let old_no_refs = champion_rescore(&old_spec, &old_champ, &spec, &lockbox, &[]).unwrap();
    assert_eq!(old_with_refs.unread, 0);
    assert_eq!(old_with_refs.heads.len(), old_no_refs.heads.len());
    for (a, b) in old_with_refs.heads.iter().zip(&old_no_refs.heads) {
        match (a, b) {
            (Some(HeadPreds::Value(va)), Some(HeadPreds::Value(vb))) => {
                assert_eq!(
                    va.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    vb.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                );
            }
            (
                Some(HeadPreds::Act { choices: ca, .. }),
                Some(HeadPreds::Act { choices: cb, .. }),
            ) => {
                assert_eq!(ca, cb);
            }
            _ => assert_eq!(a, b),
        }
    }
}

#[test]
fn deltanet_and_mingru_ref_weight_safetensors_roundtrip() {
    let spec = make_spec(&["global", "wallet"]);
    let input = spec.input_schema();
    let h = 8;
    let ref_dim = 2 * REF_CTX_DIM;
    let ev = EventEmbeddings {
        hidden: h,
        v_type: 3,
        v_ent: 0,
        txt_dim: 0,
        ref_dim,
        type_emb: vec![0.1; 3 * h],
        ent_emb: Vec::new(),
        dt_w: vec![0.05; EVENT_DT_FEATURES * h],
        dt_b: vec![0.01; h],
        txt_w: Vec::new(),
        ref_w: (0..ref_dim * h)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
            .collect(),
    };
    ev.validate().unwrap();

    // DeltaNet roundtrip + step parity with ref_ctx.
    let n_heads = 2;
    let pd = 3 * h + 2 * n_heads;
    let dn = DeltaNetPolicy {
        obs_dim: input.dim as usize,
        hidden: h,
        n_heads,
        num_layers: 1,
        loops: 1,
        moe_experts: 0,
        moe_top_k: 0,
        moe_ff: 0,
        attn_every: 0,
        attn_window: 0,
        moe_pre_norm: false,
        final_norm: false,
        g_logit_cap: None,
        qk_norm: false,
        mhc_params: Vec::new(),
        enc_w: vec![0.1; h * input.dim as usize],
        enc_b: vec![0.0; h],
        layers: vec![DeltaNetLayer {
            w_in: vec![0.05; pd * h],
            b_in: vec![0.0; pd],
            w_out: vec![0.05; h * h],
            b_out: vec![0.0; h],
        }],
        swa_layers: vec![None],
        moe_layers: vec![None],
        heads: vec![watt_rl_sdk::DecisionHead::with_kind(
            "win",
            HeadKind::BinarySigmoid,
            2,
            h,
            vec![0.2; 2 * h],
            vec![0.0; 2],
        )
        .unwrap()],
        critic_w: Vec::new(),
        critic_b: Vec::new(),
        event: Some(ev.clone()),
    };
    let dn_bytes = dn.to_safetensors_bytes(&input);
    let dn_back = DeltaNetPolicy::from_safetensors_bytes(&dn_bytes).unwrap();
    assert_eq!(dn_back.event, dn.event);
    let rc = vec![0.5f32; ref_dim];
    let ein = EventInput {
        stream_id: 2,
        tenant_id: 7,
        dt_s: 1.0,
        emb_i8: None,
        ref_ctx: Some(&rc),
    };
    let (mut s1, mut s2) = (dn.new_state(), dn_back.new_state());
    dn.step_event(&[0.2, 0.3, 1.0, 0.0], &ein, &mut s1);
    dn_back.step_event(&[0.2, 0.3, 1.0, 0.0], &ein, &mut s2);
    assert_eq!(s1.x, s2.x);

    // MinGRU roundtrip + RuntimePolicy validation.
    let mut mg = MultiHeadPolicy::new(
        input.dim as usize,
        h,
        1,
        vec![0.1; h * input.dim as usize],
        vec![0.0; h],
        vec![vec![0.05; 3 * h * h]],
        vec![vec![0.0; 3 * h]],
        vec![watt_rl_sdk::DecisionHead::with_kind(
            "win",
            HeadKind::BinarySigmoid,
            2,
            h,
            vec![0.2; 2 * h],
            vec![0.0; 2],
        )
        .unwrap()],
        Vec::new(),
        0.0,
    )
    .unwrap();
    mg.event = Some(ev);
    let mg_bytes = mg.to_safetensors_bytes(&input);
    let (rp, loaded_schema) = watt_rl_sdk::RuntimePolicy::from_bytes(&mg_bytes, 0).unwrap();
    assert_eq!(loaded_schema.ref_slots, vec!["global", "wallet"]);
    assert_eq!(rp.ref_dim(), ref_dim);
}

fn shard_of_key(key: u64) -> usize {
    ((key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 60) as usize) % 16
}

fn keys_in_shard(target: usize, count: usize, start: u64) -> Vec<u64> {
    let mut out = Vec::with_capacity(count);
    let mut k = start;
    while out.len() < count {
        if shard_of_key(k) == target {
            out.push(k);
        }
        k += 1;
    }
    out
}

#[test]
fn clock_ref_ctx_touch_global_pin_and_pin_entity_eviction_safety() {
    assert_installed();
    let spec = make_spec(&["global", "wallet"]);
    let champ = synthetic_champion(&spec, &[]);

    // 1. shard_cap = 4 (`max_entities = 64` across 16 shards):
    //    GLOBAL_ENTITY_ID = 0 is auto-pinned in Shard 0 when `ref_slots` is non-empty and
    //    survives > 2 * shard_cap (12) burst insertions into Shard 0 with 0 allocs!
    let mind = Mind::new(&spec, &champ, 64).unwrap();
    let win = mind.head("win").unwrap();
    let g_ev = RefRow {
        entity: 0,
        global: true,
        ts: 1_000,
        kind: Kind::Macro,
        x: [0.9, -0.4, 0.2],
        refs: [None, None],
        refs_len: 0,
    };
    mind.observe(&g_ev).unwrap();
    let p_global_before = mind.p(win, u64::from(GLOBAL_ENTITY_ID)).unwrap();

    let s0_burst = keys_in_shard(0, 12, 1);
    assert_eq!(shard_of_key(u64::from(GLOBAL_ENTITY_ID)), 0);
    // Warm Shard 0 once (`GLOBAL_ENTITY_ID` lives on its own dedicated global shard), then
    // assert 0 allocs during >2*shard_cap eviction churn + `read_ref_ctx` touch.
    mind.observe(&RefRow {
        entity: s0_burst[0],
        global: false,
        ts: 1_900,
        kind: Kind::Token,
        x: [0.1, 0.2, 0.3],
        refs: [Some(u64::from(GLOBAL_ENTITY_ID)), None],
        refs_len: 1,
    })
    .unwrap();
    let ((), allocs) = count_allocs(|| {
        for (i, &ent) in s0_burst[1..].iter().enumerate() {
            let row = RefRow {
                entity: ent,
                global: false,
                ts: 2_000 + (i as i64) * 100,
                kind: Kind::Token,
                x: [0.1, 0.2, 0.3],
                refs: [Some(u64::from(GLOBAL_ENTITY_ID)), None],
                refs_len: 1,
            };
            mind.observe(&row).unwrap();
        }
    });
    assert_eq!(
        allocs, 0,
        "CLOCK eviction + read_ref_ctx touch must be 0-alloc"
    );
    assert_eq!(
        mind.p(win, u64::from(GLOBAL_ENTITY_ID)),
        Some(p_global_before),
        "GLOBAL_ENTITY_ID must survive >2*shard_cap burst in Shard 0"
    );

    // 2. Non-zero `ref_slots` entity (`hot_wallet` in Shard 3, shard_cap = 4):
    //    Fill Shard 3 with [hot_wallet, cold1, cold2, cold3].
    //    Insert 1 new entity `n1` to sweep CLOCK pass 1 (clearing all 4 referenced bits and evicting
    //    slot 0 = hot_wallet if untouched!). Instead, BEFORE `n1` arrives, insert `cold0` at slot 0
    //    so pass 1 clears all 4 bits and evicts `cold0`, then query `hot_wallet` via `read_ref_ctx`
    //    so ONLY `hot_wallet` gets `referenced = true`, and verify `cold2` is evicted before `hot_wallet`!
    let mind2 = Mind::new(&spec, &champ, 64).unwrap();
    let win2 = mind2.head("win").unwrap();
    let s3 = keys_in_shard(3, 8, 1_000);
    let (cold0, hot_wallet, cold2, cold3, n1, n2) = (s3[0], s3[1], s3[2], s3[3], s3[4], s3[5]);
    let observer_other_shard = keys_in_shard(5, 1, 5_000)[0];

    for (i, &ent) in [cold0, hot_wallet, cold2, cold3].iter().enumerate() {
        mind2
            .observe(&RefRow {
                entity: ent,
                global: false,
                ts: 1_000 + (i as i64) * 10,
                kind: Kind::Wallet,
                x: [0.2 + i as f32 * 0.1, -0.1, 0.0],
                refs: [None, None],
                refs_len: 0,
            })
            .unwrap();
    }
    // First eviction (`n1`) sweeps hand 0..4 clearing all `referenced` bits and evicts slot 0 (`cold0`),
    // leaving hand at slot 1 (`hot_wallet`) with `referenced = [true(n1), false(hot_wallet), false(cold2), false(cold3)]`.
    mind2
        .observe(&RefRow {
            entity: n1,
            global: false,
            ts: 2_000,
            kind: Kind::Token,
            x: [0.1, 0.1, 0.0],
            refs: [None, None],
            refs_len: 0,
        })
        .unwrap();
    assert!(mind2.p(win2, cold0).is_none());
    assert!(mind2.p(win2, hot_wallet).is_some());

    // Warm Shard 5 once before counting allocations on `read_ref_ctx` touch.
    mind2
        .observe(&RefRow {
            entity: observer_other_shard,
            global: false,
            ts: 2_500,
            kind: Kind::Token,
            x: [0.1, 0.0, 0.0],
            refs: [None, None],
            refs_len: 0,
        })
        .unwrap();

    // Now query `hot_wallet` via `read_ref_ctx` from another shard (never calling observe on `hot_wallet`!):
    // this MUST set `referenced[1] = true` lock-freely with 0 allocs.
    let (r_touch, a_touch) = count_allocs(|| {
        mind2.observe(&RefRow {
            entity: observer_other_shard,
            global: false,
            ts: 3_000,
            kind: Kind::Token,
            x: [0.3, 0.2, 0.0],
            refs: [None, Some(hot_wallet)],
            refs_len: 2,
        })
    });
    r_touch.unwrap();
    assert_eq!(a_touch, 0);

    // Next insertion (`n2`) checks hand = slot 1 (`hot_wallet`) -> referenced == true -> skips it and
    // evicts slot 2 (`cold2`) instead! Without `read_ref_ctx` touch, `hot_wallet` would have been evicted!
    mind2
        .observe(&RefRow {
            entity: n2,
            global: false,
            ts: 4_000,
            kind: Kind::Token,
            x: [0.4, -0.2, 0.0],
            refs: [None, None],
            refs_len: 0,
        })
        .unwrap();
    assert!(
        mind2.p(win2, hot_wallet).is_some(),
        "hot_wallet queried via read_ref_ctx must refresh CLOCK recency and survive eviction"
    );
    assert!(
        mind2.p(win2, cold2).is_none(),
        "unreferenced cold2 must be evicted ahead of ref_ctx-touched hot_wallet"
    );

    // 3. `Mind::pin_entity` pins custom entities up to `shard_cap - 1`, survives hot-reload & bursts.
    let s7 = keys_in_shard(7, 12, 10_000);
    assert!(mind2.pin_entity(s7[0]));
    assert!(mind2.pin_entity(s7[0])); // idempotent
    assert!(mind2.pin_entity(s7[1]));
    assert!(mind2.pin_entity(s7[2]));
    assert!(
        !mind2.pin_entity(s7[3]),
        "shard_cap=4 must allow at most 3 pins (leaving >=1 evictable slot)"
    );
    // Hot-reload preserves pins!
    mind2.install(&champ).unwrap();
    for (i, &ent) in s7.iter().enumerate() {
        mind2
            .observe(&RefRow {
                entity: ent,
                global: false,
                ts: 10_000 + (i as i64) * 50,
                kind: Kind::Token,
                x: [0.2, 0.1, 0.0],
                refs: [None, None],
                refs_len: 0,
            })
            .unwrap();
    }
    for &pinned_ent in &s7[..3] {
        assert!(
            mind2.p(win2, pinned_ent).is_some(),
            "pinned entity {pinned_ent} must survive burst after hot-reload"
        );
    }

    // 4. `shard_cap == 1` (`max_entities = 16`): pin_entity returns false and CLOCK never infinite-loops!
    let tiny = Mind::new(&spec, &champ, 16).unwrap();
    let win_t = tiny.head("win").unwrap();
    assert!(!tiny.pin_entity(u64::from(GLOBAL_ENTITY_ID)));
    assert!(!tiny.pin_entity(s0_burst[0]));
    tiny.observe(&g_ev).unwrap();
    for (i, &ent) in s0_burst[..4].iter().enumerate() {
        tiny.observe(&RefRow {
            entity: ent,
            global: false,
            ts: 2_000 + (i as i64) * 100,
            kind: Kind::Token,
            x: [0.5, -0.2, 0.0],
            refs: [Some(u64::from(GLOBAL_ENTITY_ID)), None],
            refs_len: 1,
        })
        .unwrap();
    }
    assert!(tiny.p(win_t, s0_burst[3]).is_some());
}
