//! End-to-end parity, hazard-splitting, concurrency, and zero-alloc verification for
//! `Mind::observe_wave` (single-champion and multi-member ensembles) across DeltaNet (+ SWA + MoE +
//! `ref_slots`) and MinGRU (+ `loops` + `with_adaptive_loops`).

use std::alloc::System;
use std::sync::Arc;

use watt_alloc_count::{assert_installed, count as count_allocs, Counting};
use watt_rl_sdk::event::{Category, Event, EventField, FieldDesc};
use watt_rl_sdk::mind::{synthetic_champion, Mind};
use watt_rl_sdk::{GLOBAL_ENTITY_ID, REF_CTX_DIM};
use watt_train_schema::export as key;
use watt_train_schema::spec::{ActDef, EventSchema, FieldSpec, FieldType, OutcomeDef, ProjectSpec};

#[global_allocator]
static ALLOC: Counting<System> = Counting(System);

const OBS: usize = 6;

#[derive(Clone, Copy)]
enum Kind {
    Macro,
    Swap,
    Transfer,
}
impl Category for Kind {
    const VARIANTS: &'static [&'static str] = &["Macro", "Swap", "Transfer"];
    fn index(self) -> u16 {
        self as u16
    }
}

#[derive(Clone, Copy)]
struct WaveRow {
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

impl Event for WaveRow {
    const FIELDS: &'static [FieldDesc] = &[
        num("f0"),
        num("f1"),
        num("f2"),
        num("f3"),
        num("f4"),
        num("f5"),
    ];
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
    let f = |name: &str, slot: u32| FieldSpec {
        name: name.into(),
        ty: FieldType::Number,
        slot,
        width: 1,
        variants: Vec::new(),
        target_only: None,
    };
    ProjectSpec {
        schema: 1,
        project: "wave-test".into(),
        model: "Wave".into(),
        events: EventSchema {
            kinds: Kind::VARIANTS.iter().map(|s| (*s).to_string()).collect(),
            fields: (0..OBS).map(|i| f(&format!("f{i}"), i as u32)).collect(),
            obs_dim: OBS as u32,
            emb_dim: 0,
            emb_model: None,
            schema_hash: "0001".into(),
            ref_slots: ref_slots.iter().map(|s| (*s).to_string()).collect(),
            target_only_kinds: Vec::new(),
        },
        outcomes: vec![OutcomeDef {
            name: "win".into(),
            query: "occurs(Swap).within(1h)".into(),
            quantiles: Vec::new(),
            live: None,
            scope: None,
            critical: None,
        }],
        acts: vec![ActDef {
            name: "act".into(),
            kind: "Swap".into(),
            field: "f0".into(),
            choices: vec!["Skip".into(), "Buy".into(), "Sell".into()],
            reward: "occurs(Swap).within(1h)".into(),
            ..ActDef::default()
        }],
        ranks: Vec::new(),
        latency_us: None,
        simulator: None,
        rows: None,
        explore_eps: None,
        ensemble_k: None,
        ensemble_beta: None,
    }
}

fn pack_safetensors(meta: &str, tensors: Vec<(String, Vec<usize>, Vec<f32>)>) -> Vec<u8> {
    use std::fmt::Write as _;
    let mut header = String::from("{");
    let mut off = 0usize;
    let mut blob = Vec::new();
    for (name, shape, data) in tensors {
        let len = data.len() * 4;
        let _ = write!(
            header,
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":{shape:?},\"data_offsets\":[{off},{}]}},",
            off + len
        );
        for v in data {
            blob.extend_from_slice(&v.to_le_bytes());
        }
        off += len;
    }
    header.push_str("\"__metadata__\":{");
    header.push_str(meta);
    header.push_str("}}");
    let mut out = Vec::with_capacity(8 + header.len() + blob.len());
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&blob);
    out
}

fn det_tensor(
    name: String,
    shape: Vec<usize>,
    scale: f32,
    seed: usize,
) -> (String, Vec<usize>, Vec<f32>) {
    let n: usize = shape.iter().product();
    let data: Vec<f32> = (0..n)
        .map(|i| {
            let x = ((i.wrapping_mul(2654435761) ^ seed.wrapping_mul(374761393)) % 997) as f32;
            (x / 997.0 - 0.5) * scale
        })
        .collect();
    (name, shape, data)
}

struct DnCfg {
    hidden: usize,
    layers: usize,
    n_heads: usize,
    attn_every: usize,
    attn_window: usize,
    moe_experts: usize,
    moe_top_k: usize,
    moe_ff: usize,
    seed_off: usize,
}

fn build_deltanet_champion(spec: &ProjectSpec, cfg: DnCfg) -> Vec<u8> {
    use std::fmt::Write as _;
    let DnCfg {
        hidden,
        layers,
        n_heads,
        attn_every,
        attn_window,
        moe_experts,
        moe_top_k,
        moe_ff,
        seed_off,
    } = cfg;
    let input = spec.input_schema();
    let obs = input.dim as usize;
    let pd = 3 * hidden + 2 * n_heads;
    let mut tensors = vec![
        det_tensor("enc.weight".into(), vec![obs, hidden], 0.6, 1 + seed_off),
        det_tensor("enc.bias".into(), vec![hidden], 0.1, 2 + seed_off),
    ];
    for l in 0..layers {
        let s = 10 + l * 20 + seed_off;
        if attn_every > 0 && (l + 1).is_multiple_of(attn_every) {
            tensors.push(det_tensor(
                format!("layers.{l}.attn.qkv.weight"),
                vec![hidden, 3 * hidden],
                0.3,
                s,
            ));
            tensors.push(det_tensor(
                format!("layers.{l}.attn.qkv.bias"),
                vec![3 * hidden],
                0.05,
                s + 1,
            ));
            tensors.push(det_tensor(
                format!("layers.{l}.attn.out_proj.weight"),
                vec![hidden, hidden],
                0.3,
                s + 2,
            ));
            tensors.push(det_tensor(
                format!("layers.{l}.attn.out_proj.bias"),
                vec![hidden],
                0.05,
                s + 3,
            ));
        } else {
            tensors.push(det_tensor(
                format!("layers.{l}.in_proj.weight"),
                vec![hidden, pd],
                0.3,
                s,
            ));
            tensors.push(det_tensor(
                format!("layers.{l}.in_proj.bias"),
                vec![pd],
                0.05,
                s + 1,
            ));
            tensors.push(det_tensor(
                format!("layers.{l}.out_proj.weight"),
                vec![hidden, hidden],
                0.3,
                s + 2,
            ));
            tensors.push(det_tensor(
                format!("layers.{l}.out_proj.bias"),
                vec![hidden],
                0.05,
                s + 3,
            ));
        }
        if moe_experts > 0 {
            tensors.push(det_tensor(
                format!("layers.{l}.moe.router.weight"),
                vec![hidden, moe_experts],
                0.4,
                s + 4,
            ));
            tensors.push(det_tensor(
                format!("layers.{l}.moe.router.bias"),
                vec![moe_experts],
                0.1,
                s + 5,
            ));
            for e in 0..moe_experts {
                let es = s + 6 + e * 4;
                tensors.push(det_tensor(
                    format!("layers.{l}.moe.experts.{e}.w1.weight"),
                    vec![hidden, moe_ff],
                    0.3,
                    es,
                ));
                tensors.push(det_tensor(
                    format!("layers.{l}.moe.experts.{e}.w1.bias"),
                    vec![moe_ff],
                    0.05,
                    es + 1,
                ));
                tensors.push(det_tensor(
                    format!("layers.{l}.moe.experts.{e}.w2.weight"),
                    vec![moe_ff, hidden],
                    0.3,
                    es + 2,
                ));
                tensors.push(det_tensor(
                    format!("layers.{l}.moe.experts.{e}.w2.bias"),
                    vec![hidden],
                    0.05,
                    es + 3,
                ));
            }
        }
    }
    // Head 0: binary outcome `win` (width 2); Head 1: discrete act `act` (width 3) + Q/V.
    tensors.push(det_tensor(
        key::actor_weight(0),
        vec![hidden, 2],
        0.8,
        200 + seed_off,
    ));
    tensors.push(det_tensor(key::actor_bias(0), vec![2], 0.1, 201 + seed_off));
    tensors.push(det_tensor(
        key::actor_weight(1),
        vec![hidden, 3],
        0.8,
        202 + seed_off,
    ));
    tensors.push(det_tensor(key::actor_bias(1), vec![3], 0.1, 203 + seed_off));
    tensors.push(det_tensor(
        "q.1.weight".into(),
        vec![hidden, 3],
        0.5,
        204 + seed_off,
    ));
    tensors.push(det_tensor("q.1.bias".into(), vec![3], 0.05, 205 + seed_off));
    tensors.push(det_tensor(
        "v.1.weight".into(),
        vec![hidden, 1],
        0.5,
        206 + seed_off,
    ));
    tensors.push(det_tensor("v.1.bias".into(), vec![1], 0.05, 207 + seed_off));

    let ref_dim = spec.events.ref_slots.len() * REF_CTX_DIM;
    let types = spec.events.kinds.len();
    tensors.push(det_tensor(
        "event.type_emb".into(),
        vec![types, hidden],
        0.3,
        300 + seed_off,
    ));
    tensors.push(det_tensor(
        "event.dt.weight".into(),
        vec![9, hidden],
        0.2,
        301 + seed_off,
    ));
    tensors.push(det_tensor(
        "event.dt.bias".into(),
        vec![hidden],
        0.05,
        302 + seed_off,
    ));
    if ref_dim > 0 {
        tensors.push(det_tensor(
            key::EVENT_REF_WEIGHT.into(),
            vec![ref_dim, hidden],
            0.4,
            303 + seed_off,
        ));
    }

    let mut meta = String::new();
    let _ = write!(
        meta,
        "\"arch\":\"deltanet\",\"obs_dim\":\"{obs}\",\"hidden\":\"{hidden}\",\
         \"n_heads\":\"{n_heads}\",\"layers\":\"{layers}\",\
         \"attn_every\":\"{attn_every}\",\"attn_window\":\"{attn_window}\",\
         \"moe_experts\":\"{moe_experts}\",\"moe_top_k\":\"{moe_top_k}\",\"moe_ff\":\"{moe_ff}\",\
         \"num_heads\":\"2\",\"head_dims\":\"2,3\",\"head_kinds\":\"binary,discrete\",\
         \"head_names\":\"win,act\",\"event_tokens\":\"1\",\"event_v_type\":\"{types}\",\
         \"event_v_ent\":\"0\",\"event_txt_dim\":\"0\",\"event_dt_scales\":\"4\""
    );
    if ref_dim > 0 {
        let _ = write!(
            meta,
            ",\"{}\":\"{ref_dim}\",\"{}\":\"{REF_CTX_DIM}\"",
            key::EVENT_REF_DIM,
            key::EVENT_REF_CTX_DIM
        );
    }
    meta.push_str(",\"input_schema\":");
    watt_train_schema::json::push_str(&mut meta, &input.to_json());
    pack_safetensors(&meta, tensors)
}

fn make_row(entity: u64, ts: i64, step: usize, global: bool, refs: &[Option<u64>]) -> WaveRow {
    let mut x = [0.0f32; OBS];
    for (k, slot) in x.iter_mut().enumerate() {
        *slot = (((entity as usize * 13 + step * 7 + k * 5) % 29) as f32 - 14.0) * 0.1;
    }
    let mut rbuf = [None; 2];
    for (dst, &src) in rbuf.iter_mut().zip(refs.iter()) {
        *dst = src;
    }
    WaveRow {
        entity,
        global,
        ts,
        kind: match step % 3 {
            0 => Kind::Macro,
            1 => Kind::Swap,
            _ => Kind::Transfer,
        },
        x,
        refs: rbuf,
        refs_len: refs.len().min(2),
    }
}

fn assert_minds_match(seq: &Mind, wave: &Mind, entities: &[u64], tol: f32) {
    let win_s = seq.head("win").unwrap();
    let win_w = wave.head("win").unwrap();
    let act_s = seq.act("act").unwrap();
    let act_w = wave.act("act").unwrap();
    for &ent in entities {
        let ps = seq.p(win_s, ent);
        let pw = wave.p(win_w, ent);
        match (ps, pw) {
            (Some(a), Some(b)) => assert!(
                (a - b).abs() <= tol,
                "entity {ent} win p mismatch: seq={a} wave={b} diff={}",
                (a - b).abs()
            ),
            (None, None) => {}
            _ => panic!("entity {ent} win presence mismatch: seq={ps:?} wave={pw:?}"),
        }
        let (mut ss, mut sw) = ([0.0f32; 3], [0.0f32; 3]);
        let cs = seq.choose(act_s, ent, &mut ss);
        let cw = wave.choose(act_w, ent, &mut sw);
        assert_eq!(
            cs, cw,
            "entity {ent} choose mismatch: seq={ss:?} wave={sw:?}"
        );
        for k in 0..3 {
            assert!(
                (ss[k] - sw[k]).abs() <= tol,
                "entity {ent} act logit[{k}] mismatch: seq={} wave={}",
                ss[k],
                sw[k]
            );
        }
        if let (Some(vs), Some(vw)) = (seq.value(act_s, ent), wave.value(act_w, ent)) {
            assert!(
                (vs - vw).abs() <= tol,
                "entity {ent} value mismatch: seq={vs} wave={vw}"
            );
        }
    }
}

#[test]
fn deltanet_swa_moe_ref_slots_wave_matches_sequential_and_is_zero_alloc() {
    assert_installed();
    let spec = make_spec(&["global", "token"]);
    let bytes = build_deltanet_champion(
        &spec,
        DnCfg {
            hidden: 64,
            layers: 4,
            n_heads: 4,
            attn_every: 2,
            attn_window: 16,
            moe_experts: 4,
            moe_top_k: 2,
            moe_ff: 32,
            seed_off: 0,
        },
    );
    let seq = Mind::open(&spec.events, &bytes, 256).unwrap();
    let wave = Mind::open(&spec.events, &bytes, 256).unwrap();

    // 1. Seed a global macro event at ts=100, then 4 waves of 16 distinct entities + 1 wave of 6.
    let global_ev = make_row(0, 100, 0, true, &[]);
    seq.observe(&global_ev).unwrap();
    wave.observe_wave(&[global_ev]).unwrap();

    let mut all_entities = vec![u64::from(GLOBAL_ENTITY_ID)];
    let mut ts = 200i64;
    for w_idx in 0..5usize {
        let count = if w_idx == 4 { 6 } else { 16 };
        let mut batch = Vec::with_capacity(count);
        for i in 0..count {
            let ent = 100 + (i as u64) + if w_idx == 2 { 16 } else { 0 };
            if !all_entities.contains(&ent) {
                all_entities.push(ent);
            }
            let ref_tok = if w_idx >= 1 {
                Some(100 + ((i + 3) % 16) as u64)
            } else {
                None
            };
            // Note: in wave w_idx >= 1, ref_tok may overlap an entity in the same wave;
            // observe_wave must auto-split on intra-wave RAW hazards and match sequential!
            batch.push(make_row(
                ent,
                ts,
                w_idx * 16 + i,
                false,
                &[Some(u64::from(GLOBAL_ENTITY_ID)), ref_tok],
            ));
        }
        ts += 100;
        for e in &batch {
            seq.observe(e).unwrap();
        }
        wave.observe_wave(&batch).unwrap();
    }
    assert_minds_match(&seq, &wave, &all_entities, 1e-4);

    // 2. Verify 0 heap allocations once warm on a 16-event conflict-free DeltaNet+SWA+MoE+ref wave.
    let mut fixed = [make_row(0, 0, 0, false, &[]); 16];
    for (i, slot) in fixed.iter_mut().enumerate() {
        *slot = make_row(
            200 + i as u64,
            ts,
            i,
            false,
            &[Some(u64::from(GLOBAL_ENTITY_ID)), Some(100)],
        );
    }
    // Warm up `attn_window` (16) steps so lazy geometric SWA KV rings reach steady-state capacity,
    // then verify strictly 0 heap allocations forever across 32 subsequent waves.
    for w in 0..16 {
        ts += 100;
        for (i, slot) in fixed.iter_mut().enumerate() {
            slot.ts = ts;
            slot.x[0] = (w as f32) * 0.01 + (i as f32) * 0.05;
        }
        wave.observe_wave(&fixed).unwrap();
    }
    for step in 0..32 {
        ts += 100;
        for (i, slot) in fixed.iter_mut().enumerate() {
            slot.ts = ts;
            slot.x[0] = (step as f32) * 0.01 + (i as f32) * 0.05;
        }
        let (res, allocs) = count_allocs(|| wave.observe_wave(&fixed));
        res.unwrap();
        assert_eq!(
            allocs, 0,
            "warm DeltaNet+SWA+MoE observe_wave allocated {allocs}"
        );
    }
}

#[test]
fn mingru_loops_and_adaptive_wave_matches_sequential() {
    let spec = make_spec(&[]);
    let bytes = synthetic_champion(&spec, &[]);
    for (lo, hi, eps) in [(0u8, 0u8, 0.0f32), (2, 2, 0.0), (1, 3, 0.05)] {
        let mut seq = Mind::open(&spec.events, &bytes, 128).unwrap();
        let mut wave = Mind::open(&spec.events, &bytes, 128).unwrap();
        if hi > 0 {
            seq = seq.with_adaptive_loops(lo, hi, eps);
            wave = wave.with_adaptive_loops(lo, hi, eps);
        }
        let mut entities = Vec::new();
        for w in 0..4usize {
            let mut batch = Vec::new();
            for i in 0..14usize {
                let ent = 10 + i as u64;
                if !entities.contains(&ent) {
                    entities.push(ent);
                }
                batch.push(make_row(ent, (w as i64 + 1) * 500, w * 14 + i, false, &[]));
            }
            for e in &batch {
                seq.observe(e).unwrap();
            }
            wave.observe_wave(&batch).unwrap();
        }
        assert_minds_match(&seq, &wave, &entities, 1e-4);
    }
}

#[test]
#[ignore]
fn bench_observe_wave_quant_scale() {
    use std::time::Instant;
    let spec = make_spec(&["global", "token"]);
    for (label, hidden, layers, n_heads, moe) in [
        ("DeltaNet H=352 L=4 (Lilypad/Quant dense)", 352, 4, 11, 0),
        ("DeltaNet H=512 L=4 MoE=4 top2", 512, 4, 16, 4),
    ] {
        let moe_ff = if moe > 0 { hidden / 2 } else { 0 };
        let bytes = build_deltanet_champion(
            &spec,
            DnCfg {
                hidden,
                layers,
                n_heads,
                attn_every: 0,
                attn_window: 0,
                moe_experts: moe,
                moe_top_k: if moe > 0 { 2 } else { 0 },
                moe_ff,
                seed_off: 0,
            },
        );
        let n_waves = 32usize;
        let waves: Vec<Vec<WaveRow>> = (0..n_waves)
            .map(|w| {
                (0..16u64)
                    .map(|i| {
                        make_row(
                            1000 + i,
                            (w as i64 + 1) * 100,
                            w * 16 + i as usize,
                            false,
                            &[Some(0), None],
                        )
                    })
                    .collect()
            })
            .collect();
        let total_events = n_waves * 16;

        let seq_mind = Mind::open(&spec.events, &bytes, 256).unwrap();
        for e in &waves[0] {
            seq_mind.observe(e).unwrap();
        }
        let t0 = Instant::now();
        for w in &waves {
            for e in w {
                seq_mind.observe(e).unwrap();
            }
        }
        let seq_s = t0.elapsed().as_secs_f64();

        let wave_mind = Mind::open(&spec.events, &bytes, 256).unwrap();
        wave_mind.observe_wave(&waves[0]).unwrap();
        let t1 = Instant::now();
        for w in &waves {
            wave_mind.observe_wave(w).unwrap();
        }
        let wave_s = t1.elapsed().as_secs_f64();

        // 8-thread parallel wave replay over disjoint entity partitions.
        let par_mind = Arc::new(Mind::open(&spec.events, &bytes, 2048).unwrap());
        let threads = 8usize;
        let per_thread_waves = n_waves;
        let thread_waves: Vec<Vec<Vec<WaveRow>>> = (0..threads)
            .map(|tid| {
                (0..per_thread_waves)
                    .map(|w| {
                        (0..16u64)
                            .map(|i| {
                                make_row(
                                    (tid as u64 + 1) * 1000 + i,
                                    (w as i64 + 1) * 100,
                                    w * 16 + i as usize,
                                    false,
                                    &[Some(0), None],
                                )
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect();
        for tw in &thread_waves {
            par_mind.observe_wave(&tw[0]).unwrap();
        }
        let t2 = Instant::now();
        std::thread::scope(|s| {
            for tw in &thread_waves {
                let m = Arc::clone(&par_mind);
                s.spawn(move || {
                    for w in tw {
                        m.observe_wave(w).unwrap();
                    }
                });
            }
        });
        let par_s = t2.elapsed().as_secs_f64();
        let par_events = threads * per_thread_waves * 16;

        let seq_ev_s = total_events as f64 / seq_s;
        let wave_ev_s = total_events as f64 / wave_s;
        let par_ev_s = par_events as f64 / par_s;
        eprintln!(
            "{label}:\n  1T observe():      {:7.0} ev/s ({:5.1} µs/ev) -> 724k ev = {:5.1}s\n  1T observe_wave(): {:7.0} ev/s ({:5.1} µs/ev) -> 724k ev = {:5.1}s  ({:.2}x vs 1T observe)\n  8T observe_wave(): {:7.0} ev/s ({:5.1} µs/ev) -> 724k ev = {:5.1}s  ({:.2}x vs 1T observe)",
            seq_ev_s,
            1e6 / seq_ev_s,
            724_000.0 / seq_ev_s,
            wave_ev_s,
            1e6 / wave_ev_s,
            724_000.0 / wave_ev_s,
            wave_ev_s / seq_ev_s,
            par_ev_s,
            1e6 / par_ev_s,
            724_000.0 / par_ev_s,
            par_ev_s / seq_ev_s,
        );
    }
}

#[test]
fn duplicate_entity_and_ref_hazards_auto_split_exactly() {
    let spec = make_spec(&["global", "token"]);
    let bytes = build_deltanet_champion(
        &spec,
        DnCfg {
            hidden: 32,
            layers: 2,
            n_heads: 4,
            attn_every: 0,
            attn_window: 0,
            moe_experts: 0,
            moe_top_k: 0,
            moe_ff: 0,
            seed_off: 7,
        },
    );
    let seq = Mind::open(&spec.events, &bytes, 128).unwrap();
    let wave = Mind::open(&spec.events, &bytes, 128).unwrap();

    // Deliberately pack duplicate entities AND intra-wave ref RAW edges into ONE slice.
    let mixed = vec![
        make_row(0, 10, 0, true, &[]),
        make_row(1, 20, 1, false, &[Some(0), None]),
        make_row(2, 20, 2, false, &[Some(0), None]),
        make_row(1, 30, 3, false, &[Some(0), Some(2)]), // duplicate entity 1 + reads 2
        make_row(3, 40, 4, false, &[Some(0), Some(1)]), // reads entity 1 updated at ts=30
        make_row(4, 40, 5, false, &[Some(0), Some(2)]),
        make_row(3, 50, 6, false, &[Some(0), Some(4)]), // duplicate entity 3 + reads 4
        make_row(5, 50, 7, false, &[Some(0), Some(3)]), // reads entity 3
    ];
    for e in &mixed {
        seq.observe(e).unwrap();
    }
    wave.observe_wave(&mixed).unwrap();
    assert_minds_match(&seq, &wave, &[0, 1, 2, 3, 4, 5], 1e-4);
}

#[test]
fn concurrent_multithread_observe_wave_and_ensemble_match_sequential() {
    let spec = make_spec(&[]);
    let dn_bytes = build_deltanet_champion(
        &spec,
        DnCfg {
            hidden: 32,
            layers: 2,
            n_heads: 4,
            attn_every: 0,
            attn_window: 0,
            moe_experts: 4,
            moe_top_k: 2,
            moe_ff: 16,
            seed_off: 3,
        },
    );
    let mg_bytes = synthetic_champion(&spec, &[]);

    // 1. Concurrent 8-thread observe_wave across disjoint entity ranges (zero deadlocks, exact match).
    let seq = Mind::open(&spec.events, &dn_bytes, 512).unwrap();
    let shared = Arc::new(Mind::open(&spec.events, &dn_bytes, 512).unwrap());
    let mut handles = Vec::new();
    let mut all_ents = Vec::new();
    for tid in 0..8u64 {
        let mut rows = Vec::new();
        for step in 0..3usize {
            for i in 0..12u64 {
                let ent = tid * 100 + i;
                if step == 0 {
                    all_ents.push(ent);
                }
                rows.push(make_row(
                    ent,
                    (step as i64 + 1) * 100,
                    step * 12 + i as usize,
                    false,
                    &[],
                ));
            }
        }
        for r in &rows {
            seq.observe(r).unwrap();
        }
        let m = Arc::clone(&shared);
        handles.push(std::thread::spawn(move || {
            for chunk in rows.chunks(12) {
                m.observe_wave(chunk).unwrap();
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    assert_minds_match(&seq, &shared, &all_ents, 1e-4);

    // 2. Unified Mind::observe_wave parity across heterogeneous [DeltaNet, MinGRU] members.
    let ens_seq = Mind::open_members(
        &spec.events,
        &[dn_bytes.as_slice(), mg_bytes.as_slice()],
        128,
    )
    .unwrap();
    let ens_wave = Mind::open_members(
        &spec.events,
        &[dn_bytes.as_slice(), mg_bytes.as_slice()],
        128,
    )
    .unwrap();
    let batch: Vec<_> = (0..16u64)
        .map(|i| make_row(500 + i, 1000, i as usize, false, &[]))
        .collect();
    for e in &batch {
        ens_seq.observe(e).unwrap();
    }
    ens_wave.observe_wave(&batch).unwrap();
    let win_s = ens_seq.head("win").unwrap();
    let win_w = ens_wave.head("win").unwrap();
    for i in 0..16u64 {
        let (ms, ss) = ens_seq.score(win_s, 500 + i).unwrap();
        let (mw, sw) = ens_wave.score(win_w, 500 + i).unwrap();
        assert!((ms - mw).abs() <= 1e-4 && (ss - sw).abs() <= 1e-4);
    }
}

#[test]
fn out_of_order_ts_on_global_and_entity_streams_preserves_causal_ref_ctx() {
    let spec = make_spec(&["market"]);
    let bytes = build_deltanet_champion(
        &spec,
        DnCfg {
            hidden: 32,
            layers: 2,
            n_heads: 4,
            attn_every: 0,
            attn_window: 0,
            moe_experts: 0,
            moe_top_k: 0,
            moe_ff: 0,
            seed_off: 7,
        },
    );
    let mind = Mind::open(&spec.events, &bytes, 64).unwrap();
    let win = mind.head("win").unwrap();

    // Advance GLOBAL at t=1000, then t=3000, then a late out-of-order GLOBAL event at t=1500.
    // `ctx_cur_ts` must remain monotonic (>= 3000) so an entity querying at t=2000 still sees
    // the pre-3000 `ctx_prev` (from t=1000) and NEVER leaks post-3000 state!
    mind.observe(&make_row(0, 1_000, 1, true, &[])).unwrap();
    let ref_mind = Mind::open(&spec.events, &bytes, 64).unwrap();
    ref_mind.observe(&make_row(0, 1_000, 1, true, &[])).unwrap();
    ref_mind.observe(&make_row(0, 3_000, 2, true, &[])).unwrap();

    mind.observe(&make_row(0, 3_000, 2, true, &[])).unwrap();
    mind.observe(&make_row(0, 1_500, 99, true, &[])).unwrap(); // late out-of-order GLOBAL!

    let q_ev = make_row(77, 2_000, 5, false, &[Some(u64::from(GLOBAL_ENTITY_ID))]);
    mind.observe(&q_ev).unwrap();
    ref_mind.observe(&q_ev).unwrap();
    let p_ooo = mind.p(win, 77).unwrap();
    let p_ref = ref_mind.p(win, 77).unwrap();
    assert!(
        (p_ooo - p_ref).abs() <= 1e-6,
        "out-of-order GLOBAL event must not leak post-3000 latent to t=2000 query: {p_ooo} vs {p_ref}"
    );
    // Out-of-order entity event must also succeed cleanly without panics or NaN.
    mind.observe(&make_row(
        77,
        1_000,
        6,
        false,
        &[Some(u64::from(GLOBAL_ENTITY_ID))],
    ))
    .unwrap();
    assert!(mind.p(win, 77).unwrap().is_finite());
}

#[test]
fn k8_deltanet_wtens01_member_threads_bit_exact_and_speedup() {
    use std::time::Instant;
    let spec = make_spec(&["market"]);
    let members: Vec<Vec<u8>> = (0..8usize)
        .map(|m| {
            build_deltanet_champion(
                &spec,
                DnCfg {
                    hidden: 128,
                    layers: 2,
                    n_heads: 4,
                    attn_every: 0,
                    attn_window: 0,
                    moe_experts: 0,
                    moe_top_k: 0,
                    moe_ff: 0,
                    seed_off: (m + 1) * 13,
                },
            )
        })
        .collect();
    let refs: Vec<&[u8]> = members.iter().map(Vec::as_slice).collect();
    let bundle = watt_rl_sdk::mind::pack_ensemble(&refs).unwrap();

    let wave: Vec<_> = (0..16u64)
        .map(|i| make_row(100 + i, 10_000, i as usize, false, &[Some(0)]))
        .collect();

    let seq = Mind::new(&spec, &bundle, 256).unwrap();
    let par4 = Mind::new(&spec, &bundle, 256)
        .unwrap()
        .with_member_threads(4);
    let par8 = Mind::new(&spec, &bundle, 256)
        .unwrap()
        .with_member_threads(8);

    // Warm up GLOBAL + all 16 entity slots.
    let g_ev = make_row(0, 1_000, 1, true, &[]);
    seq.observe(&g_ev).unwrap();
    par4.observe(&g_ev).unwrap();
    par8.observe(&g_ev).unwrap();
    seq.observe_wave(&wave).unwrap();
    par4.observe_wave(&wave).unwrap();
    par8.observe_wave(&wave).unwrap();

    // 0-ULP bit-exact parity across all 16 entities!
    let (hs, h4, h8) = (
        seq.head("win").unwrap(),
        par4.head("win").unwrap(),
        par8.head("win").unwrap(),
    );
    for i in 0..16u64 {
        let ent = 100 + i;
        assert_eq!(
            par4.p(h4, ent).map(f32::to_bits),
            seq.p(hs, ent).map(f32::to_bits)
        );
        assert_eq!(
            par8.p(h8, ent).map(f32::to_bits),
            seq.p(hs, ent).map(f32::to_bits)
        );
    }

    // Measure sustained wave latency (20 waves of B=16 = 320 events x 8 DeltaNet H=128 L=2 members).
    let waves = 20usize;
    let t1 = Instant::now();
    for _ in 0..waves {
        seq.observe_wave(&wave).unwrap();
    }
    let dt1 = t1.elapsed().as_secs_f64() * 1000.0 / waves as f64;

    let t4 = Instant::now();
    for _ in 0..waves {
        par4.observe_wave(&wave).unwrap();
    }
    let dt4 = t4.elapsed().as_secs_f64() * 1000.0 / waves as f64;

    let t8 = Instant::now();
    for _ in 0..waves {
        par8.observe_wave(&wave).unwrap();
    }
    let dt8 = t8.elapsed().as_secs_f64() * 1000.0 / waves as f64;

    eprintln!(
        "K=8 DeltaNet H=128 L=2 B=16 observe_wave: threads=1 {dt1:.2}ms/wave, threads=4 {dt4:.2}ms/wave ({:.2}x), threads=8 {dt8:.2}ms/wave ({:.2}x)",
        dt1 / dt4,
        dt1 / dt8,
    );
}

#[test]
fn heterogeneous_k7_deltanet_moe_work_stealing_bit_exact_and_speedup() {
    use std::time::Instant;
    let spec = make_spec(&["market"]);
    let light_cfg = |seed_off| DnCfg {
        hidden: 128,
        layers: 2,
        n_heads: 4,
        attn_every: 0,
        attn_window: 0,
        moe_experts: 4,
        moe_top_k: 2,
        moe_ff: 128,
        seed_off,
    };
    let heavy_cfg = DnCfg {
        hidden: 256,
        layers: 4,
        n_heads: 8,
        attn_every: 0,
        attn_window: 0,
        moe_experts: 8,
        moe_top_k: 2,
        moe_ff: 256,
        seed_off: 99,
    };
    let heavy = build_deltanet_champion(&spec, heavy_cfg);
    let lights: Vec<Vec<u8>> = (0..6usize)
        .map(|i| build_deltanet_champion(&spec, light_cfg((i + 1) * 11)))
        .collect();

    // Test BOTH heavy-at-member-0 (root) AND heavy-at-member-6 (peer) placements!
    for heavy_at_root in [true, false] {
        let mut members: Vec<&[u8]> = Vec::with_capacity(7);
        if heavy_at_root {
            members.push(&heavy);
            members.extend(lights.iter().map(Vec::as_slice));
        } else {
            members.extend(lights.iter().map(Vec::as_slice));
            members.push(&heavy);
        }
        let bundle = watt_rl_sdk::mind::pack_ensemble(&members).unwrap();

        let seq = Mind::new(&spec, &bundle, 256).unwrap();
        let par8 = Mind::new(&spec, &bundle, 256)
            .unwrap()
            .with_member_threads(8);
        let par12 = Mind::new(&spec, &bundle, 256)
            .unwrap()
            .with_member_threads(12);
        assert_eq!(par12.member_threads(), 12);

        // Mixed sequence with GLOBAL tick, 16-entity conflict-free wave, mid-batch WAR/RAW
        // GLOBAL tick, and another 16-entity wave (tests both RAW and WAR boundaries!).
        let mut mixed = Vec::new();
        mixed.push(make_row(0, 1_000, 1, true, &[]));
        for i in 0..16u64 {
            mixed.push(make_row(100 + i, 2_000, i as usize, false, &[Some(0)]));
        }
        mixed.push(make_row(0, 3_000, 2, true, &[]));
        for i in 0..16u64 {
            mixed.push(make_row(
                100 + i,
                4_000,
                (i + 3) as usize,
                false,
                &[Some(0)],
            ));
        }

        seq.observe_wave(&mixed).unwrap();
        par8.observe_wave(&mixed).unwrap();
        par12.observe_wave(&mixed).unwrap();

        let (hs, h8, h12) = (
            seq.head("win").unwrap(),
            par8.head("win").unwrap(),
            par12.head("win").unwrap(),
        );
        for i in 0..16u64 {
            let ent = 100 + i;
            assert_eq!(
                par8.p(h8, ent).map(f32::to_bits),
                seq.p(hs, ent).map(f32::to_bits),
                "heavy_at_root={heavy_at_root} threads=8 ent={ent} mismatch"
            );
            assert_eq!(
                par12.p(h12, ent).map(f32::to_bits),
                seq.p(hs, ent).map(f32::to_bits),
                "heavy_at_root={heavy_at_root} threads=12 ent={ent} mismatch"
            );
        }

        if heavy_at_root {
            let wave: Vec<_> = (0..16u64)
                .map(|i| make_row(100 + i, 10_000, i as usize, false, &[Some(0)]))
                .collect();
            let waves = 10usize;
            let t1 = Instant::now();
            for _ in 0..waves {
                seq.observe_wave(&wave).unwrap();
            }
            let dt1 = t1.elapsed().as_secs_f64() * 1000.0 / waves as f64;

            let t8 = Instant::now();
            for _ in 0..waves {
                par8.observe_wave(&wave).unwrap();
            }
            let dt8 = t8.elapsed().as_secs_f64() * 1000.0 / waves as f64;

            let t12 = Instant::now();
            for _ in 0..waves {
                par12.observe_wave(&wave).unwrap();
            }
            let dt12 = t12.elapsed().as_secs_f64() * 1000.0 / waves as f64;

            // Also verify K=1 single heavy model speedup + 0-ULP bit-exactness!
            let k1_seq = Mind::new(&spec, &heavy, 256).unwrap();
            let k1_par4 = Mind::new(&spec, &heavy, 256)
                .unwrap()
                .with_member_threads(4);
            k1_seq.observe_wave(&mixed).unwrap();
            k1_par4.observe_wave(&mixed).unwrap();
            let (hk1s, hk1p) = (k1_seq.head("win").unwrap(), k1_par4.head("win").unwrap());
            for i in 0..16u64 {
                assert_eq!(
                    k1_par4.p(hk1p, 100 + i).map(f32::to_bits),
                    k1_seq.p(hk1s, 100 + i).map(f32::to_bits),
                    "K=1 threads=4 ent={} mismatch",
                    100 + i
                );
            }
            let tk1_1 = Instant::now();
            for _ in 0..waves {
                k1_seq.observe_wave(&wave).unwrap();
            }
            let dk1_1 = tk1_1.elapsed().as_secs_f64() * 1000.0 / waves as f64;
            let tk1_4 = Instant::now();
            for _ in 0..waves {
                k1_par4.observe_wave(&wave).unwrap();
            }
            let dk1_4 = tk1_4.elapsed().as_secs_f64() * 1000.0 / waves as f64;

            eprintln!(
                "Hetero K=7 (6x H128L2MoE4 + 1x H256L4MoE8) B=16: t1={dt1:.2}ms, t8={dt8:.2}ms ({:.2}x), t12={dt12:.2}ms ({:.2}x) | K=1 heavy: t1={dk1_1:.2}ms, t4={dk1_4:.2}ms ({:.2}x)",
                dt1 / dt8,
                dt1 / dt12,
                dk1_1 / dk1_4,
            );

            // Also measure B=64 conflict-free burst wave (where each heavy sub-chunk keeps N=8/16!).
            let wave64: Vec<_> = (0..64u64)
                .map(|i| make_row(200 + i, 20_000, i as usize, false, &[Some(0)]))
                .collect();
            seq.observe_wave(&wave64).unwrap();
            par8.observe_wave(&wave64).unwrap();
            par12.observe_wave(&wave64).unwrap();
            for i in 0..64u64 {
                assert_eq!(
                    par12.p(h12, 200 + i).map(f32::to_bits),
                    seq.p(hs, 200 + i).map(f32::to_bits),
                    "B=64 t=12 ent={} mismatch",
                    200 + i
                );
            }
            let b64_reps = 5usize;
            let t64_1 = Instant::now();
            for _ in 0..b64_reps {
                seq.observe_wave(&wave64).unwrap();
            }
            let d64_1 = t64_1.elapsed().as_secs_f64() * 1000.0 / b64_reps as f64;
            let t64_8 = Instant::now();
            for _ in 0..b64_reps {
                par8.observe_wave(&wave64).unwrap();
            }
            let d64_8 = t64_8.elapsed().as_secs_f64() * 1000.0 / b64_reps as f64;
            let t64_12 = Instant::now();
            for _ in 0..b64_reps {
                par12.observe_wave(&wave64).unwrap();
            }
            let d64_12 = t64_12.elapsed().as_secs_f64() * 1000.0 / b64_reps as f64;
            eprintln!(
                "Hetero K=7 (6x H128L2MoE4 + 1x H256L4MoE8) B=64: t1={d64_1:.2}ms, t8={d64_8:.2}ms ({:.2}x), t12={d64_12:.2}ms ({:.2}x)",
                d64_1 / d64_8,
                d64_1 / d64_12,
            );

            // Verify 0-ULP parity and measure speedup on Quant's burst wave sizes B=1 (RowAssist),
            // B=2, and B=3 (min_chunk=1 heavy sub-wave splitting)!
            for b_len in [1usize, 2, 3] {
                let b_wave: Vec<_> = (0..b_len as u64)
                    .map(|i| make_row(300 + i, 30_000, i as usize, false, &[Some(0)]))
                    .collect();
                seq.observe_wave(&b_wave).unwrap();
                par8.observe_wave(&b_wave).unwrap();
                par12.observe_wave(&b_wave).unwrap();
                for i in 0..b_len as u64 {
                    let ent = 300 + i;
                    assert_eq!(
                        par8.p(h8, ent).map(f32::to_bits),
                        seq.p(hs, ent).map(f32::to_bits),
                        "B={b_len} t=8 ent={ent} 0-ULP mismatch"
                    );
                    assert_eq!(
                        par12.p(h12, ent).map(f32::to_bits),
                        seq.p(hs, ent).map(f32::to_bits),
                        "B={b_len} t=12 ent={ent} 0-ULP mismatch"
                    );
                }
                let reps = 20usize;
                let tb1 = Instant::now();
                for _ in 0..reps {
                    seq.observe_wave(&b_wave).unwrap();
                }
                let db1 = tb1.elapsed().as_secs_f64() * 1000.0 / reps as f64;
                let tb8 = Instant::now();
                for _ in 0..reps {
                    par8.observe_wave(&b_wave).unwrap();
                }
                let db8 = tb8.elapsed().as_secs_f64() * 1000.0 / reps as f64;
                let tb12 = Instant::now();
                for _ in 0..reps {
                    par12.observe_wave(&b_wave).unwrap();
                }
                let db12 = tb12.elapsed().as_secs_f64() * 1000.0 / reps as f64;
                eprintln!(
                    "Hetero K=7 B={b_len}: t1={db1:.2}ms, t8={db8:.2}ms ({:.2}x), t12={db12:.2}ms ({:.2}x)",
                    db1 / db8,
                    db1 / db12,
                );
            }
            // Also verify K=1 heavy B=1 RowAssist 0-ULP parity & speedup!
            let single_ev = make_row(400, 40_000, 1, false, &[Some(0)]);
            k1_seq.observe(&single_ev).unwrap();
            k1_par4.observe(&single_ev).unwrap();
            assert_eq!(
                k1_par4.p(hk1p, 400).map(f32::to_bits),
                k1_seq.p(hk1s, 400).map(f32::to_bits),
                "K=1 B=1 RowAssist 0-ULP mismatch"
            );
            let reps = 20usize;
            let tk1s = Instant::now();
            for _ in 0..reps {
                k1_seq.observe(&single_ev).unwrap();
            }
            let dk1s = tk1s.elapsed().as_secs_f64() * 1000.0 / reps as f64;
            let tk1p = Instant::now();
            for _ in 0..reps {
                k1_par4.observe(&single_ev).unwrap();
            }
            let dk1p = tk1p.elapsed().as_secs_f64() * 1000.0 / reps as f64;
            eprintln!(
                "K=1 heavy (H256L4MoE8) B=1 RowAssist: t1={dk1s:.2}ms, t4={dk1p:.2}ms ({:.2}x)",
                dk1s / dk1p
            );
        }
    }
}

#[test]
fn bf16_hetero_k7_deltanet_swa_moe_parity_and_speedup() {
    use std::time::Instant;
    let spec = make_spec(&["market"]);
    let light_cfg = |seed_off| DnCfg {
        hidden: 128,
        layers: 2,
        n_heads: 4,
        attn_every: 2,
        attn_window: 8,
        moe_experts: 4,
        moe_top_k: 2,
        moe_ff: 128,
        seed_off,
    };
    let heavy_cfg = DnCfg {
        hidden: 256,
        layers: 4,
        n_heads: 8,
        attn_every: 2,
        attn_window: 8,
        moe_experts: 8,
        moe_top_k: 2,
        moe_ff: 256,
        seed_off: 99,
    };
    let heavy = build_deltanet_champion(&spec, heavy_cfg);
    let lights: Vec<Vec<u8>> = (0..6usize)
        .map(|i| build_deltanet_champion(&spec, light_cfg((i + 1) * 11)))
        .collect();
    let mut members: Vec<&[u8]> = Vec::with_capacity(7);
    members.push(&heavy);
    members.extend(lights.iter().map(Vec::as_slice));
    let bundle = watt_rl_sdk::mind::pack_ensemble(&members).unwrap();

    let f32_t12 = Mind::new(&spec, &bundle, 256)
        .unwrap()
        .with_member_threads(12);
    let bf16_t1 = Mind::new(&spec, &bundle, 256)
        .unwrap()
        .with_bf16_weights(true);
    let bf16_t8 = Mind::new(&spec, &bundle, 256)
        .unwrap()
        .with_bf16_weights(true)
        .with_member_threads(8);
    let bf16_t12 = Mind::new(&spec, &bundle, 256)
        .unwrap()
        .with_bf16_weights(true)
        .with_member_threads(12);

    let mut mixed = Vec::new();
    mixed.push(make_row(0, 1_000, 1, true, &[]));
    for i in 0..16u64 {
        mixed.push(make_row(100 + i, 2_000, i as usize, false, &[Some(0)]));
    }
    mixed.push(make_row(0, 3_000, 2, true, &[]));
    for i in 0..16u64 {
        mixed.push(make_row(
            100 + i,
            4_000,
            (i + 3) as usize,
            false,
            &[Some(0)],
        ));
    }
    f32_t12.observe_wave(&mixed).unwrap();
    bf16_t1.observe_wave(&mixed).unwrap();
    bf16_t8.observe_wave(&mixed).unwrap();
    bf16_t12.observe_wave(&mixed).unwrap();

    let (hf, h1, h8, h12) = (
        f32_t12.head("win").unwrap(),
        bf16_t1.head("win").unwrap(),
        bf16_t8.head("win").unwrap(),
        bf16_t12.head("win").unwrap(),
    );
    let mut max_diff = 0.0f32;
    for i in 0..16u64 {
        let ent = 100 + i;
        let pf = f32_t12.p(hf, ent).unwrap();
        let p1 = bf16_t1.p(h1, ent).unwrap();
        let p8 = bf16_t8.p(h8, ent).unwrap();
        let p12 = bf16_t12.p(h12, ent).unwrap();
        assert_eq!(p8.to_bits(), p1.to_bits(), "bf16 t8 vs t1 ent={ent}");
        assert_eq!(p12.to_bits(), p1.to_bits(), "bf16 t12 vs t1 ent={ent}");
        max_diff = max_diff.max((pf - p1).abs());
    }
    assert!(
        max_diff < 2.5e-2,
        "Hetero K=7 SWA+MoE bf16 vs f32 max diff too large: {max_diff}"
    );

    // Verify 0-ULP parity across B = 1, 2, 3, 16, 64 and compare f32 vs bf16 latency at t=12!
    for (idx, (b_len, reps)) in [(1usize, 20usize), (2, 20), (3, 20), (16, 10), (64, 5)]
        .into_iter()
        .enumerate()
    {
        let base_ent = 1_000 + (idx as u64) * 100;
        let wave: Vec<_> = (0..b_len as u64)
            .map(|i| make_row(base_ent + i, 20_000, i as usize, false, &[Some(0)]))
            .collect();
        f32_t12.observe_wave(&wave).unwrap();
        bf16_t1.observe_wave(&wave).unwrap();
        bf16_t8.observe_wave(&wave).unwrap();
        bf16_t12.observe_wave(&wave).unwrap();
        for i in 0..b_len as u64 {
            let ent = base_ent + i;
            assert_eq!(
                bf16_t8.p(h8, ent).map(f32::to_bits),
                bf16_t1.p(h1, ent).map(f32::to_bits),
                "bf16 B={b_len} t=8 ent={ent} 0-ULP mismatch"
            );
            assert_eq!(
                bf16_t12.p(h12, ent).map(f32::to_bits),
                bf16_t1.p(h1, ent).map(f32::to_bits),
                "bf16 B={b_len} t=12 ent={ent} 0-ULP mismatch"
            );
        }
        let tf = Instant::now();
        for _ in 0..reps {
            f32_t12.observe_wave(&wave).unwrap();
        }
        let df = tf.elapsed().as_secs_f64() * 1000.0 / reps as f64;
        let tb = Instant::now();
        for _ in 0..reps {
            bf16_t12.observe_wave(&wave).unwrap();
        }
        let db = tb.elapsed().as_secs_f64() * 1000.0 / reps as f64;
        eprintln!(
            "Hetero K=7 SWA+MoE B={b_len:2} (t=12): f32={df:.2}ms, bf16={db:.2}ms ({:.2}x), max_p_diff={max_diff:.5}",
            df / db
        );
    }
}

#[test]
#[ignore]
fn bench_bf16_quant_k8_dram_scale() {
    use std::time::Instant;
    let spec = make_spec(&["market"]);
    // Quant's exact hel009 K=8 production ensemble shape:
    // 7x H=416 L=5 MoE4 (ff=416) + 1x H=512 L=8 MoE8 (ff=512).
    let light_cfg = |seed_off| DnCfg {
        hidden: 416,
        layers: 5,
        n_heads: 8,
        attn_every: 0,
        attn_window: 0,
        moe_experts: 4,
        moe_top_k: 2,
        moe_ff: 416,
        seed_off,
    };
    let heavy_cfg = DnCfg {
        hidden: 512,
        layers: 8,
        n_heads: 8,
        attn_every: 0,
        attn_window: 0,
        moe_experts: 8,
        moe_top_k: 2,
        moe_ff: 512,
        seed_off: 99,
    };
    let heavy = build_deltanet_champion(&spec, heavy_cfg);
    let lights: Vec<Vec<u8>> = (0..7usize)
        .map(|i| build_deltanet_champion(&spec, light_cfg((i + 1) * 11)))
        .collect();
    let total_mb = (heavy.len() + lights.iter().map(Vec::len).sum::<usize>()) as f64 / 1_048_576.0;
    let mut members: Vec<&[u8]> = Vec::with_capacity(8);
    members.push(&heavy);
    members.extend(lights.iter().map(Vec::as_slice));
    let bundle = watt_rl_sdk::mind::pack_ensemble(&members).unwrap();
    drop(heavy);
    drop(lights);

    let f32_m = Mind::new(&spec, &bundle, 256)
        .unwrap()
        .with_member_threads(12);
    let bf16_m = Mind::from_spec(&spec, 256)
        .with_bf16_weights(true)
        .with_member_threads(12);
    bf16_m.install(&bundle).unwrap();
    drop(bundle);

    let g_ev = make_row(0, 1_000, 1, true, &[]);
    f32_m.observe(&g_ev).unwrap();
    bf16_m.observe(&g_ev).unwrap();
    eprintln!("Quant-scale Hetero K=8 (bundle={total_mb:.1} MB f32, t=12):");
    for (b_len, reps) in [(1usize, 15usize), (2, 15), (4, 15), (16, 10), (32, 8)] {
        let wave: Vec<_> = (0..b_len as u64)
            .map(|i| make_row(200 + i, 20_000, i as usize, false, &[Some(0)]))
            .collect();
        f32_m.observe_wave(&wave).unwrap();
        bf16_m.observe_wave(&wave).unwrap();
        let tf = Instant::now();
        for _ in 0..reps {
            f32_m.observe_wave(&wave).unwrap();
        }
        let df = tf.elapsed().as_secs_f64() * 1000.0 / reps as f64;
        let tb = Instant::now();
        for _ in 0..reps {
            bf16_m.observe_wave(&wave).unwrap();
        }
        let db = tb.elapsed().as_secs_f64() * 1000.0 / reps as f64;
        // Also measure 7/8 masked wave (simulating skipping 1 `--no-ref-slots` member on ref waves).
        let tm = Instant::now();
        for _ in 0..reps {
            bf16_m.observe_wave_masked(&wave, 0b0111_1111).unwrap();
        }
        let dm = tm.elapsed().as_secs_f64() * 1000.0 / reps as f64;
        eprintln!(
            "  B={b_len:2}: f32={df:6.2}ms ({:5.0} ev/s), bf16={db:6.2}ms ({:5.0} ev/s, {:.2}x vs f32), bf16_7of8={dm:6.2}ms ({:5.0} ev/s, {:.2}x vs 8/8)",
            b_len as f64 * 1000.0 / df,
            b_len as f64 * 1000.0 / db,
            df / db,
            b_len as f64 * 1000.0 / dm,
            db / dm,
        );
    }
}

#[test]
fn wave_batch_mhc_matches_single_tick_and_is_zero_alloc_for_mingru_and_deltanet() {
    use watt_rl_sdk::deltanet::{DeltaNetLayer, DeltaNetPolicy};
    use watt_rl_sdk::{DecisionHead, HeadKind, MultiHeadPolicy};

    assert_installed();
    let spec = make_spec(&[]);
    let input = spec.input_schema();
    let h = 16usize;
    let layers = 2usize;
    // Non-symmetric mHC parameters so any silent drop of mHC diverges immediately.
    let mhc_params: Vec<[f32; 24]> = (0..layers)
        .map(|l| {
            let mut p = [0.0f32; 24];
            for r in 0..4 {
                for c in 0..4 {
                    p[r * 4 + c] = if r == c {
                        3.0
                    } else {
                        ((r * 7 + c * 3 + l * 5) as f32 * 0.17).sin() * 0.6
                    };
                }
            }
            for s in 0..4 {
                p[16 + s] = ((s + l) as f32 - 1.5) * 0.4;
                p[20 + s] = ((s * 3 + l) as f32 * 0.25).cos() * 0.5;
            }
            p
        })
        .collect();

    // 1. MinGRU + mHC (S=4) + loops=2
    let mut mg = MultiHeadPolicy::new(
        OBS,
        h,
        layers,
        (0..h * OBS)
            .map(|i| ((i as f32) * 0.13).sin() * 0.25)
            .collect(),
        vec![0.05; h],
        (0..layers)
            .map(|l| {
                (0..3 * h * h)
                    .map(|i| (((i + l * 17) as f32) * 0.19).cos() * 0.2)
                    .collect()
            })
            .collect(),
        vec![vec![0.02; 3 * h]; layers],
        vec![
            DecisionHead::with_kind(
                "win",
                HeadKind::BinarySigmoid,
                2,
                h,
                (0..2 * h)
                    .map(|i| ((i as f32) * 0.31).sin() * 0.3)
                    .collect(),
                vec![0.0; 2],
            )
            .unwrap(),
            DecisionHead::with_kind(
                "act",
                HeadKind::Discrete,
                3,
                h,
                (0..3 * h)
                    .map(|i| ((i as f32) * 0.23).cos() * 0.3)
                    .collect(),
                vec![0.0; 3],
            )
            .unwrap(),
        ],
        vec![0.01; h],
        0.0,
    )
    .unwrap();
    mg.loops = 2;
    mg.mhc_params = mhc_params.clone();
    let mg_bytes = mg.to_safetensors_bytes(&input);

    // 2. DeltaNet + mHC (S=4) + loops=2
    let nh = 2usize;
    let pd = 3 * h + 2 * nh;
    let dn = DeltaNetPolicy {
        obs_dim: OBS,
        hidden: h,
        n_heads: nh,
        num_layers: layers,
        loops: 2,
        enc_w: (0..h * OBS)
            .map(|i| ((i as f32) * 0.11).sin() * 0.25)
            .collect(),
        enc_b: vec![0.03; h],
        layers: (0..layers)
            .map(|l| DeltaNetLayer {
                w_in: (0..pd * h)
                    .map(|i| (((i + l * 13) as f32) * 0.17).cos() * 0.2)
                    .collect(),
                b_in: vec![0.01; pd],
                w_out: (0..h * h)
                    .map(|i| (((i + l * 29) as f32) * 0.21).sin() * 0.2)
                    .collect(),
                b_out: vec![0.0; h],
            })
            .collect(),
        swa_layers: vec![None; layers],
        moe_layers: vec![None; layers],
        attn_every: 0,
        attn_window: 0,
        moe_experts: 0,
        moe_top_k: 0,
        moe_ff: 0,
        moe_pre_norm: false,
        final_norm: true,
        g_logit_cap: None,
        qk_norm: false,
        mhc_params,
        heads: mg.heads.clone(),
        critic_w: vec![0.01; h],
        critic_b: vec![0.0],
        event: None,
    };
    let dn_bytes = dn.to_safetensors_bytes(&input);

    let entities: Vec<u64> = (10..18).collect();
    for (tag, bytes) in [("mingru_mhc", &mg_bytes), ("deltanet_mhc", &dn_bytes)] {
        let seq = Mind::new(&spec, bytes, 64).unwrap();
        let wave = Mind::new(&spec, bytes, 64).unwrap();
        for step in 0..4usize {
            let batch: Vec<_> = entities
                .iter()
                .map(|&e| make_row(e, 1_000 + step as i64 * 100, step, false, &[]))
                .collect();
            let ((), seq_allocs) = count_allocs(|| {
                for ev in &batch {
                    seq.observe(ev).unwrap();
                }
            });
            if step >= 1 {
                assert_eq!(seq_allocs, 0, "{tag} single observe allocated {seq_allocs}");
            }
            let ((), wave_allocs) = count_allocs(|| {
                wave.observe_wave(&batch).unwrap();
            });
            if step >= 1 {
                assert_eq!(wave_allocs, 0, "{tag} observe_wave allocated {wave_allocs}");
            }
        }
        assert_minds_match(&seq, &wave, &entities, 1e-5);
    }
}
