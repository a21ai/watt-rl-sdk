# Watt self-hosting: Volta, Ampere and Meta on the standard interface (design sketch)

Status: design sketch, docs only (2026-12-04). Goal (Harrison): "Watt self-hosts before ASG".
Three models, each with its own spec, grouped under project `watt` (as Clip groups Hookshot
and Prism): `Project::new("watt", "Volta" | "Ampere" | "Meta")`. Plan and invariants:
`~/.area21/docs/watt_minimal_interface.md`.

Paths: `fleet/` = `~/proj/a21/watt/repo/product/fleet/crates/` (read-only audit); everything
else is this repo. "Guess" marks anything not verified in code.

## 0. Findings that change the brief

1. **Names.** "Volta" and "Ampere" are not code names. In code they only mean NVIDIA GPU
   generations (`fleet/watt-agent/src/hw.rs:404-407`). The mapping below follows the plan doc:
   Volta = Outer Loop (Mission Control, MC), Ampere = Inner Loop (watt-agent).
2. **The Outer Loop does not place jobs today.** `rl_placer.rs` gives each node one of 5
   roles every 15 s. Job placement is a separate hand rule with no model:
   `Jobs::want_with_gpu` (`fleet/mission-control/src/sandbox_jobs.rs:1389-1475`). So
   `place_job` is new learning territory. Volta gets two heads: `place_job` (Harrison's act)
   and `node_role` (the existing Outer Loop decision).
3. **The live paths are already models, not hand rules.** `WATT_RL_PLACER` and
   `WATT_RL_AGENT` both default to `live` (`rl_placer.rs:641`, `rl_control.rs:411`). They run
   MinGRU champions on SDK v0.9.3 (`fleet/../Cargo.toml:38-41`) behind shields. Only
   `want_with_gpu` and `place_fleet` (`fleet/mission-control/src/workloads.rs:765-925`) are
   pure hand rules.
4. **No propensities anywhere.** Every decision is a greedy `argmax`
   (`rl_control.rs:585-586`; `ManagedEngine::step_keyed` → `decode_greedy_actions`) or a
   softmax expected value (alloc). Off-policy act values (`score::act_value`, IPS) are
   therefore undefined on all existing fleet history.
5. **The placer logs the model's pick, not the applied action.** Its shields run after the
   decision record (`rl_placer.rs:1328-1387`). The agent does log the applied `cmd_*` values
   (`rl_control.rs:685-700`).
6. **Possible bug, unconfirmed:** the placer's retrain loop reads `rl/wt02`
   (`rl_placer.rs:364`), but it writes `rl/wt02_placer` (:711) and `rl/wt02_fleet` (:756).

## 1. Inventory

| Model | Today | Files (LOC) | Decision point | Hand rules | Data sources |
|---|---|---|---|---|---|
| Volta `node_role` | per-node MinGRU 17→5 (`mine/embed/decide/both_ai/sandbox`), live | `fleet/mission-control/src/workloads/rl_placer.rs` 1773 (1492 non-test); wrappers `workloads.rs:937-984` | `tick` :1002, every 15 s, one `step_keyed` per working node (:1150-1259) | cooldown 180 s (:42, :1338); `Wish` pins (:1412); RAM/VRAM/disk/OOM budgets via `place_and_leave` (:1437); `SpreadHold` (:1466); `ensure_floor` (`workloads.rs:1465-1533`, also :922); hand-normalized features, e.g. the `pearl_est` floor of 0.55 and the `/1500` scaling (:1201-1212) | telemetry `node.latest` (`work.*.rate`, `pod.power_w`, `pod.vram_used_pct`, `pod.gpu_util_pct`, `chat_tok_s`); WT02 `rl/wt02_placer` (decisions, reward 0, then `log_correlated_reward`) |
| Volta `place_job` | hand rule only | `fleet/mission-control/src/sandbox_jobs.rs` 5446 (`want_with_gpu` :1389, `give_way` :1571); dispatch logging `node_plane.rs:2065-2133` | node-pull: a node asks (`want`), MC hands it one queued job | feasibility `fits` (memory, disk, GPU match, sealed secrets, refused-recently); preference cascade: non-yielding+warm dataset → non-yielding → yielding+warm → any (FIFO); `give_way` preemption; role-4 gate (`node_plane.rs:1152`) | `Where`/`Outcome` in memory (:142-173); `Done` states `done/no-change/failed/preempted/canceled/refused`; DISPATCH WT02 stream (reward +1/−2; several of its 12 features are placeholder constants, :2112-2125) |
| Ampere `edge_alloc` | agent MinGRU 16→8 profiles, live; alloc MinGRU 16→21 bins ×3, shadow | `fleet/watt-agent/src/rl_control.rs` 1238 (803 non-test); `fleet/wire/src/rl_policy.rs` 894 (459 non-test) | thread loop every 2 s (:27), `agent_engine.argmax()` :586 | shield 1: owner stop / mining hold / local stop (:256, :371); shield 2: ≥90 °C (:30, :264); Pearl hysteresis 0.25/0.40 (:237); sandbox gate at <0.35 (:278); RandomX clamps (:281, :395); owner-load floor (:316); earnings floor (:333) | `LocalSample` (:155) from `sample_local` (:289); `earnings::live_usd_hr`; WT02 `~/.watt/rl_agent/wt02`, uplinked (`Up::Tape`) into MC `rl/wt02_fleet/fleet_*.wt02` |
| Meta `next_config` | `watt-meta` project on the facade (shadow); heuristic `rank_candidates` is live | `crates/watt-meta/src/lib.rs` 53 + `main.rs` 4; `crates/watt/src/ledger.rs` 240; `crates/watt-rl-sdk/src/meta_rank.rs` 581; planner `crates/watt-train-schema/src/meta.rs` 1493 | one `RunStarted` per run (`meta_rank::records`) | the heuristic planner (Beta(1,3), similarity-weighted), already declared as `.live(..)` | Watt ledger rows (`GET /v1/projects`, ledgers) |

Shared ML plumbing that goes away: `fleet/fleet-sim/src/codecs.rs` 324 (hand-feature codecs);
the placer's autoloop, `ARCH_SWEEP` and fingerprint code (`rl_placer.rs:38-600`, about 560
lines that break invariant 2); `ChampionStore` and pollers (`rl_placer.rs:500-570`,
`rl_control.rs:36-151`). Simulator: `fleet/fleet-sim` 3405 (`FleetEnv`, `AgentEnv`,
`NodePlaceEnv`, `AllocEnv`; hand C-ABI exports; baselines in `policy.rs:62+`).

## 2. Shared tape vs per-model events

**One tape for Volta and Ampere:** a single `#[derive(watt::Event)] FleetEvent`. The entity
field holds a namespaced id (`fnv("node:<id>")`, `fnv("job:<id>")`, `fnv("pair:<job>@<node>")`),
so node, job and pair events coexist in one struct. Both specs read the whole tape, so each
model learns from everything (fleet state helps Ampere, edge state helps Volta). They differ in
heads, latency budget and deploy site: Ampere runs on edge nodes at about 1 ms; Volta runs in
MC at about 20 ms (guess). **Meta keeps `watt::ledger::Run`** with entity = model; it shares
the ledger rather than the fleet tape (one `Project` takes one event type; see §5).

`.global(fleet_ticks)` carries MC's fleet-wide state once per tick (raw counters, not ratios).
Volta's `node_role` reward reads it with `.scope(Scope::Global)`, matching today's
fleet-wide `reward_proxy` joined to every node (`rl_placer.rs:1280-1290`). `#[watt(group)]` =
the `want` id (node, req), the candidate set of one `place_job` decision.

| Kind | Entity | Used by | Source service | Logged today? |
|---|---|---|---|---|
| `NodeSample` (raw `pod.*`, `work.*.rate`, `usd_hr`, hid, jitter, on_ac) | node | Volta, Ampere | watt-agent `Up::Telemetry` → MC `node.latest` | yes, as metrics; re-emit as events (add) |
| `NodeOnline` / `NodeOffline` | node | both | MC session hello/timeout (`node_plane.rs:691`) | partly (`EVENT_NODE_LIFECYCLE` at agent boot); add MC-side |
| `ThermalTrip`, `OwnerStop`, `ShieldFired{which}` | node | Ampere (outcomes), Volta | watt-agent `rl_control.rs:256-272, 718-734` | thermal yes; owner stop and shield no (add) |
| `AgentStep{profile, applied, propensity, net_usd}` | node | Ampere act | watt-agent loop | yes minus propensity (`act_i32`, reward) |
| `RoleStep{role, applied, propensity}` | node | Volta act | MC `rl_placer::tick` | model pick only; add applied role and propensity |
| `JobQueued{ask_memory_mib, ask_disk_gib, gpu_want, yields, kind}` | job | Volta | MC `Jobs::submit_with` (:1237) | stderr only (:2247); add |
| `JobWanted` (decision; group = want) | node | Volta rank | MC `want_with_gpu` | no; add |
| `JobOffer` (candidate; group = want; `dataset_warm`, `chosen`, `propensity`) | pair | Volta rank | MC `want_with_gpu` (`fits` set) | no; add |
| `JobHanded`, `JobRefused` | job and pair | Volta | MC `want_with_gpu`, `done` (:1529) | in memory only; add |
| `JobEnded{end, run_ms, wait_ms, job_usd}` | job and pair | Volta | MC `Jobs::done` from sandboxd `Done` | DISPATCH ±reward only; add |
| `FleetTick{embed/decide demand+wait, online, sandbox_gpu_q, pearl/rx rate, power_w, net_usd}` | global | Volta (Ampere reads it as context) | MC `tick` aggregates (`rl_placer.rs:1044-1083`, :1270-1284) | in `RlStep` ring only (:1297); add |
| `Run` kinds (`RunStarted`… `Beat`) | model | Meta | Watt ledger (`watt::ledger::runs`) | yes |

Today's WT02 streams (AGENT/ALLOC/PLACER/EVENT/DISPATCH, `codecs.rs:13-20`) carry hand-normalized
float vectors under schema hashes. They are replaced by `FleetEvent` rows written to the same
MC daily sink. One emitter replaces `encode_wt02_event`, `encode_wt02_dispatch` and
`encode_last_step_wt02`. Rewards stay in one place per model as event fields (`net_usd`,
`job_usd`). Hand-written rewards are allowed; they are the researcher's lever.

## 3. Per model

```rust
// fleet/watt-models/src/events.rs (new crate; ~70 lines incl. enums). Raw fields only.
#[derive(Clone, Copy, Category)] enum Kind { NodeSample, NodeOnline, NodeOffline, ThermalTrip,
    OwnerStop, ShieldFired, AgentStep, RoleStep, JobQueued, JobWanted, JobOffer, JobHanded,
    JobRefused, JobEnded, FleetTick }
#[derive(Clone, Copy, Category)] enum Gpu { None, Cuda, Vulkan, Metal }
#[derive(Clone, Copy, Category)] enum Role { Mine, Embed, Decide, BothAi, Sandbox }
#[derive(Clone, Copy, Category)] enum Profile { FullMine, Balanced, ServeFirst, Efficiency70,
    Stealth35, BatteryEco, AutonomousDisconnect, EmergencyShed }
#[derive(Clone, Copy, Category)] enum End { Done, NoChange, Failed, Preempted, Canceled }
#[derive(Event)] struct FleetEvent {
    #[watt(entity)] id: u64, #[watt(ts)] ts_ms: i64, #[watt(kind)] kind: Kind,
    #[watt(group)] want: Option<u64>,
    gpu_temp_c: Option<f32>, gpu_util_pct: Option<f32>, vram_used_pct: Option<f32>,
    vram_mb: Option<f32>, power_w: Option<f32>, owner_load: Option<f32>, hid: Option<f32>,
    jitter_ms: Option<f32>, on_ac: Option<bool>, usd_hr: Option<f32>, /* + work.*.rate */
    ask_memory_mib: Option<f32>, gpu_want: Option<Gpu>, yields: Option<bool>,
    dataset_warm: Option<bool>, wait_ms: Option<f32>, run_ms: Option<f32>, end: Option<End>,
    role: Option<Role>, profile: Option<Profile>, applied: Option<bool>,
    propensity: Option<f32>, net_usd: Option<f32>, job_usd: Option<f32>,
}
```

### Volta (MC, Outer Loop)

```rust
Project::new("watt", "Volta").events(&fleet).global(&ticks)
    .outcome("job_ok", occurs(Kind::JobEnded).where_("end", End::Done).within(hours(12))
        .at(Kind::JobHanded))
    .outcome("queue_wait", value("wait_ms").on(Kind::JobHanded).sum().within(hours(12))
        .at(Kind::JobQueued).quantiles(&[0.1, 0.5, 0.9]))
    .outcome("node_drop", occurs(Kind::NodeOffline).within(minutes(15)).at(Kind::RoleStep))
    .rank("place_job", Kind::JobWanted, Kind::JobOffer,
        value("job_usd").on(Kind::JobEnded).sum().within(hours(12)))
    .act("node_role", Kind::RoleStep, "role",
        &[Role::Mine, Role::Embed, Role::Decide, Role::BothAi, Role::Sandbox],
        value("net_usd").sum().over(minutes(15)))
    .scope(Scope::Global).propensity("propensity")
    .latency(ms(20))
```

- **`place_job` (rank).** At a node's `want`, MC emits `JobWanted` and then one `JobOffer`
  per job in the `fits` set (feasibility is the candidate set, not a heuristic). `fits` lives
  at `sandbox_jobs.rs:1411-1424`. A `JobOffer`'s entity is the (job, node) pair, and
  `JobHanded`/`JobEnded` are mirrored onto the chosen pair, so relevance (the job's realized
  `job_usd`: pay minus a wait and fault price) only reaches the chosen candidate. Unchosen
  pairs get 0, so v0 partly imitates the live rule (§5 gap 1). Choice: `mind.choose` over the
  offers' tokens; the hand cascade (non-yielding, warm, FIFO) is the live baseline.
  Propensity: v0 explores ε within the feasible set (§4) and logs it on `JobOffer`.
- **`node_role` (act).** Decision `RoleStep` per working node every 15 s; choice field
  `role`. Reward: the global `net_usd` over 15 min, which is today's `reward_proxy` terms
  (Pearl + RandomX revenue − power − SLA wait price) as one hand-written field on `FleetTick`.
  The live baseline is `place_fleet` without RL (`workloads.rs:765-925`): `Wish`,
  `SpreadHold`, cooldown and `ensure_floor`. Log the **applied** role (`applied=false` when a
  shield vetoed it).
- **Rank vs fixed-choice act for dynamic node sets.** A fixed act over node ids breaks as
  nodes come and go, and bucketing nodes into classes is a hand feature. Rank fits: candidates
  are events, so the set is whatever is feasible now. Node pull also makes the set small: one
  node, K queued jobs. Keep `node_role` as an act: the choice set (5 roles) is fixed and the
  node is the entity.
- **Safety gates that stay in live** (invariant 10 allows gates): feasibility (budgets, GPU
  match, secrets, `Wish::Off` pins). Proposed, needs Harrison's call: `ensure_floor`
  (embed ≥ 1, decide ≥ 1) stays a fail-closed gate, counted in "share decided by model",
  until Volta's `node_drop` and serving-wait outcomes beat it. The cooldown, `SpreadHold`,
  warm/FIFO ordering and the `pearl_est` floors become baselines only.
- **Simulator (optional, later):** `fleet-sim` `NodePlaceEnv` behind `.simulator("watt-fleet")`
  once (a) it emits `FleetEvent`s instead of 17-float codecs and (b) its reward drops the
  encoded placement rules ("keep 4090s on Mine, route Embed onto Macs", `fleet-sim/src/lib.rs:1590-1610`).
  As written, that reward would teach the hand rule. `place_job` has no simulator: the job
  queue is not modelled in fleet-sim (guess, from the env list).
- **Expected project LOC:** spec ~30, MC runtime ~25 (one `observe` per emitted event,
  `choose` in `want_with_gpu` and `tick`), shared emitter ~40 (counted once, below).

### Ampere (watt-agent, Inner Loop)

```rust
Project::new("watt", "Ampere").events(&fleet).global(&ticks)
    .outcome("thermal_trip", occurs(Kind::ThermalTrip).within(minutes(10)).at(Kind::AgentStep))
    .outcome("owner_stop", occurs(Kind::OwnerStop).within(minutes(30)).at(Kind::AgentStep))
    .outcome("earn", value("usd_hr").on(Kind::NodeSample).mean().over(minutes(5))
        .at(Kind::AgentStep).quantiles(&[0.1, 0.5, 0.9]))
    .act("edge_alloc", Kind::AgentStep, "profile", &[Profile::FullMine, Profile::Balanced, /* ... all 8 */],
        value("net_usd").sum().over(minutes(5)))
    .propensity("propensity")
    .latency(ms(1))
```

- **Act:** decision `AgentStep` every 2 s per node (entity = node); choice field `profile`,
  the 8 existing profiles. Their history is already in the tape (`act_i32[0]`), but without
  propensities. Reward: `net_usd` = `earnings::live_usd_hr` share for the step − thermal −
  UX penalties, the same hand reward as `rl_control.rs:673-684`. Scope: entity.
  `owner_stop` turns the owner's intervention (human feedback) into data.
- **v1:** a `factored_act` over (`pearl`, `rx`, `sandbox_gate`) levels, which subsumes the
  three alloc engines (`rl_control.rs:488-511`, 21 bins each) and deletes the
  `WorkloadDescriptor` hand descriptor. Levels: 5 per factor (guess).
- **Live baseline:** today's live path is the agent MinGRU (a model). Its hand-rule baseline
  is `heuristic_agent_action` (`fleet-sim/src/policy.rs:62+`), with the curtailment default
  (Pearl duty 1.0) when RL is off. The lockbox scores the logged live path either way.
- **Safety gates stay:** shield 1 (owner stop, mining hold, local stop) and shield 2 (≥90 °C).
  Each firing emits `ShieldFired`, the step is logged with `applied=false` and propensity 1,
  and it is excluded from IPS. Pearl hysteresis, the sandbox 0.35 gate and the RandomX clamps
  are actuation detail of a profile, not decisions; they shrink once `edge_alloc` is factored.
- **Simulator (optional):** `AgentEnv`/`AllocEnv` (`fleet-sim/src/lib.rs:584, :1852`); same
  event-emission precondition as Volta.
- **Deploy:** a student `Mind` within 1 ms on Mac/4090 nodes. Champion distribution via MC
  (today `HEAD {mc}/models/rl/watt-agent`, `rl_control.rs:36-151`), so nodes hold no Watt keys.
- **Expected project LOC:** spec ~25, agent runtime ~20.

### Meta (ledger)

watt-meta already is this model (`crates/watt-meta/src/lib.rs`): `beats_incumbent` (bool,
`.live("heuristic_p_beat")`), `elo_gain` (number, `.live("heuristic_elo")`) and the
`next_config` act (5 choices, reward `elo_per_gpu_min`, `.propensity("propensity")`; the
planner's ε-softmax `Explore` logs the propensity). Changes:

1. `Project::new("watt-meta", "Meta")` → `Project::new("watt", "Meta")`. Ledger identity is
   `<project>/<model>`, so this needs MC to alias or chain-link the old key (§5 gap 5);
   until then keep the id and group it under Watt on the dashboard only.
2. Nothing else in the spec. Optional: once Volta places training jobs, `elo_per_gpu_min`
   depends on Volta's hardware choice (`Run.hardware` is already an input). Record it as a
   coupling; do not add a feature for it.
3. The "meta glue" that goes away is MC's `/plan` wiring after the handover rule fires
   (`docs/WATT_INTERFACE_PLAN.md` "Handover rule"). That code is not in either local checkout
   (searched `~/proj/a21/watt/repo` for `rank_candidates|plan_with|meta_scores`: no hits), so
   its LOC is unknown. `meta_rank.rs` and `ledger.rs` are generic SDK and stay.
- **Simulator:** none.
- **Expected project LOC:** 57 today, about 57 after.

## 4. Migration plan (shadow first)

| Step | Change | Live path | Deleted |
|---|---|---|---|
| 0 | Decide (Harrison): legacy placer `WATT_RL_PLACER=off` so hand rules (`place_fleet`) are live as the plan requires (recommended: its tape is pre-shield and its retrain input may be stale). Ampere's legacy MinGRU stays live (recommended; turning it off changes node earnings), as the logged live path. | as decided | none |
| 1 | `watt-models` crate: `FleetEvent` + one emitter. MC and agent emit at every site in §2 (applied actions, shields, job lifecycle, `FleetTick`). Old WT02 writers keep running. | unchanged | none |
| 2 | Exploration with logged propensity, behind flags, human-approved: `place_job` ε=0.05 over `fits` (all feasible, low risk); Ampere ε over profiles minus shielded; `node_role` ε only on cooldown-eligible nodes. | hand rules + ε | none |
| 3 | Specs + `sync --watch` for Volta and Ampere; Meta keeps syncing. Watt plans, trains, evals in-job and writes ledger rows. Capabilities in **shadow**: `Mind` runs in MC and the agent, logs its pick next to the live pick. | unchanged | none |
| 4 | Ampere handover: strict lockbox beat on every outcome over the champion and the live path, plus `edge_alloc` IPS value over the live path on explored rows. Human arms it. | Ampere champion behind shields | `rl_control.rs` engines, alloc ×3, champion poller (~650 of 803 non-test lines); `rl_policy.rs` agent/alloc codecs and embedded `.bin`s |
| 5 | Volta handover: same gate per head (`place_job` NDCG/IPS over the cascade, `node_role` over `place_fleet`). | Volta behind feasibility + `ensure_floor` | `rl_placer.rs` (1773, all); `want_with_gpu` preference cascade (~20 lines; `fits` stays); `codecs.rs` (324); DISPATCH/PLACER streams in `rl_policy.rs` (rest of its 459 non-test) |
| 6 | Meta handover (already specified): MC `/plan` orders by `meta_rank::ranker`. Rename to `watt/Meta` when aliasing exists. | Meta ranker | MC heuristic-ordering call site (size unknown) |
| 7 | Optional simulators: fleet-sim envs emit `FleetEvent`s; rule-shaped reward terms removed. | — | fleet-sim `codecs.rs` users; C-ABI hand exports where `export_cabi_env!` fits |

LOC (project code, excluding tests):

| Model | New project code | Replaces (non-test) | Net |
|---|---|---|---|
| shared events + emitter | ~110 (struct/enums ~70, emitter ~40) | `rl_policy.rs` 459 + `codecs.rs` 324 = 783 | −673 |
| Volta | ~55 (spec 30, runtime 25) + ~40 emit sites | `rl_placer.rs` 1492 + cascade ~20 + `workloads.rs` wrappers ~50 | ~−1467 |
| Ampere | ~45 (spec 25, runtime 20) + ~20 emit sites | `rl_control.rs` ~650 of 803 (shields and sampling stay) | ~−585 |
| Meta | 57 (rename only) | MC `/plan` glue: unknown | ~0 |
| **Total** | **~330** | **~2995** | **~−2665** |

Not counted: tests (rl_placer 281, rl_control 435, rl_policy 435 also go); fleet-sim stays
as domain code (3405), as the plan doc says.

## 5. Gaps and risks

1. **Logged-choice ranks (SDK).** `RankDef` labels every candidate from its own future
   (`watt-train-schema/src/spec.rs:281-291`, `score.rs:238-256`), so unchosen offers count
   as negatives. That is partial imitation of the live rule. Needed: `.rank(..)
   .chosen("chosen").propensity("propensity")`, which labels only the chosen candidate,
   weights it by IPS/SNIPS, and reports the IPS value next to NDCG. Without it, `place_job`
   can at best predict per-pair outcomes (`.at(JobHanded)` on the pair entity) and choose by
   argmax in product code. That works, but it is the "score then choose" path by hand.
2. **No propensities on any fleet history** (finding 4). Every act value starts at zero
   evidence. Step 2 needs human approval because it changes live behavior, and IPS needs
   weeks of explored rows (guess: at 2 s × N nodes Ampere fills fast, `place_job` slowly).
   Until then promotion rests on outcome heads plus lockbox replay of logged actions, and
   world-model rollouts must not promote (invariant: real outcomes only).
3. **Outcome scope (SDK).** Acts take `.scope(Group|Global)`; outcomes label only from the
   entity's own future (`score.rs:265-270`). Fleet-level outcomes (serving wait, embed floor
   breaches) cannot be heads today. Needed: `.scope(..)` on outcomes, or emit per-node copies
   (duplication). Design note: `WATT_INTERFACE_PLAN.md`, "Fleet-wide outcome heads".
4. **Candidate scoring without state mutation (SDK).** `Mind::choose` over K offer tokens
   must not advance the node's state. `meta_rank` works around the missing rewind by
   replaying per candidate (`meta_rank.rs` header). Volta needs that at 20 ms. Done:
   `Mind::score_candidates` (scratch state per candidate, 0 allocations); `meta_rank` uses it.
5. **Project rename / alias (MC).** Moving `watt-meta/Meta` → `watt/Meta` must chain-link
   Elo and the champion, or Meta restarts at Gen 0.
6. **Several specs over one tape.** Volta and Ampere sync the same events. This needs one
   content-addressed tape that both datasets reference, not two uploads (guess: R2 content
   addressing dedupes shards, not verified). Also needed: per-spec `.at(..)` filtering so each
   model's lockbox holds only its own decision rows.
7. **Label delays.** Ampere 5–30 min; `node_role` 15 min; `place_job` up to 12 h (job
   runtimes); Meta days (until the model's next run). The lockbox split must respect the
   window (rows whose window ends after the cut are unlabeled), or Volta's lockbox
   under-counts long jobs.
8. **Credit assignment.** `node_role`'s reward is fleet-global (as today), so per-node credit
   is noisy with N nodes. Accept it (Bitter Lesson, more data) or add a per-node
   `net_usd` once telemetry attributes revenue and power per node (it does: `work.pearl.rate`,
   `pod.power_w`). `.scope(Entity)` with a per-node `net_usd` is likely better (guess).
9. **Simulators speak obs vectors.** The cartridge ABI (`export_cabi_env!`) steps a float obs.
   For the world model to be "scored against the sim", fleet-sim must emit `FleetEvent`s
   (SDK: an event-emitting cartridge). fleet-sim rewards also encode placement rules (§3 Volta).
10. **Edge deploy and hot-path budget.** Ampere's student must meet 1 ms with 0 allocs on Mac
    and 4090 nodes. The champion goes through MC, so `champion_sync`/`mind_sync` need an
    MC-proxied mode (no Watt keys on nodes).
11. **Hand features in today's inputs** (invariant 1): `pearl_est` clamps and floors,
    `mem_tier`, `*_norm` fleet ratios, `node_embed_cap = 0.8·mem_tier + 0.2`
    (`rl_placer.rs:1201-1221`). The new events carry raw series values only; the
    `WorkloadDescriptor` weights (`rl_control.rs:594-632`) are hand features too.
12. **SDK version skew.** The fleet pins watt-rl-sdk v0.9.3. The facade (`watt`, `Mind`,
    `Project`) needs a bump in its own commit; the old `ManagedEngine`/`VerifiedEngine` keep
    serving the legacy path until each handover.
