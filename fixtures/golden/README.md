# Golden parity fixtures (for the watt-train team)

These cases pin what `Mind` (the SDK runtime) computes from a `watt-train` champion export,
one case per head extension in `watt_train_schema::export` (docs/WATT_INTERFACE_PLAN.md §C6).
If your reference forward pass matches `expected.json` here, and your exporter writes the same
tensors and metadata, a champion from your new exporter works in `Mind` as soon as you ship it.

| Case | Checks |
| --- | --- |
| `baseline` | bool + number + act heads, no extensions (trunk, event encoding, plain head math) |
| `quantile_sort` | quantile head, `quantile_monotone = sort` |
| `quantile_cumsoftplus` | quantile head, `quantile_monotone = cumsoftplus` |
| `qv` | act Q + V |
| `q_only` | act Q without V (`V = Σ π Q`) |
| `temperature` | calibration temperature on the bool head and the act head |
| `memory_hier_group` | `memory = hier`, group tier only (`global.hidden = 0`) |
| `memory_hier_group_global` | `memory = hier`, group tier + global tier |

Each case directory has `spec.json` (the `ProjectSpec`), `champion.safetensors`, `events.json`,
`expected.json` and a `README.md` describing exactly what it checks. Tolerance: **1e-5
absolute** on every float. The SDK itself matches within about 1.5e-6.

## 1. Forward-pass parity: run your reference on our champion

1. Load `champion.safetensors` into your reference forward pass (the model the exporter
   writes from). All tensors are `F32`, every weight is `[in, out]` row-major.
2. Feed `events.json` in order. Each event's `obs` is its encoded feature slot (already
   encoded per `spec.json`: `symlog(amount)`, `urgent` as 0/1, `channel` one-hot), so you can
   use `obs` directly. `ts`, `kind` and the entity id do not enter this trunk (no event-token
   tensors, `loops = 1`). The memory cases name their files the same way, so a trainer-exported
   `expected.json` for `memory_hier_*` diffs directly against ours.
3. Keep one recurrent state per entity, starting at zeros; with `memory = hier` also one
   group-tier state per group id and one global-tier state (section 1b):
   - an event with `"global": false` steps its **entity**'s trunk (and then, with
     `memory = hier`, its group's tier when it has a `group`);
   - an event with `"global": true` steps only the **global tier** (its `entity` and `group`
     are ignored; no entity state, no heads).
4. After every event, compare with `expected.json` → `steps[i].reads`: one row per entity in
   `[1, 2, 3]`. A row is `null` for every head before the entity's first event. Every head
   reads the entity's own state.

The trunk (`arch = mingru`, `layers = 1`), per step with `x_in = obs · enc.weight + enc.bias`
and `[a_h | a_g | a_p] = x_in · layers.0.mingru.weight + layers.0.mingru.bias` (columns
`[0, H)`, `[H, 2H)`, `[2H, 3H)`):

```
h~ = a_h + 0.5        if a_h >= 0, else sigmoid(a_h)
s  = s + sigmoid(a_g) * (h~ - s)            # the stored state
x  = sigmoid(a_p) * s + (1 - sigmoid(a_p)) * x_in   # the features every head reads
```

### 1b. Hierarchical memory (`memory = hier`)

Each tier `t` (`group`, and `global` when `global.hidden > 0`) is a one-layer MinGRU of width
`H_t` with the same cell as the trunk: `x_t = obs · t.enc.weight + t.enc.bias`, `[a_h | a_g |
a_p] = x_t · t.layers.0.mingru.weight + t.layers.0.mingru.bias`, `s_t` as above, and its
**output** `y_t = sigmoid(a_p) * s_t + (1 - sigmoid(a_p)) * x_t` (not `s_t`) is cached: one
`y_grp[g]` per group id, one `y_glb`, all zeros before their first step. The trunk input
becomes

```
x_in = obs · enc.weight + enc.bias
     + y_grp[g] · fuse.group.weight      # [Hg, H], no bias; omitted when the event has no group
     + y_glb    · fuse.global.weight     # [Hb, H], no bias; only with a global tier
```

and feeds layer 0 and the `(1 - sigmoid(a_p)) * x_in` skip. Order per entity event with group
`g`: (1) build `x_in` with the **previous** `y_grp[g]` and `y_glb`; (2) step the trunk and read
the heads; (3) **then** step the group tier on `obs`: `y_grp[g] ← tier(obs)`. A global event
steps only the global tier: `y_glb ← tier(obs)`. Metadata: `memory = hier`, `group.hidden`,
`global.hidden` (`0` = no global tier and no `global.*` / `fuse.global.*`), `group.layers` /
`global.layers` = `1`.

Heads, from the features `x`:

- `alert` (bool, `actor.0`, 2 logits `z`): `p = sigmoid((z1 - z0) / T0)`; `T0 = temperature.0`
  or 1.
- `amount` (number, `actor.1`): plain → `p = symexp(r[len / 2])`; quantile → the monotone
  transform of the raw outputs (`sort`, or `cumsoftplus`: `q0 = r0`,
  `qi = q(i-1) + softplus(ri)`), then `symexp` each; `quantiles` = those values and `p` = the
  0.5 level (linear between levels). `symexp(y) = sign(y) * (exp(min(|y|, 20)) - 1)`.
- `reply` (act, `actor.2`, 3 logits): `probs = softmax(logits / T2)`; with `q.2.*`:
  `q = x · q.2.weight + q.2.bias`, `v = x · v.2.weight + v.2.bias` or, without `v.2.*`,
  `v = Σ probs * q`, `advantage = q - v`, `choose = argmax q`. Without Q: `q`, `v` and
  `advantage` are `null` and `choose = argmax logits`.

## 2. Exporter parity: export our weights from your trainer

For each case, load the tensors from `champion.safetensors` into your model (or set the same
weights), export with your exporter for the case's `spec.json`, and compare with ours:

- every tensor: same name, shape, dtype and **byte-identical** data;
- every `__metadata__` key and value identical (`arch`, `obs_dim`, `hidden`, `layers`, `loops`,
  `head_names`, `head_kinds`, plus `quantiles.{k}`, `quantile_monotone.{k}`, `memory`,
  `group.hidden`, `global.hidden`, `group.layers`, `global.layers`). The retired `scope.{k}`
  key must not appear: `Mind` rejects it.

Compare per tensor and per key, not whole files: JSON key order and header padding may
differ between writers, and `Mind` does not depend on them.

**Head index `k`** in every key (`actor.{k}`, `q.{k}`, `v.{k}`, `temperature.{k}`,
`quantiles.{k}`, `quantile_monotone.{k}`) is the head's position in spec order:
all `outcomes`, then all `acts`, then all `ranks`. Here: `0 = alert`, `1 = amount`,
`2 = reply`.

## Regenerating (SDK side)

The fixtures are generated by `crates/watt-rl-sdk/tests/golden.rs`: deterministic weights
(SplitMix64 per tensor name), the events, and `expected.json` from an independent `f64`
reference written from the export contract (not from `Mind`). CI fails when the committed bytes
differ from the generator or when `Mind` leaves the tolerance.

```
WATT_GOLDEN_REGEN=1 cargo test -p watt-rl-sdk --test golden   # rewrite
cargo test -p watt-rl-sdk --test golden                       # verify (CI)
```

Changing a case changes its bytes: tell the trainer team when you do.
