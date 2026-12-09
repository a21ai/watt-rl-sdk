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
| `act_mask` | `act_mask = decision` on the `baseline` shape (section 1b) |
| `rank` | a rank head `pick` (`actor.3 [H,1]`) and per-group candidate orderings (section 1c) |

Each case directory has `spec.json` (the `ProjectSpec`), `champion.safetensors`, `events.json`,
`expected.json` and a `README.md` describing exactly what it checks. Tolerance: **1e-5
absolute** on every float. The SDK itself matches within about 1.5e-6.

## 1. Forward-pass parity: run your reference on our champion

1. Load `champion.safetensors` into your reference forward pass (the model the exporter
   writes from). All tensors are `F32`, every weight is `[in, out]` row-major.
2. Feed `events.json` in order. Each event's `obs` is its encoded feature slot (already
   encoded per `spec.json`: `symlog(amount)`, `urgent` as 0/1, `channel` one-hot), so you can
   use `obs` directly. `ts`, `kind` and the entity id do not enter the trunk (no event-token
   tensors, `loops = 1`).
3. Keep one recurrent state per entity, starting at zeros.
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

Heads, from the features `x`:

- `alert` (bool, `actor.0`, 2 logits `z`): `p = sigmoid((z1 - z0) / T0)`; `T0 = temperature.0`
  or 1.
- `amount` (number, `actor.1`): plain → `p = symexp(r[len / 2])`; quantile → the monotone
  transform of the raw outputs (`sort`, or `cumsoftplus`: `q0 = r0`,
  `qi = q(i-1) + softplus(ri)`), then `symexp` each; `quantiles` = those values and `p` = the
  0.5 level (linear between levels). `symexp(y) = sign(y) * (exp(min(|y|, 20)) - 1)`.
- `reply` (act, `actor.2`, 3 logits): `probs = softmax(logits / T2)` and
  `choose = argmax logits` (always policy `π`, matching `probs` and `decide`); with `q.2.*`:
  `q = x · q.2.weight + q.2.bias`, `v = x · v.2.weight + v.2.bias` or, without `v.2.*`,
  `v = Σ probs * q`, `advantage = q - v`. Without Q: `q`, `v` and `advantage` are `null`.

### 1b. Act mask (`act_mask = decision`)

Before step 3, on every event with `"global": false` whose `kind` is an act's decision kind
(`reply` decides at `A`), zero that act's choice slots in `obs`: its `field` (`channel`, slots
`[2, 5)` here; `FieldSpec.slot .. slot + width` in `spec.json`), or every factor field for a
factored act. `obs` in `events.json` is the **unmasked** encoding. Kind-`B` events are not masked.

### 1c. Rank heads (`rank`)

`pick` is head `k = 3` (#outcomes + #acts + 0): `score = x · actor.3.weight + actor.3.bias`
(raw, no transform; `head_kinds` entry `continuous`), compared as `reads[].pick.score`.
`expected.json` → `rankings`: per decision event (kind `A`), `candidates` = the later kind-`B`
events of its `group` up to that group's next decision, `scores` = each candidate entity's
score read right after its own event, `order` = `candidates` sorted by score descending.
Neighbouring scores differ by more than 1e-3, so your order must match exactly.

## 2. Exporter parity: export our weights from your trainer

For each case, load the tensors from `champion.safetensors` into your model (or set the same
weights), export with your exporter for the case's `spec.json`, and compare with ours:

- every tensor: same name, shape, dtype and **byte-identical** data;
- every `__metadata__` key and value identical (`arch`, `obs_dim`, `hidden`, `layers`, `loops`,
  `head_names`, `head_kinds`, `input_schema` (required: `Mind` refuses a checkpoint without
  it), plus `quantiles.{k}`, `quantile_monotone.{k}`, `act_mask`).

Compare per tensor and per key, not whole files: JSON key order and header padding may
differ between writers, and `Mind` does not depend on them.

**Head index `k`** in every key (`actor.{k}`, `q.{k}`, `v.{k}`, `temperature.{k}`,
`quantiles.{k}`, `quantile_monotone.{k}`) is the head's position in spec order:
all `outcomes`, then all `acts`, then all `ranks`. Here: `0 = alert`, `1 = amount`,
`2 = reply`, and in `rank` also `3 = pick` (`actor.3.*`).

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
