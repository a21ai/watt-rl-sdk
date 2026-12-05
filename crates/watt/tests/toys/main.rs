//! One toy project per project shape, each written exactly as a small project would (project
//! code ≤ 40 lines, counted between the `// ---- project code` markers), then checked end to
//! end on synthetic data: derive → spec → `build_local` → label-free tape → labels from the
//! tape (what `watt-train` does) equal labels from the raw rows → a lookup-table fit on the
//! train shards beats chance/baseline on the lockbox.
//!
//! | shape                              | test                 |
//! |------------------------------------|----------------------|
//! | bool outcome                       | `toy_bool`           |
//! | number outcome with quantiles      | `toy_quantile`       |
//! | rank                               | `toy_rank`           |
//! | rank with a logged choice (IPS)    | `toy_rank_ips`       |
//! | act + simulator + global scope     | `toy_act_sim_global` |
//! | fleet-wide (global) outcome        | `toy_fleet_outcome`  |
//! | head-set changes after Gen 1       | `toy_head_changes`   |

mod act_sim_global;
mod bool_outcome;
mod common;
mod declarations;
mod fleet_outcome;
mod head_changes;
mod quantile;
mod rank;
mod rank_ips;
