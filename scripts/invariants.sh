#!/usr/bin/env bash
# Bitter-Lesson invariant gates (the invariants table of the Watt interface doc). Each check
# prints what broke; the script exits non-zero when any check fails.
#
#   scripts/invariants.sh                 all checks
#   SKIP_CARGO=1 scripts/invariants.sh    source checks only (no cargo test runs)
set -uo pipefail
cd "$(dirname "$0")/.."

fail=0
bad() {
  echo "INVARIANT FAILED: $*" >&2
  fail=1
}

# Project crates (Watt-RL projects on the facade, not SDK code): their source may name
# projects; each has the per-project ML-LOC budget below.
PROJECTS='crates/watt-meta crates/watt-fleet crates/watt-volta crates/watt-ampere'

# SDK source without test code: `tests.rs`, `tests/` and everything after the first
# `#[cfg(test)]` may use realistic fixtures. Prints `file:line:text`.
sdk_source() {
  find crates/*/src -name '*.rs' ! -name tests.rs ! -path '*/tests/*' | sort | while read -r f; do
    case " $PROJECTS " in *" ${f%%/src/*} "*) continue ;; esac
    awk '/^[[:space:]]*#\[cfg\(test\)\]/ { exit } { printf "%s:%d:%s\n", FILENAME, FNR, $0 }' "$f"
  done
}

# #11 Generic code lives once: no project names in SDK code. Names that are also English or
# ML words (Quant/quantization, Worth/worth, Clip RL/clipping) match only in their project
# spellings: capitalized, a quoted slug, or `clip-rl`.
NAMES='asg|squeegee|shreddy|shreddys|twetch|roswell|lilypad|prism|hookshot|kestrel|ribbit|volta|ampere|clip[-_ ]?rl'
B='(^|[^A-Za-z0-9])'
E='([^A-Za-z0-9]|$)'
src=$(sdk_source)
names_hits=$(
  printf '%s\n' "$src" | grep -E -i "^[^:]*:[0-9]+:.*$B($NAMES)$E"
  printf '%s\n' "$src" | grep -E "^[^:]*:[0-9]+:.*($B(Quant|Worth)$E|[\"'\`/](quant|worth)([-\"'\`/.]|$))"
)
if [ -n "$names_hits" ]; then
  bad "#11 project names in SDK code ($(printf '%s\n' "$names_hits" | wc -l | tr -d ' ') lines):"
  printf '%s\n' "$names_hits" >&2
else
  echo "ok  #11 no project names in SDK code"
fi

# #11 per-project ML-LOC budget (100) for every project crate in this workspace. Projects
# over budget are listed in scripts/ml_loc_baseline.txt; they may shrink, never grow.
for p in $PROJECTS; do
  base=$(awk -v p="$p" '$1 == p { print $2 }' scripts/ml_loc_baseline.txt)
  if [ -n "$base" ]; then
    echo "WARN #11 $p is over the 100 ML-LOC budget; ratchet baseline $base" >&2
  fi
  if ! scripts/ml_loc.sh "$p" "${base:-100}"; then
    bad "#11 ML-LOC budget exceeded in $p"
  fi
done

if [ "${SKIP_CARGO:-0}" != 1 ]; then
  # #2 no hand knobs on Project, #3 Outcome is the only label path.
  if cargo test -q -p watt --test invariants; then
    echo "ok  #2 no hand knobs, #3 Outcome is the only label path"
  else
    bad "#2/#3 facade invariants (crates/watt/tests/invariants.rs)"
  fi
  # Zero-alloc + p99 gates, release build for the real latency budget.
  if cargo test -q --release -p watt-rl-sdk --test mind_hotpath; then
    echo "ok  zero-alloc + p99 (release)"
  else
    bad "zero-alloc / p99 gate (crates/watt-rl-sdk/tests/mind_hotpath.rs, release)"
  fi
fi

# LOC is informational until the full vision passes (Harrison: "lower is better", no fixed
# target); it becomes "only shrinks" again after the factor-down pass.
bash scripts/loc_ratchet.sh 2>&1 | sed 's/^/info /' || true

if [ "$fail" != 0 ]; then
  echo "invariants: FAILED" >&2
  exit 1
fi
echo "invariants: all passed"
