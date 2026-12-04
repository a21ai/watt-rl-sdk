#!/usr/bin/env bash
# Per-project ML-LOC budget (Bitter-Lesson invariant #11): the lines of a project that touch
# Watt. Counts non-blank, non-comment lines of every source file under <project_dir> that
# references `watt::`, `watt_rl_sdk` or `watt_client`, excluding tests (`tests/`,
# `tests.rs`, `*_test.rs`, and everything after the first `#[cfg(test)]`) and build output.
#
#   scripts/ml_loc.sh <project_dir> [budget]     (budget defaults to 100; fails when above)
set -euo pipefail
dir=${1:?usage: ml_loc.sh <project_dir> [budget]}
budget=${2:-100}
[ -d "$dir" ] || { echo "ml_loc: no such directory: $dir" >&2; exit 2; }

total=0
while IFS= read -r f; do
  n=$(awk '
    /^[[:space:]]*#\[cfg\(test\)\]/ { exit }
    /^[[:space:]]*$/ { next }
    /^[[:space:]]*\/\// { next }
    { n++ }
    END { print n + 0 }' "$f")
  echo "  $n $f"
  total=$((total + n))
done < <(
  find "$dir" -type f \( -name '*.rs' -o -name '*.py' -o -name '*.ts' -o -name '*.go' \) \
    ! -path '*/target/*' ! -path '*/node_modules/*' ! -path '*/tests/*' \
    ! -name 'tests.rs' ! -name '*_test.rs' ! -name '*_test.go' ! -name '*.test.ts' |
    sort | xargs grep -lE 'watt::|watt_rl_sdk|watt_client' 2>/dev/null || true
)

if [ "$total" -gt "$budget" ]; then
  echo "ML-LOC $dir: $total > $budget (invariant #11: ML plumbing belongs in the SDK)" >&2
  exit 1
fi
echo "ML-LOC $dir: $total <= $budget"
