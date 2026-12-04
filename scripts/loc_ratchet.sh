#!/usr/bin/env bash
# LOC ratchet: library source under crates/*/src must not grow past scripts/loc_baseline.txt.
# Counted: tracked .rs under crates/*/src, excluding `tests.rs` files and each file's trailing
# `#[cfg(test)]` block. Not counted: tests/, benches/, examples/, fixtures, generators.
# The baseline never goes up without Harrison's explicit OK; `--update` only lowers it.
set -euo pipefail
cd "$(dirname "$0")/.."
src_files() { git ls-files 'crates/*' | grep -E '^crates/[^/]+/src/.*\.rs$' | grep -v '/tests\.rs$' | grep -E "${1:-.}"; }
count() { src_files "${1:-.}" | xargs awk '/^#\[cfg\(test\)\]/ { skip[FILENAME] = 1 } !skip[FILENAME] { n++ } END { print n + 0 }'; }
total=$(count)
contract=$(count '^crates/watt-train-schema/')
base=$(awk '$1 == "src" { print $2 }' scripts/loc_baseline.txt)
echo "loc: src $total (shared contract watt-train-schema $contract, rest $((total - contract))); baseline $base"
if [ "${1:-}" = "--update" ]; then
  if [ "$total" -lt "$base" ]; then
    sed -i.bak "s/^src .*/src $total/" scripts/loc_baseline.txt && rm -f scripts/loc_baseline.txt.bak
    echo "loc: baseline lowered to $total"
  fi
  exit 0
fi
if [ "$total" -gt "$base" ]; then
  echo "loc: FAIL, $((total - base)) src lines over the baseline: delete as much elsewhere in the same change" >&2
  exit 1
fi
[ "$total" -lt "$base" ] && echo "loc: $((base - total)) under; run scripts/loc_ratchet.sh --update to lock it in"
exit 0
