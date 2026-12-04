#!/usr/bin/env bash
# LOC ratchet: tracked Rust under crates/ must not grow past scripts/loc_baseline.txt.
# `--update` lowers (never raises) the baseline to the current count.
set -euo pipefail
cd "$(dirname "$0")/.."
count() { git ls-files "$@" | grep '\.rs$' | xargs cat 2>/dev/null | wc -l | tr -d ' '; }
total=$(count 'crates/*')
contract=$(count 'crates/watt-train-schema/*')
base=$(awk '$1 == "total" { print $2 }' scripts/loc_baseline.txt)
echo "loc: total $total (shared contract watt-train-schema $contract, rest $((total - contract))); baseline $base"
if [ "${1:-}" = "--update" ]; then
  if [ "$total" -lt "$base" ]; then
    sed -i.bak "s/^total .*/total $total/" scripts/loc_baseline.txt && rm -f scripts/loc_baseline.txt.bak
    echo "loc: baseline lowered to $total"
  fi
  exit 0
fi
if [ "$total" -gt "$base" ]; then
  echo "loc: FAIL, $((total - base)) lines over the baseline (delete something, or raise it in a reviewed commit)" >&2
  exit 1
fi
[ "$total" -lt "$base" ] && echo "loc: $((base - total)) under; run scripts/loc_ratchet.sh --update to lock it in"
exit 0
