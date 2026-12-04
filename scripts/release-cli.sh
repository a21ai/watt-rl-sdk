#!/usr/bin/env bash
# Publish this checkout's `watt-rl` to the shared channel every agent runs: build release,
# copy to ~/.area21/bin/watt-rl-releases/watt-rl-<sha>, re-point the shared link.
set -euo pipefail
cd "$(dirname "$0")/.."
sha=$(git rev-parse --short HEAD)
cargo build -q --release -p watt-client --bin watt-rl
dir="$HOME/.area21/bin/watt-rl-releases"
mkdir -p "$dir"
cp target/release/watt-rl "$dir/watt-rl-$sha"
WATT_RL_LINK="${WATT_RL_LINK:-/opt/homebrew/bin/watt-rl}" "$dir/watt-rl-$sha" self-update
