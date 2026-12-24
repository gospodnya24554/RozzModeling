#!/usr/bin/env bash
# Capture machine-readable measurements with exactly the release binary you ship.
set -euo pipefail
bin="${1:-target/release/rozzmodeling}"
dest="${2:-out/bench}"
mkdir -p "$dest"
{
  uname -sm
  command -v rustc >/dev/null && rustc --version || true
  if [[ -r /proc/cpuinfo ]]; then
    grep -m1 'model name' /proc/cpuinfo || true
  fi
  wc -c "$bin"
} >"$dest/environment.txt"
for resolution in 640x360 960x540 1280x720; do
  "$bin" bench --width "${resolution%x*}" --height "${resolution#*x}" --warmup 8 --frames 60 >"$dest/cpu-${resolution}.json"
done
