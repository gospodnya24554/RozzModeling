#!/usr/bin/env bash
# Alternate order to reduce bias from cold cores, throttling and neighboring jobs.
set -euo pipefail
bin="${1:-target/release/rozzmodeling}"
dest="${2:-out/bench}"
mkdir -p "$dest"
for run in 1 2 3; do
    if ((run % 2)); then modes=(cached rebuild); else modes=(rebuild cached); fi
    for mode in "${modes[@]}"; do
        flags=()
        if [[ "$mode" == rebuild ]]; then flags+=(--uncached-shadows); fi
        "$bin" bench --width 960 --height 540 --warmup 8 --frames 60 "${flags[@]}" >"$dest/shadows-$mode-$run.json"
    done
done
python3 - "$dest" <<'PY'
import json, pathlib, statistics, sys
root=pathlib.Path(sys.argv[1])
def read(mode):
    rows=[json.loads((root / f"shadows-{mode}-{i}.json").read_text()) for i in (1,2,3)]
    assert all(r["width"] == 960 and r["height"] == 540 and r["frames"] == 60 for r in rows)
    return {field:statistics.median(r[field] for r in rows) for field in ("p50_ms","p95_ms","mean_ms","fps")}
a,b=read("cached"),read("rebuild")
result={"cached":a,"rebuild":b,"median_p50_speedup": b["p50_ms"]/a["p50_ms"],"median_p50_reduction_pct":100*(1-a["p50_ms"]/b["p50_ms"])}
(root / "shadows-summary.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result, indent=2))
PY
