#!/usr/bin/env python3
"""Real Studio fixed-SPP PNG parity and independent FFmpeg RGB witness."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

SOURCE = Path(__file__).resolve().parents[1] / "examples" / "studio.scene.json"
W, H, SEED = 137, 83, 641
STAGES = (4, 8, 16, 32)
SENTINEL = b"existing final is not a partial bitmap\n"


def cli(engine, *args):
    return subprocess.run([str(engine), *(str(x) for x in args)], capture_output=True, timeout=90)


def passed(proc):
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    return json.loads(proc.stdout)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rgb(ffmpeg, file):
    p = subprocess.run(
        [ffmpeg, "-v", "error", "-threads", "1", "-i", str(file),
         "-pix_fmt", "rgb24", "-f", "rawvideo", "-threads:v", "1", "pipe:1"],
        capture_output=True, check=True, timeout=30,
    )
    assert len(p.stdout) == W*H*3
    return p.stdout


def verify(engine, baseline, ffmpeg, work):
    report = passed(cli(engine, "inspect", "--scene", SOURCE))
    assert report["geometry"]["meshes"] == 16 and report["geometry"]["triangles"] == 23756
    frame = ["--scene", SOURCE, "--width", W, "--height", H, "--seed", SEED]
    last, preview = work/"final.png", work/"previews"
    last.write_bytes(SENTINEL)
    p = cli(engine, "trace-progressive", *frame, "--out", last, "--preview-dir", preview)
    if p.returncode:
        assert last.read_bytes() == SENTINEL and not preview.exists(), p.stderr
    result = passed(p)
    assert result["backend"] == "path_trace_cpu"
    assert result["profile"] == "fixed32_untextured_pinhole"
    assert result["traced_samples"] == W*H*32 == 363872
    assert result["stages"] == [{"samples": n, "traced_samples": W*H*n} for n in STAGES]
    assert result["workspace"] == {
        "state_bytes": W*H*24, "packed_frame_bytes": W*H*4, "total_bytes": W*H*28
    }
    assert sorted(x.name for x in preview.iterdir()) == ["0004.png", "0008.png", "0016.png"]
    values = []
    for n in STAGES:
        candidate = last if n == 32 else preview/f"{n:04}.png"
        old = work/f"old-{n}.png"
        new = work/f"ordinary-{n}.png"
        assert passed(cli(baseline, "trace", *frame, "--samples", n, "--out", old))["traced_samples"] == W*H*n
        assert passed(cli(engine, "trace", *frame, "--samples", n, "--out", new))["traced_samples"] == W*H*n
        data = candidate.read_bytes()
        assert data == old.read_bytes() == new.read_bytes(), ("byte parity", n)
        decoded = rgb(ffmpeg, candidate)
        assert decoded == rgb(ffmpeg, old)
        values.append({"samples": n, "png_sha256": sha(data), "rgb_sha256": sha(decoded)})
    assert len(set(v["rgb_sha256"] for v in values)) == 4
    repeat = work/"final-only.png"
    no_preview = passed(cli(engine, "trace-progressive", *frame, "--out", repeat))
    assert no_preview["stages"] == result["stages"] and repeat.read_bytes() == last.read_bytes()
    assert not list(work.rglob(".rozz-*.tmp"))
    return {"geometry": report["geometry"], "size": [W, H], "seed": SEED,
            "work_paths": result["traced_samples"], "would_retrace_paths": W*H*sum(STAGES),
            "workspace": result["workspace"], "stages": values,
            "final_without_previews_same": True}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", type=lambda v: Path(v).resolve())
    p.add_argument("--baseline", type=lambda v: Path(v).resolve(), required=True)
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--proof-dir", type=lambda v: Path(v).resolve())
    a = p.parse_args()
    if a.proof_dir:
        a.proof_dir.mkdir(parents=True, exist_ok=False)
        result = verify(a.engine, a.baseline, a.ffmpeg, a.proof_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="rozz-progressive-") as d:
            result = verify(a.engine, a.baseline, a.ffmpeg, Path(d))
    print(json.dumps(result, indent=2, sort_keys=True))
