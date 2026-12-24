#!/usr/bin/env python3
"""Replay the offscreen candidate + real issued R129 terrain/landmark controls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

BASELINE = "0e62eeea077efaaf54999720a3b637e082686abc9ae026790145c4d4042275da"


def sha(contents):
    return hashlib.sha256(contents).hexdigest()


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(args, success=True):
    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
    proc = subprocess.run(list(map(str, args)), env=env, capture_output=True, timeout=90)
    check((proc.returncode == 0) == success,
          f"{args[0]} returned {proc.returncode}: {proc.stderr[-1800:]!r}")
    return json.loads(proc.stdout if success else proc.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="exact issued R129 executable")
    parser.add_argument("--candidate", type=Path, required=True, help="optimized R130 executable")
    parser.add_argument("--frozen", type=Path, required=True, help="frozen R129 fixture/evidence dir")
    parser.add_argument("--green", type=Path, required=True, help="raw candidate offscreen witness")
    parser.add_argument("--proof-dir", type=Path, required=True, help="new directory for CLI outputs")
    args = parser.parse_args()
    ref, cand = args.reference.resolve(), args.candidate.resolve()
    frozen, green, output = (p.resolve() for p in (args.frozen, args.green, args.proof_dir))
    check(sha(ref.read_bytes()) == BASELINE, "wrong issued R129 binary")
    output.mkdir()
    raw = json.loads((green / "landmark-view.json").read_bytes())
    original = json.loads((frozen / "r129-positioned-reads.json").read_bytes())
    visibility = json.loads((frozen / "landmark-visibility.json").read_bytes())
    check(len(raw) == len(visibility["views"]) == 6, "six exact controls required")
    report = {
        "reference_elf_sha256": BASELINE,
        "candidate_elf_sha256": sha(cand.read_bytes()),
        "frozen_rgb_and_scope_receipt": sha((frozen/"red-cli.json").read_bytes()),
        "issued_terrain_positioned_receipt": sha((frozen/"r129-positioned-reads.json").read_bytes()),
        "candidate_offscreen_receipt": sha((green/"landmark-view.json").read_bytes()),
        "landmark_visibility_analytic_receipt": sha((frozen/"landmark-visibility.json").read_bytes()),
        "views": [],
        "actual_headless_cli": [],
    }
    for ix, n in enumerate((8, 16)):
        d, w = frozen/f"n{n}", output/f"n{n}"
        w.mkdir()
        atlas, scene = d/"hills.rzhf", d/"two-landmarks.scene.json"
        flags = ["window", "--scene", scene, "--height-atlas", atlas]
        refused = run([ref, *flags], False)["error"]
        reaches_backend = run([cand, *flags], False)["error"]
        check(refused["code"] == "atlas_view_scope" and reaches_backend["code"] == "desktop",
              "scoped context did not reach only the headless display boundary")
        report["actual_headless_cli"].append({
            "n": n, "r129_mixed_scope": refused, "r130_mixed_without_display": reaches_backend,
        })

        # The independent ordinary height-atlas mode must still refuse context.
        sentinel = w/"untouched.png"
        sentinel.write_bytes(b"keep: prior independent bytes")
        mixed_flags = ["render", "--scene", scene, "--height-atlas", atlas, "--out", sentinel]
        x = run([ref, *mixed_flags], False)["error"]
        y = run([cand, *mixed_flags], False)["error"]
        check(x == y and x["code"] == "atlas_scene" and
              sentinel.read_bytes() == b"keep: prior independent bytes",
              "mixed context leaked into the old source-height CLI")
        report["actual_headless_cli"][-1]["legacy_render_refusal"] = x

        for i in range(3):
            job = raw[ix*3+i]
            old = original[ix]["visits"][i]
            occlusion = visibility["views"][ix*3+i]
            check(job["n"] == n == occlusion["resolution"] and job["visit"] == i == occlusion["visit"],
                  "witness changed case numbering")
            check(job["positioned_reads"] == old["positioned_reads"] and
                  job["demand"] == old["demand"], "landmarks changed terrain request/cache accounting")
            check(job["ids"] == ["red-threshold", "blue-cairn"] and job["all_resident_backings_kept"],
                  "unexpected landmark ownership")
            hashes = {}
            for ext in ("pni", "rgb", "depth"):
                actual = (green/f"n{n}"/f"{i}.{ext}").read_bytes()
                want = (d/f"{i}.combined.{ext}").read_bytes()
                check(actual == want, f"N{n} visit {i}: differing {ext}")
                hashes[ext] = sha(actual)
            check(occlusion["red_occludes_terrain_pixels"] > 0 and
                  occlusion["blue_occludes_terrain_pixels"] > 0 and
                  occlusion["red_shadow_on_positive_xz_side"] > 0,
                  "non-discriminating seam landmark controls")

            p0, p1 = w/f"{i}.combined.png", w/f"{i}.terrain.png"
            common = ["--width",640,"--height",360]
            run([cand,"render","--scene",d/f"{i}.combined.json",*common,"--out",p0])
            run([cand,"render","--scene",d/f"{i}.crop.json",*common,"--height-atlas",atlas,"--out",p1])
            check(p0.read_bytes() == (d/f"{i}.combined.png").read_bytes(), "plain combined PNG")
            check(p1.read_bytes() == (d/f"{i}.terrain.png").read_bytes(), "legacy direct terrain PNG")
            pack = w/f"{i}.r130.rzim"
            run([cand,"pack-indexed","--scene",d/f"{i}.crop.json","--height-atlas",atlas,"--out",pack])
            check(pack.read_bytes() == (d/f"{i}.r129.rzim").read_bytes(), "legacy indexed archive")
            report["views"].append({"n":n,"visit":i,"exact_geometry_planes":hashes,
                                    "terrain_read_accounting":job["demand"],"visibility":occlusion,
                                    "terrain_png_sha256":sha(p1.read_bytes()),
                                    "plain_combined_png_sha256":sha(p0.read_bytes()),
                                    "indexed_archive_sha256":sha(pack.read_bytes())})
    result = output / "report.json"
    result.write_text(json.dumps(report,indent=2)+"\n")
    print(f"Verified the six offscreen P/N/I/material, RGB and raw f32 worlds; "
          f"actual headless CLI and unchanged old files: {result} ({sha(result.read_bytes())})")


if __name__ == "__main__":
    main()
