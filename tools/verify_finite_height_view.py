#!/usr/bin/env python3
"""Replay direct RZHF1 viewport demand against a separately built R127, without X11.

Requires the candidate source checkout, a locked local Cargo dependency cache,
two real binaries, and FFmpeg. Optional raw-depth cross-build uses a private
temporary copy of the *unmodified* R127 source, never edits the baseline.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def run(args, cwd=None, env=None, ok=True):
    p = subprocess.run(list(map(str, args)), cwd=cwd, env=env, capture_output=True)
    if (p.returncode == 0) != ok:
        raise RuntimeError(f"{args[0]} returned {p.returncode}: {p.stderr[-2500:]!r}")
    return p


def check(equal, message):
    if not equal:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="frozen R127 executable")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--proof-dir", type=Path, required=True, help="new directory")
    parser.add_argument("--reference-source", type=Path, help="optional original R127 source for actual f32 depth")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    root = args.proof_dir.resolve()
    check(not root.exists(), "proof directory must be new")
    root.parent.mkdir(parents=True, exist_ok=True)
    baseline, candidate = args.reference.resolve(), args.candidate.resolve()
    check("window --scene FILE.json --height-atlas" in run([candidate, "--help"]).stdout.decode(),
          "candidate does not advertise the new path")
    env = dict(os.environ, ROZZ_HEIGHT_VIEW_PROOF=str(root))
    cargo = ["cargo", "test", "--offline", "--locked", "--bin", "rozzmodeling"]
    run([*cargo, "write_height_view_reference_inputs", "--", "--ignored"], cwd=repo, env=env)
    report = {"reference_sha256": digest(baseline.read_bytes()),
              "candidate_sha256": digest(candidate.read_bytes()), "frames": [], "controls": []}
    for n in (8, 16):
        d = root / f"n{n}"
        a = d / "atlas.rzhf"
        for i in range(6):
            cli = ["render", "--scene", d / f"{i}.json", "--height-atlas", a,
                   "--width", 640, "--height", 360, "--out"]
            p0, p1 = d / f"{i}.reference.png", d / f"{i}.legacy.png"
            old = json.loads(run([baseline, *cli, p0]).stdout)
            new = json.loads(run([candidate, *cli, p1]).stdout)
            check(p0.read_bytes() == p1.read_bytes(), f"legacy PNG N{n} frame {i}")
            check(old["height_atlas"] == new["height_atlas"] and old["geometry"] == new["geometry"],
                  f"legacy geometry/read accounting N{n} frame {i}")
            rgb = run(["ffmpeg", "-v", "error", "-i", p0, "-f", "rawvideo", "-pix_fmt", "rgb24",
                       "-threads", 1, "pipe:1"]).stdout
            check(rgb == (d / f"{i}.rgb").read_bytes(), f"direct viewport RGB N{n} frame {i}")
            report["frames"].append({"n": n, "visit": i, "rgb": digest(rgb),
                "depth": digest((d / f"{i}.depth").read_bytes()), "atlas": old["height_atlas"]})
        u0, u1 = d / "procedural.reference.png", d / "procedural.legacy.png"
        cli = ["render", "--scene", d / "0.json", "--width", 640, "--height", 360, "--out"]
        run([baseline, *cli, u0]); run([candidate, *cli, u1])
        check(u0.read_bytes() == u1.read_bytes(), "ordinary procedural output changed")
        ordinary = run(["ffmpeg", "-v", "error", "-i", u0, "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "-threads", 1, "pipe:1"]).stdout
        authored = (d / "0.rgb").read_bytes()
        diff = sum(ordinary[j:j+3] != authored[j:j+3] for j in range(0, len(authored), 3))
        check(diff > 0, "oracle does not distinguish procedural fallback")
        p0, p1 = d / "reference.rzim", d / "legacy.rzim"
        cli = ["pack-indexed", "--scene", d / "full.json", "--height-atlas", a, "--out"]
        run([baseline, *cli, p0]); run([candidate, *cli, p1])
        check(p0.read_bytes() == p1.read_bytes(), "indexed production bytes changed")
        report["controls"].append({"n": n, "different_procedural_pixels": diff,
            "legacy_pack_bytes": p0.stat().st_size, "legacy_pack_sha256": digest(p0.read_bytes())})

    report["raw_depth_against_frozen_source"] = False
    if args.reference_source:
        src = args.reference_source.resolve()
        checksum = hashlib.sha256()
        files = [src / "Cargo.toml", src / "Cargo.lock",
                 *(p for p in (src / "src").rglob("*") if p.is_file())]
        for p in sorted(files, key=lambda p: p.relative_to(src).as_posix()):
            checksum.update(p.relative_to(src).as_posix().encode() + b"\0")
            checksum.update(hashlib.sha256(p.read_bytes()).digest())
        check(checksum.hexdigest() == "99bea76da76d99afd9724c9d177d06587eeb7d9a5225504e69d26cbd549728df",
              "frozen R127 source manifest is not the expected original")
        with tempfile.TemporaryDirectory(prefix="rozz-height-reference-") as tmp:
            copy = Path(tmp) / "r127"
            shutil.copytree(src, copy, ignore=shutil.ignore_patterns(".git", "target"))
            shutil.copyfile(repo / "tools/height_view_frozen_depth.rs", copy / "src/height_view_frozen_test.rs")
            with (copy / "src/main.rs").open("a", encoding="utf-8") as f:
                f.write("\n#[cfg(test)] mod height_view_frozen_test;\n")
            run([*cargo, "height_view_frozen_test", "--", "--ignored"], cwd=copy,
                env=dict(env, CARGO_TARGET_DIR=str(Path(tmp) / "target")))
            for n in (8, 16):
                for i in range(6):
                    d = root / f"n{n}"
                    check((d / f"{i}.r127.depth").read_bytes() == (d / f"{i}.depth").read_bytes(),
                          f"cross-build raw f32 mismatch N{n} frame {i}")
        report["raw_depth_against_frozen_source"] = True
    (root / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Verified {len(report['frames'])} direct RGB/legacy PNG frames; cross-build raw depth: "
          f"{report['raw_depth_against_frozen_source']}. Results: {root / 'report.json'}")


if __name__ == "__main__":
    main()
