#!/usr/bin/env python3
"""Frozen-R128 RED replay, only for one exact authored Bo pose."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess

BASE_ELF = "a09ef9a65bfc1a23652e76ea9a3ceb87bbcd0562422203ff7ed1ad26cc95e673"
BO_GLB = "d7f5c2107eced061a1da5c9bf0d6effa8e2e729a6cb79a5c22d21e2c91190c6f"
TIME = 0.3012765944004059
KEY = "12"
JOINT = "lowerarm01.R"
WIDTH, HEIGHT = 320, 240


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def call(exe, *args):
    proc = subprocess.run([exe, *map(str, args)], capture_output=True, timeout=60)
    if proc.returncode:
        return proc.returncode, json.loads(proc.stderr)
    return 0, json.loads(proc.stdout)


def good(result):
    code, report = result
    assert code == 0 and report["ok"], result
    return report


def refused(result, command):
    code, report = result
    assert code != 0 and not report["ok"], result
    assert report["error"]["code"] == "usage"
    assert report["error"]["path"] == command, result
    return {"exit_code": code, "receipt": report}


def red(exe, glb, room):
    assert sha(exe) == BASE_ELF
    assert sha(glb) == BO_GLB
    room.mkdir()
    original = room / "bo-original.glb"
    shutil.copyfile(glb, original)
    p = room / "neutral.rzactor"
    good(call(exe, "place-external-actor", "--asset", original,
              "--translate", "0,0,0", "--out", p))
    assert p.read_bytes() == struct.pack("<8sI3f", b"RZACTR1\0", original.stat().st_size, 0, 0, 0) + original.read_bytes()
    h = sha(p)
    original.unlink()
    moved = room / "moved"
    moved.mkdir()
    p = p.rename(moved / p.name)
    bad = moved / "refused.rzactor"
    edit = "pose-external-actor"
    snapshot = "render-external-actor-pose"
    request = ("--actor-project", p, "--clip", "Walk", "--key", KEY)
    form = ("--joint", JOINT, "--local-z-deg", "5")
    report = {
        "frozen_exe_sha256": BASE_ELF,
        "glb_sha256": BO_GLB,
        "neutral_project_sha256": h,
        "scope": {"key": int(KEY), "seconds": TIME, "joint": JOINT, "axis": "+Z", "degrees": 5},
        "source_directory_removed": not original.exists(),
        "frozen_edit_refusal": refused(call(exe, edit, *request, *form, "--out", bad), edit),
    }
    assert not bad.exists()
    zero = moved / "zero.rzactor"
    report["frozen_zero_refusal"] = refused(
        call(exe, edit, *request, "--joint", JOINT, "--local-z-deg", "0", "--out", zero), edit)
    assert not zero.exists()
    shot = moved / "refused.png"
    report["frozen_preview_refusal"] = refused(
        call(exe, snapshot, *request, "--width", WIDTH, "--height", HEIGHT, "--out", shot), snapshot)
    assert not shot.exists()
    sentinel = moved / "existing.rzactor"
    sentinel.write_bytes(b"R129 RED existing user file")
    report["frozen_sentinel_refusal"] = refused(call(exe, edit, *request, *form, "--out", sentinel), edit)
    assert sentinel.read_bytes() == b"R129 RED existing user file"
    assert sha(p) == h and sha(glb) == BO_GLB
    decoded = moved / "extracted.glb"
    good(call(exe, "extract-external-actor", "--actor-project", p, "--out", decoded))
    assert decoded.read_bytes() == glb.read_bytes()
    decoded.unlink()
    report["original_extraction"] = {"bytes": glb.stat().st_size, "sha256": BO_GLB}
    report["original_clip_controls"] = {}
    for clip in ("Walk", "Run"):
        opts = ("--clip", clip, "--fps", "24", "--width", WIDTH, "--height", HEIGHT)
        direct = room / f"original-{clip}.png"
        pnd = room / f"package-{clip}.png"
        raw = good(call(exe, "play-external-rig", "--asset", glb, *opts, "--out", direct))
        plain = good(call(exe, "play-external-rig", "--actor-project", p, *opts, "--out", pnd))
        assert direct.read_bytes() == pnd.read_bytes()
        checks = ("camera", "light", "times_seconds", "intervals", "vertices", "triangles", "frames")
        assert all(raw[k] == plain[k] for k in checks)
        report["original_clip_controls"][clip] = {"sha256": sha(pnd), **{k: raw[k] for k in checks}}
    path = room / "red-cli.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{path}: {sha(path)}")


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("frozen", type=Path)
    arg.add_argument("bo", type=Path)
    arg.add_argument("new_output_directory", type=Path)
    args = arg.parse_args()
    red(args.frozen.resolve(strict=True), args.bo.resolve(strict=True), args.new_output_directory.resolve())
