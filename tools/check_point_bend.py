#!/usr/bin/env python3
"""Exercise opt-in humanoid point bends, rollback, guarded export and byte compatibility."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent.parent
PRESET = ROOT / "examples/human.scene.json"
COMMANDS = ROOT / "examples/human-nose.commands.json"


def cli(binary, *args, error=None):
    p = subprocess.run([str(binary), *map(str, args)], capture_output=True)
    if error is None:
        assert p.returncode == 0, p.stderr.decode()
    else:
        assert p.returncode != 0 and json.loads(p.stderr)["error"]["code"] == error, p.stderr.decode()
    return p.stdout


def check(candidate, baseline):
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        saved, bent, cleared = (d / f"{k}.json" for k in ("original", "bent", "cleared"))
        set_cmd = json.loads(COMMANDS.read_text())
        clear = d / "clear-cmd.json"
        clear.write_text(json.dumps({"version": 1, "commands": [
            {"op": "clear_point_bend", "id": "adult_manikin", "controller_id": "nose"}]}))
        noop = d / "unchanged.json"
        noop.write_text(json.dumps({"version": 1, "commands": [
            {"op": "modify_object", "id": "adult_manikin", "position": [0, 0, 0]}]}))
        cli(candidate, "apply", "--scene", PRESET, "--commands", noop, "--out", saved)
        cli(candidate, "apply", "--scene", PRESET, "--commands", COMMANDS, "--out", bent)
        desc = json.loads(bent.read_text())
        actual=desc["objects"][0]["geometry"]["point_bend"].copy()
        expected=set_cmd["commands"][0]["controller"].copy()
        points=zip(actual.pop("anchor_m"),expected.pop("anchor_m"),strict=True)
        assert all(abs(a-b)<1e-6 for a,b in points)
        assert actual == expected
        cli(candidate, "apply", "--scene", bent, "--commands", clear, "--out", cleared)
        assert saved.read_bytes() == cleared.read_bytes()
        # Checks use the real writer; neither absent nor existing destinations can change.
        for which in ("export", "export-animation"):
            dst = d / (which + ".glb")
            for existing in (False, True):
                if existing:
                    dst.write_bytes(b"existing-file")
                cli(candidate, which, "--scene", bent, "--out", dst, error="point_bend_export")
                assert dst.read_bytes() == b"existing-file" if existing else not dst.exists()
        # A camera aimed at the nose distinguishes actual committed static and posed surfaces.
        for name, extra in (("bind", []), ("wave", ["--clip", "wave", "--time", "0.79"])):
            comparisons=[]
            for n, data in enumerate((json.loads(saved.read_text()),json.loads(bent.read_text()))):
                data["camera"]={"eye":[0.12,1.63,0.355],"target":[0.0,1.60,0.04],"fov_y_deg":26}
                fixture=d/f"face-{name}-{n}.json"
                fixture.write_text(json.dumps(data))
                target=d/f"face-{name}-{n}.png"
                cli(candidate,"render","--scene",fixture,*extra,"--width","240","--height","192","--out",target)
                comparisons.append(target.read_bytes())
            assert comparisons[0]!=comparisons[1], f"{name} face PNG unchanged"
        # Animation exports the selected actor, not an unrelated controller from another one.
        two=json.loads(bent.read_text())
        other=json.loads(saved.read_text())["objects"][0]
        other["id"]="other"
        two["objects"].append(other)
        two_path=d/"two.json"
        two_path.write_text(json.dumps(two))
        cli(candidate,"export-animation","--scene",two_path,"--actor","other","--clip","walk","--fps","1","--out",d/"other.glb")
        if baseline:
            for name, command, options, suffix in (
                    ("native", "apply", ["--commands", noop], "json"), ("static", "export", [], "glb"),
                    ("motion", "export-animation", ["--clip", "wave", "--fps", "6"], "glb"),
                    ("posed", "render", ["--clip", "wave", "--time", "0.7", "--width", "160", "--height", "128"], "png")):
                old = d / f"old-{name}.{suffix}"
                new = d / f"new-{name}.{suffix}"
                cli(baseline, command, "--scene", PRESET, *options, "--out", old)
                cli(candidate, command, "--scene", cleared, *options, "--out", new)
                assert old.read_bytes() == new.read_bytes(), name
    print("point bend CLI: set, persist, clear, guarded static/animated GLB; old artifact parity" if baseline else "point bend CLI: set, persist, clear, guarded static/animated GLB")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("candidate", type=Path)
    a.add_argument("--baseline", type=Path)
    options = a.parse_args()
    check(options.candidate.resolve(), options.baseline.resolve() if options.baseline else None)
