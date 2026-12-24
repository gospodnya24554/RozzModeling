#!/usr/bin/env python3
"""Frozen before/after real textured import-append compatibility (not an RSS probe)."""
import argparse
import json
from pathlib import Path

from verify_compact_uv_import import CAP, digest, glb, good, mosaic, render, run

CELLS = 181


def inputs(root):
    dense, trim = root / "authored mapped relief.glb", root / "mapped raised trim.glb"
    glb(dense, mosaic(CELLS+1, CELLS+1))
    panel = mosaic(4, 3, relief=.25)
    panel["POSITION"] = [(x*.32 + .35, y*.31 + .2, z + .80) for x, y, z in panel["POSITION"]]
    # The raw supplied frame remains explicit valid data; use eye-facing
    # normals/tangents for the compact overlay.
    panel["NORMAL"] = [(0., 0., 1.)]*len(panel["POSITION"])
    panel["TANGENT"] = [(1., -0., 0., -1.)]*len(panel["POSITION"])
    glb(trim, panel, normals_map=True)
    bad = root / "truncated textured source.glb"
    bad.write_bytes(trim.read_bytes()[:-1])
    return dense, trim, bad


def failed(engine, source, out, *, base=None):
    args = ("--scene", base) if base is not None else ()
    action = run(engine, "import", *args, "--asset", source, "--out", out)
    assert action.returncode != 0 and not action.stdout, (action.args, action.stdout, action.stderr)
    doc = json.loads(action.stderr)
    assert doc["ok"] is False
    return doc["error"]


def fixed_cpu(engine, native, png):
    # Fresh authored import framing is already checked above. Compare a
    # separately fixed camera looking at both actual opaque front faces.
    view = json.loads(native.read_bytes())
    view["camera"] = {"eye":[2.6,2.1,4.0],"target":[0.,0.,.4],"fov_y_deg":43.0}
    view["light"] = {"direction":[.3,.4,1.],"color":[.87,.94,1.],"intensity":3.0}
    scene = png.with_suffix(".scene.json")
    scene.write_text(json.dumps(view,separators=(",", ":"),allow_nan=False),encoding="utf-8")
    return render(engine, scene, png)["pixel_sha256"]


def one_order(engine, room, base, addition, base_doc, added_doc):
    out = room / "native only" / "merged.scene.json"
    out.parent.mkdir()
    receipt = good(run(engine, "import", "--scene", base, "--asset", addition, "--out", out))
    raw = out.read_bytes()
    joined = json.loads(raw)
    assert len(raw) <= CAP
    assert (joined["camera"], joined["light"]) == (base_doc["camera"], base_doc["light"])
    assert joined["images"] == base_doc["images"] + added_doc["images"]
    first, second = joined["objects"]
    assert first == base_doc["objects"][0]
    expected = dict(added_doc["objects"][0])
    assert expected["id"] == first["id"]
    expected["id"] += "-2"
    for role in ("base_color_texture", "normal_texture", "metallic_roughness_texture"):
        if role in expected:
            expected[role] = dict(expected[role], image=expected[role]["image"]+len(base_doc["images"]))
    assert second == expected
    assert set(out.parent.iterdir()) == {out}
    png, exported = room / "cpu.png", room / "portable.glb"
    pixels = fixed_cpu(engine, out, png)
    good(run(engine, "export", "--scene", out, "--out", exported))
    return {"import": receipt["import"], "bytes": len(raw), "native_sha256": digest(raw),
            "png_sha256": digest(png.read_bytes()), "pixels_sha256": pixels,
            "glb_sha256": digest(exported.read_bytes()), "kinds": [o["geometry"]["kind"] for o in (first, second)],
            "ids": [first["id"], second["id"]]}


def examine(engine, root, files):
    root.mkdir()
    dense, trim, malformed = files
    dense_native, trim_native = root / "dense native.scene.json", root / "trim native.scene.json"
    projects = []
    for source, native in ((dense, dense_native), (trim, trim_native)):
        good(run(engine, "import", "--asset", source, "--out", native))
        projects.append(json.loads(native.read_bytes()))
    heavy, light = projects
    dense_bytes = dense_native.read_bytes()
    trim_bytes = trim_native.read_bytes()
    assert 1_930_000 < len(dense_bytes) < CAP
    assert heavy["objects"][0]["geometry"]["kind"] == "mesh_compact_uv"
    assert light["objects"][0]["geometry"]["kind"] == "mesh"
    for room in (root / "already near cap", root / "new suffix fallback"):
        room.mkdir()
    forward = one_order(engine, root / "already near cap", dense_native, trim, heavy, light)
    reverse = one_order(engine, root / "new suffix fallback", trim_native, dense, light, heavy)
    pure_pixels = fixed_cpu(engine, dense_native, root / "without added trim.png")
    assert forward["pixels_sha256"] != pure_pixels, "added raised trim must affect actual output"
    assert forward["kinds"] == ["mesh_compact_uv", "mesh"]
    assert reverse["kinds"] == ["mesh", "mesh_compact_uv"]

    absent, prior = root / "never.scene.json", root / "prior.scene.json"
    sentinel = b"old destination bytes"
    prior.write_bytes(sentinel)
    errors = {}
    start = set(root.iterdir())
    before = [file.read_bytes() for file in files]
    for label, src, code in (("late compact cap", dense, "budget_exceeded"),
                             ("malformed GLB", malformed, "invalid_glb")):
        errs = [failed(engine, src, out, base=dense_native) for out in (absent, prior)]
        assert errs[0] == errs[1] and errs[0]["code"] == code, errs
        assert not absent.exists() and prior.read_bytes() == sentinel and set(root.iterdir()) == start
        errors[label] = errs[0]
    assert errors["late compact cap"]["path"] == "$"
    alias = failed(engine, trim, dense_native, base=dense_native)
    assert alias["code"] == "output_conflict" and Path(alias["path"]) == dense_native
    errors["exact native input alias"] = dict(alias, path="<original scene>")
    assert dense_native.read_bytes() == dense_bytes and trim_native.read_bytes() == trim_bytes
    assert [file.read_bytes() for file in files] == before
    return {"dense_native_bytes": len(dense_bytes), "dense_native_sha256": digest(dense_bytes),
            "typed_dense_prefix_payload_bytes": (CELLS+1)**2*(12+12+8) + 2*CELLS**2*3*4,
            "source_and_failed_output_unchanged": True, "positive_dense_prefix_append": forward,
            "positive_suffix_fallback": reverse, "typed_failures": errors}


def main():
    if not __debug__:
        raise SystemExit("run this oracle without python -O")
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--issued", type=Path, required=True, help="frozen R114")
    args.add_argument("--engine", type=Path, help="candidate; omit for frozen compatibility snapshot")
    args.add_argument("--work", type=Path, required=True, help="new directory for generated witnesses")
    opts = args.parse_args()
    opts.work.mkdir()
    root = opts.work.resolve()
    files = inputs(root)
    frozen = examine(opts.issued.resolve(), root / "issued", files)
    data = {"frozen": frozen}
    if opts.engine:
        candidate = examine(opts.engine.resolve(), root / "candidate", files)
        # Exact byte equality via independently hashed saved project, actual
        # CPU PNG and true re-export. Diagnostic import reports must also match.
        assert candidate == frozen, (candidate, frozen)
        data["candidate_exact"] = True
    print(json.dumps(data, sort_keys=True))


if __name__ == "__main__":
    main()
