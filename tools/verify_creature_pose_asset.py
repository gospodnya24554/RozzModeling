#!/usr/bin/env python3
"""Independent authored-key/f64 skin and real CLI GLB/static-editor-data parity."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from verify_creature_idle import Bind
import verify_procedural_creatures as model


ROOT = Path(__file__).resolve().parents[1]
ISSUED = "c75df10f5163d442235137ac7f793381a362a37c1ceb9e2b4f6c439ed26c391d"
CASES = (
    ("runner-idle-key", "dune_runner", 48291, "Idle", 0.875, (-0.237, .113, .194), True),
    ("runner-walk-end", "dune_runner", 48291, "Walk", 1.24, (.169, -.039, .287), True),
    ("stalker-idle-offgrid", "ridge_stalker", 81537, "Idle", 1.37, (.111, .071, -.221), False),
    ("stalker-walk-key", "ridge_stalker", 81537, "Walk", 0.6176470518112183, (-.103, .134, .201), True),
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mesh_words(p, n, faces):
    return {
        label: model.sha(np.asarray(array, dtype=dtype).tobytes())
        for label, array, dtype in (("P", p, "<f4"), ("N", n, "<f4"), ("I", faces, "<u4"))
    }


def material_words(m):
    return model.sha(np.asarray([
        *m["baseColorFactor"], m["roughnessFactor"], m["metallicFactor"],
    ], dtype="<f4").tobytes())


def get_cases(work):
    for name, family, seed, clip, seconds, origin, authored in CASES:
        recipe = model.params(family, seed)
        solo = model.scene(recipe, position=origin)
        saved = copy.deepcopy(solo)
        other = model.scene(model.params("ridge_stalker" if family == "dune_runner"
                                         else "dune_runner", 1),
                            position=(2.0, .13, -1.03), ground=True)
        other["objects"][0]["id"] = "untouched-other-creature"
        person = json.loads((ROOT / "examples/human.scene.json").read_bytes())["objects"][0]
        saved["objects"] = [other["objects"][1], person, saved["objects"][0], other["objects"][0]]
        yield name, recipe, clip, seconds, origin, authored, solo, saved


def independent_sample(rig, seconds, recipe, clip, authored, origin):
    anim, = rig.doc["animations"]
    assert anim["name"] == clip
    if not authored:
        assert clip == "Idle"
        pose, _ = rig.ideal(recipe, float(np.float32(seconds)))
    else:
        lookup = {id_: i for i, id_ in enumerate(rig.native_ids)}
        tracks, grid = {}, None
        for channel in anim["channels"]:
            sampler = anim["samplers"][channel["sampler"]]
            assert sampler["interpolation"] == "LINEAR"
            times = rig.ac(sampler["input"]).ravel()
            if grid is None:
                grid = times
            else:
                assert times.tobytes() == grid.tobytes()
            target = channel["target"]
            key = lookup[target["node"]], target["path"]
            assert key not in tracks
            tracks[key] = rig.ac(sampler["output"]).astype("f8")
        index, = np.flatnonzero(grid == np.float32(seconds))
        pose = rig.actual(tracks, index)
    p, n = rig.skin(pose)
    placement, = [node for node in rig.doc["nodes"] if node.get("name") == "Character placement"]
    world_origin = np.asarray(placement["translation"], dtype="<f4")
    assert world_origin.tobytes() == np.asarray(origin, dtype="<f4").tobytes()
    return p + world_origin.astype("f8"), n


def legacy(exe, work):
    result = {}
    for name, src in [
        ("reference-human", ROOT / "examples/human.scene.json"),
        ("reference-amberback", ROOT / "examples/amberback.scene.json"),
    ]:
        out = work / (name + "-static.glb")
        model.run(exe, "export", "--scene", src, "--out", out)
        result[name] = sha(out)
        if name == "reference-human":
            for clip in ("Idle", "Walk", "Run", "Wave", "Jaw"):
                out = work / (f"{name}-{clip}.glb")
                model.run(exe, "export-animation", "--scene", src, "--clip", clip,
                          "--fps", 24, "--out", out)
                result["human-" + clip] = sha(out)
    return result


def red(exe, work):
    proof = {}
    for name, recipe, clip, seconds, origin, authored, solo, saved in get_cases(work):
        src = model.dump(work / (name + ".json"), saved)
        before = sha(src)
        plain = model.dump(work / (name + "-solo.json"), solo)
        native = work / (name + "-cpu.png")
        rgb = model.png(exe, plain, native, "--actor", "specimen", "--clip", clip,
                        "--time", seconds)
        rest = work / (name + "-rest.png")
        rgb_rest = model.png(exe, plain, rest)
        changed = int((rgb != rgb_rest).any(axis=2).sum())
        assert changed > 85, (name, changed)
        animation = work / (name + "-original.glb")
        model.run(exe, "export-animation", "--scene", plain, "--actor", "specimen",
                  "--clip", clip, "--fps", 24, "--out", animation)
        rig = Bind(animation)
        po, no = independent_sample(rig, seconds, recipe, clip, authored, origin)
        assert np.isfinite(po).all() and np.isfinite(no).all()
        dest = work / (name + "-unsupported.glb")
        fail = model.run(exe, "export", "--scene", src, "--actor", "specimen",
                         "--clip", clip, "--time", seconds, "--out", dest, ok=False)
        assert fail["error"]["code"] == "usage" and fail["error"]["path"] == "--clip"
        assert not dest.exists() and sha(src) == before
        # Freeze the unflagged all-object static path too.
        full = work / (name + "-ordinary.glb")
        model.run(exe, "export", "--scene", src, "--out", full)
        gltf, _ = model.glb(full)
        assert len(gltf["meshes"]) == 4
        proof[name] = {
            "actual_refusal": fail["error"], "source_sha256": before,
            "original_static_full_scene_glb": sha(full), "original_rig_asset_glb": sha(animation),
            "original_actual_native_CPU_PNG": sha(native), "original_actual_native_CPU_RGB": model.sha(rgb.tobytes()),
            "RGB_pixels_changed_vs_ordinary_static_rest": changed,
            "key_oracle": "authored glTF key" if authored else "independent continuous Idle",
            "source_f64_skin_f32_quantized_words": mesh_words(po, no, rig.faces),
        }
    return {"baseline_elf_sha256": sha(exe), "cases": proof, "legacy": legacy(exe, work)}


def checked_static(exe, baseline, work, frozen):
    results = {}
    for name, recipe, clip, seconds, origin, authored, solo, saved in get_cases(work):
        old = frozen["cases"][name]
        src = model.dump(work / (name + ".json"), saved)
        plain = model.dump(work / (name + "-solo.json"), solo)
        destination = work / (name + "-baked.glb")
        stamp = src.stat()
        assert sha(src) == old["source_sha256"]
        args = ["export", "--scene", src, "--actor", "specimen", "--clip", clip, "--time", seconds]
        report = model.run(exe, *args, "--out", destination)
        assert report["command"] == "export" and report["scope"] == "procedural_creature_pose_asset_v1"
        assert report["clip"] == clip and report["actor"] == "specimen"
        assert not report["rig"] and not report["animation"] and report["geometry"]["meshes"] == 1
        assert report["output_bytes"] == destination.stat().st_size
        assert (src.stat().st_ino, src.stat().st_size, src.stat().st_mtime_ns) == (
            stamp.st_ino, stamp.st_size, stamp.st_mtime_ns)
        assert sha(src) == old["source_sha256"]
        again = work / (name + "-again.glb")
        model.run(exe, *args, "--out", again)
        assert sha(again) == sha(destination)
        collision = model.run(exe, *args, "--out", again, ok=False)
        assert collision["error"]["code"] == "output_conflict" and sha(again) == sha(destination)
        ordinary = work / (name + "-generic.glb")
        model.run(exe, "export", "--scene", src, "--out", ordinary)
        assert sha(ordinary) == old["original_static_full_scene_glb"]

        # Parse independently: one authored static triangle primitive, no skin/track/sidecar.
        gltf, ac = model.glb(destination)
        primitive, = gltf["meshes"][0]["primitives"]
        node, = gltf["nodes"]
        assert node["mesh"] == 0 and not set(node) & {"translation", "rotation", "matrix", "scale", "skin"}
        assert len(gltf["meshes"]) == len(gltf["materials"]) == 1
        assert not set(gltf) & {"animations", "skins", "cameras", "textures", "images", "extensions"}
        assert set(primitive["attributes"]) == {"POSITION", "NORMAL"}
        p, n, faces = model.prim(gltf, ac)
        mat = gltf["materials"][0]["pbrMetallicRoughness"]
        expected = solo["objects"][0]["material"]
        assert material_words(mat) == material_words({
            "baseColorFactor": [*expected["base_color"], 1],
            "roughnessFactor": expected["roughness"], "metallicFactor": expected["metallic"],
        })
        assert not gltf["materials"][0].get("doubleSided", False)

        animation = work / (name + "-old-authored.glb")
        model.run(baseline, "export-animation", "--scene", plain, "--actor", "specimen",
                  "--clip", clip, "--fps", 24, "--out", animation)
        assert sha(animation) == old["original_rig_asset_glb"]
        rig = Bind(animation)
        po, no = independent_sample(rig, seconds, recipe, clip, authored, origin)
        assert mesh_words(po, no, rig.faces) == old["source_f64_skin_f32_quantized_words"]
        assert np.array_equal(faces, rig.faces)
        p_error = float(np.max(np.abs(p - po)))
        n_error = float(np.max(np.abs(n - no)))
        assert p_error < 3e-6 and n_error < 3e-5, (name, p_error, n_error)

        # Ordinary CLI import, writable native descriptor, and reopen after original
        # source and selected asset are both removed from the re-opened directory.
        view = model.dump(work / (name + "-empty-camera.json"),
                          {**solo, "objects": []})
        imported = work / (name + "-native-static.json")
        model.run(exe, "import", "--asset", destination, "--scene", view, "--out", imported)
        opened = json.loads(imported.read_bytes())
        obj, = opened["objects"]
        g = obj["geometry"]
        assert g["kind"] == "mesh" and not set(g) & {"skin", "rig", "animations"}
        wp = np.asarray(g["positions"], dtype="<f4") + np.asarray(obj["position"], dtype="<f4")
        assert mesh_words(wp, g["normals"], g["indices"]) == mesh_words(p, n, faces)
        assert obj["material"] == expected
        moved = work / (name + "-source-free")
        moved.mkdir()
        reopened = moved / "scene.json"
        imported.rename(reopened)
        destination.unlink()
        src.unlink()

        png = moved / "image.png"
        rgb = model.png(exe, reopened, png)
        assert sha(png) == old["original_actual_native_CPU_PNG"]
        assert model.sha(rgb.tobytes()) == old["original_actual_native_CPU_RGB"]
        static = moved / "reexport.glb"
        model.run(exe, "export", "--scene", reopened, "--out", static)
        assert sha(static) == sha(again)
        cmd = work / (name + "-edit.json")
        new = [float(x) for x in obj["position"]]
        new[0] += .125
        model.dump(cmd, {"version": 1, "commands": [{"op": "modify_object", "id": obj["id"], "position": new}]})
        edited = moved / "independent-edit.json"
        model.run(exe, "apply", "--scene", reopened, "--commands", cmd, "--out", edited)
        new_obj, = json.loads(edited.read_bytes())["objects"]
        assert new_obj["position"] == new and new_obj["geometry"] == g and new_obj["material"] == expected
        results[name] = {
            "GLB_sha256": sha(again), "native_words": mesh_words(p, n, faces),
            "f64_independent_MAX_P_error_m": p_error,
            "f64_independent_MAX_N_error": n_error,
            "material_f32_words": material_words(mat),
            "source_free_PNG_SHA256": sha(png), "same_native_RGB_and_PNG_as_R138": True,
            "editable_static_scene": True,
        }
    close = legacy(exe, work)
    assert close == frozen["legacy"]
    return {"actual_elf_sha256": sha(exe), "cases": results, "unchanged_legacy": close}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--candidate-sha")
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--frozen-sha")
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    base = args.baseline.resolve()
    assert sha(base) == ISSUED
    with tempfile.TemporaryDirectory(prefix="rozz-pose-asset-", dir=args.receipt.resolve().parent) as tmp:
        if args.candidate is None:
            result = red(base, Path(tmp))
        else:
            assert sha(args.candidate) == args.candidate_sha and sha(args.frozen) == args.frozen_sha
            result = checked_static(args.candidate.resolve(), base, Path(tmp),
                                    json.loads(args.frozen.read_bytes()))
    with args.receipt.open("x") as f:
        json.dump(result, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    print(sha(args.receipt), args.receipt)


if __name__ == "__main__":
    main()
