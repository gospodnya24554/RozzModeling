#!/usr/bin/env python3
"""Exercise the explicit stock Walk/Run GLB restore through actual CLIs."""
import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess

from reference_scene_png import inspect_png
from verify_stock_top_textured import Glb

ACTOR = "adult_manikin"
ORIGIN = [0.3125, -0.0, 0.1875]
MATERIAL = {"base_color": [0.75, 0.5, 0.25], "roughness": 0.375, "metallic": 0.125}


def invoke(binary, *args):
    return subprocess.run([binary, *map(str, args)], capture_output=True, timeout=45)


def checked(result):
    assert result.returncode == 0 and not result.stderr, (result.args, result.stderr.decode())
    report = json.loads(result.stdout)
    assert report["ok"] is True, report
    return report


JOINTS = 163
VERTICES = 13_380
KEYS = {"walk": 70, "run": 47}
DURATION = {"walk": 1.14, "run": 0.76}
TRACKS = [(1, "translation"), *[(j, "rotation") for j in (1, 3, 5, 7, 23, 25, 27, 44, 51, 53, 77, 79, 104)]]
EDGE = 7380.21533203125
NEXT_EDGE = 7380.2158203125
LOWEST = struct.unpack("<f", b"\x01\0\0\0")[0]


def canonical_json(path, value):
    path.write_text(json.dumps(value, separators=(",", ":"), allow_nan=False), encoding="utf-8")


def f32(n):
    return struct.unpack("<f", struct.pack("<f", n))[0]


def bits(values):
    return b"".join(struct.pack("<f", v) for v in values)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def actor_of(doc):
    return next(o for o in doc["objects"] if o["id"] == ACTOR)


def export(issued, out, clip, *source, fps=60):
    return checked(invoke(issued, "export-animation", *source, "--actor", ACTOR,
                          "--clip", clip, "--fps", fps, "--out", out))


def fixtures(issued, root):
    base = checked(invoke(issued, "inspect", "--preset", "human"))["scene"]
    base["objects"] = [actor_of(base)]
    variants = [
        ("ordinary", "walk", None, None),
        ("ordinary-run", "run", None, None),
        ("authored", "run", ORIGIN, MATERIAL),
        ("smallest-and-signed", "walk", [-0.0, 0.0, -0.0],
         {"base_color": [-0.0, 1.0, LOWEST], "roughness": 0.04, "metallic": -0.0}),
        ("native-precision-edge", "walk", [EDGE, -EDGE, EDGE],
         {"base_color": [1.0, 0.0, 0.5], "roughness": 0.625, "metallic": 0.5}),
    ]
    generated = {}
    for key, clip, origin, material in variants:
        doc = deepcopy(base)
        opts = ("--preset", "human")
        if origin is not None:
            actor_of(doc)["position"], actor_of(doc)["material"] = origin, material
            seed = root / f"{key} source.scene.json"
            canonical_json(seed, doc)
            opts = ("--scene", seed)
        out = root / f"{key}.glb"
        reply = export(issued, out, clip, *opts)
        assert (reply["joints"], reply["keys"], reply["clip"]) == (JOINTS, KEYS[clip], clip.title())
        generated[key] = (clip, out, doc)
    far = deepcopy(generated["native-precision-edge"][2])
    actor_of(far)["position"][0] = NEXT_EDGE
    failed = root / "native next float.scene.json"
    canonical_json(failed, far)
    unmade = root / "native next float.glb"
    result = invoke(issued, "export-animation", "--scene", failed, "--actor", ACTOR,
                    "--clip", "walk", "--fps", 60, "--out", unmade)
    assert result.returncode and not result.stdout and not unmade.exists()
    assert json.loads(result.stderr)["error"]["code"] == "insufficient_precision", result.stderr
    return generated, base


def decoded(glb, index, shape, component, count, target=None):
    _, record, payload = glb.accessor(index, shape, (component,), count, target)
    return list(record.iter_unpack(payload)), payload


def add(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def rotate(q, vector):
    x, y, z, w = q
    xyz = (x, y, z)
    u = cross(xyz, vector)
    v = cross(xyz, u)
    return tuple(p + 2. * (w * a + b) for p, a, b in zip(vector, u, v, strict=True))


def qmul(q, r):
    ax, ay, az, aw = q
    bx, by, bz, bw = r
    vx, vy, vz = cross((ax, ay, az), (bx, by, bz))
    return (aw * bx + bw * ax + vx, aw * by + bw * ay + vy, aw * bz + bw * az + vz,
            aw * bw - ax * bx - ay * by - az * bz)


def pose_world(nodes, parents, tracks, key, origin):
    world = {}
    identity = (0., 0., 0., 1.)
    for n in range(1, JOINTS + 1):
        p = tracks[(n, "translation")][key] if (n, "translation") in tracks else nodes[n]["translation"]
        q = tracks[(n, "rotation")][key] if (n, "rotation") in tracks else nodes[n]["rotation"]
        base_p, base_q = world[parents[n]] if n in parents else (origin, identity)
        world[n] = (add(base_p, rotate(base_q, p)), qmul(base_q, q))
    return world


def sample_pose(positions, weights, joints, inv, world):
    points = []
    for i in range(0, VERTICES, 149):
        p = positions[i]
        sums = [0., 0., 0.]
        for joint, w in zip(joints[i], weights[i], strict=True):
            if w == 0.:
                continue
            t, q = world[joint + 1]
            for k, x in enumerate(add(t, rotate(q, add(p, inv[joint][12:15])))):
                sums[k] += w * x
        assert all(math.isfinite(x) for x in sums)
        points.append(tuple(sums))
    return points


def maximum_pose_delta(a, b):
    return max(abs(x - y) for p, q in zip(a, b, strict=True) for x, y in zip(p, q, strict=True))


def analyze(source, clip, actor):
    asset = Glb(source)
    doc = asset.doc
    assert doc["asset"] == {"version": "2.0", "generator": "RozzModeling"}
    assert len(doc["skins"]) == len(doc["animations"]) == len(doc["meshes"]) == len(doc["materials"]) == 1
    assert not doc.get("images") and not doc.get("textures")
    nodes = doc["nodes"]
    assert nodes[0] == {"mesh": 0, "skin": 0, "name": "Character"}
    assert len(set(n["name"] for n in nodes[1:JOINTS+1])) == JOINTS
    moved = any(v != 0 for v in actor["position"])
    origin = actor["position"] if moved else [0.] * 3
    root = JOINTS + 1 if moved else 1
    assert len(nodes) == JOINTS + 1 + moved
    if moved:
        place = nodes[root]
        assert place["children"] == [1] and place["rotation"] == [0.,0.,0.,1.]
        assert bits(place["translation"]) == bits(origin)
    assert doc["scene"] == 0 and doc["scenes"] == [{"nodes": [0, root]}]
    skin = doc["skins"][0]
    assert skin["skeleton"] == root and skin["joints"] == list(range(1, JOINTS + 1))
    parents = {}
    for i, node in enumerate(nodes[1:JOINTS+1], 1):
        assert node["rotation"] == [0.,0.,0.,1.] and all(math.isfinite(x) for x in node["translation"])
        for child in node.get("children", []):
            assert i < child <= JOINTS and child not in parents
            parents[child] = i
    assert set(parents) == set(range(2, JOINTS + 1))
    inverse_binds, inv_bytes = decoded(asset, skin["inverseBindMatrices"], "MAT4", 5126, JOINTS)
    neutral = pose_world(nodes, parents, {}, 0, [0.] * 3)
    for i, mat in enumerate(inverse_binds, 1):
        assert mat[:12] == (1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.,0.) and mat[15] == 1.
        assert max(abs(x) for x in add(mat[12:15], neutral[i][0])) < 2e-6

    primitives = doc["meshes"][0]["primitives"]
    assert len(primitives) == 1
    prim = primitives[0]
    assert prim["mode"] == 4 and prim["material"] == 0 and "targets" not in prim
    pbr = doc["materials"][0]["pbrMetallicRoughness"]
    mat = actor["material"]
    assert bits(pbr["baseColorFactor"]) == bits(mat["base_color"] + [1.])
    assert bits([pbr["roughnessFactor"], pbr["metallicFactor"]]) == bits([mat["roughness"], mat["metallic"]])
    attrs = prim["attributes"]
    assert set(attrs) == {"POSITION", "NORMAL", "JOINTS_0", "WEIGHTS_0"}
    positions, positions_bytes = decoded(asset, attrs["POSITION"], "VEC3", 5126, VERTICES, 34962)
    normals, normal_bytes = decoded(asset, attrs["NORMAL"], "VEC3", 5126, VERTICES, 34962)
    joints, joint_bytes = decoded(asset, attrs["JOINTS_0"], "VEC4", 5123, VERTICES, 34962)
    weights, weight_bytes = decoded(asset, attrs["WEIGHTS_0"], "VEC4", 5126, VERTICES, 34962)
    _, index_bytes = decoded(asset, prim["indices"], "SCALAR", 5123, 80_268, 34963)
    for p, n, j, w in zip(positions, normals, joints, weights, strict=True):
        assert all(math.isfinite(x) for x in p + n + w)
        assert abs(sum(x * x for x in n) - 1.) < 2e-4
        assert min(w) >= 0. and abs(sum(w) - 1.) < 2e-7
        assert all((slot < JOINTS if fraction > 0 else slot == 0) for slot, fraction in zip(j, w, strict=True))
        active = [slot for slot, fraction in zip(j, w, strict=True) if fraction > 0.]
        assert len(active) == len(set(active))
    maxima = []
    for a, b, c in struct.iter_unpack("<3H", index_bytes):
        assert max(a, b, c) < VERTICES and len({a,b,c}) == 3
        pa, pb, pc = positions[a], positions[b], positions[c]
        assert max(map(abs, cross(tuple(y-x for x,y in zip(pa,pb)), tuple(z-x for x,z in zip(pa,pc))))) > 0.
        maxima.append(max(a,b,c))
    assert max(maxima) == VERTICES - 1

    animation = doc["animations"][0]
    assert animation["name"] == clip.title()
    samplers, channels = animation["samplers"], animation["channels"]
    assert len(samplers) == len(channels) == len(TRACKS)
    time_id = samplers[0]["input"]
    count = KEYS[clip]
    stamp_data, _ = decoded(asset, time_id, "SCALAR", 5126, count)
    stamps = [r[0] for r in stamp_data]
    length = f32(DURATION[clip])
    expected = [f32(length * f32(i / (count - 1))) for i in range(count - 1)] + [length]
    assert bits(stamps) == bits(expected)
    tracks = {}
    for i, (channel, sampler, (node, path)) in enumerate(zip(channels, samplers, TRACKS, strict=True)):
        assert channel == {"sampler": i, "target": {"node": node, "path": path}}
        assert sampler["interpolation"] == "LINEAR" and sampler["input"] == time_id
        rows, _ = decoded(asset, sampler["output"], "VEC4" if path == "rotation" else "VEC3", 5126, count)
        assert all(math.isfinite(q) for row in rows for q in row)
        if path == "rotation":
            assert max(abs(sum(x*x for x in row)-1.) for row in rows) < 3e-6
            assert all(sum(x*y for x,y in zip(a,b)) >= -1e-7 for a,b in zip(rows, rows[1:]))
        tracks[(node, path)] = rows

    samples = [0, count // 4, count // 2, count - 1]
    poses = [sample_pose(positions, weights, joints, inverse_binds, pose_world(nodes, parents, tracks, key, origin))
             for key in samples]
    assert maximum_pose_delta(poses[0], poses[1]) > 0.03
    assert maximum_pose_delta(poses[0], poses[2]) > 0.03
    assert maximum_pose_delta(poses[0], poses[-1]) < 1e-5
    return asset, [stamps[i] for i in samples], {
        "joints": JOINTS, "vertex_rows": VERTICES, "triangles": 26_756, "keys": count,
        "tracks": len(TRACKS), "body": [digest(b) for b in (positions_bytes, normal_bytes, joint_bytes, weight_bytes, index_bytes, inv_bytes)],
        "independent_skinned_points_per_key": len(poses[0]), "sha256": asset.digest,
    }


def comparable_views(issued, engine, root, name, clip, old_doc, new_doc, times):
    # Specifying both view and clip explicitly proves playback of regenerated
    # stock motion, not restoration of the input project's camera/timeline.
    a, b = deepcopy(old_doc), deepcopy(new_doc)
    for d in (a, b):
        d["camera"], d["light"] = deepcopy(old_doc["camera"]), deepcopy(old_doc["light"])
        if name == "authored":
            for axis in ("eye", "target"):
                d["camera"][axis] = add(d["camera"][axis], ORIGIN)
    seeds = [root / f"{name} camera control {x}.json" for x in ("old", "new")]
    for path, doc in zip(seeds, (a, b), strict=True):
        canonical_json(path, doc)
    widths = (161, 121)
    digests = []
    for i, time in enumerate(times):
        shots = []
        for bin_path, scene, label in [(issued, seeds[0], "old"), (engine, seeds[1], "new")]:
            out = root / f"{name} {label} {i}.png"
            checked(invoke(bin_path, "render", "--scene", scene, "--actor", ACTOR, "--clip", clip,
                           "--time", repr(time), "--backend", "cpu", "--width", widths[0], "--height", widths[1], "--out", out))
            info = inspect_png(out, *widths)
            assert info["nonuniform"], info
            shots.append((out.read_bytes(), info["pixel_sha256"]))
        assert shots[0] == shots[1], (name, i, time)
        digests.append(shots[1][1])
    assert len(set(digests)) >= 3, digests
    return digests


def positive(engine, issued, root, inputs):
    outcomes = {}
    body = None
    for name, (clip, source, original_doc) in inputs.items():
        before = source.read_bytes()
        _, keys, proof = analyze(source, clip, actor_of(original_doc))
        if body is None:
            body = proof["body"]
        assert proof["body"] == body, (name, proof)
        out = root / f"{name} restored.scene.json"
        assert not out.exists()
        receipt = checked(invoke(engine, "import-stock-animation", "--asset", source, "--out", out))
        assert receipt["command"] == "import-stock-animation" and receipt["clip"] == clip.title(), receipt
        assert receipt["scope"] == "canonical_stock_human" and receipt["actor"] == ACTOR, receipt
        assert receipt["key_count"] == KEYS[clip] and receipt["joints"] == JOINTS, receipt
        assert receipt["matches_stock_60_profile"] is True and receipt["sampled_tracks_saved"] is False, receipt
        assert "fps" not in receipt and receipt["output_bytes"] == out.stat().st_size, receipt
        doc = json.loads(out.read_bytes())
        assert len(doc["objects"]) == 1 and not doc.get("images") and not doc.get("stock_athletic_top"), doc
        actor, prior = doc["objects"][0], actor_of(original_doc)
        assert actor["id"] == ACTOR and actor["geometry"]["kind"] == "human", actor
        geometry, geometry_before = actor["geometry"], prior["geometry"]
        assert set(geometry) == set(geometry_before)
        for field in ("height", "build", "shoulder_width", "age"):
            assert bits([geometry[field]]) == bits([geometry_before[field]]), (actor, prior)
        assert geometry["kind"] == "human"
        origin = prior["position"] if any(prior["position"]) else [0.] * 3
        assert bits(actor["position"]) == bits(origin), (actor, prior)
        for field in ("eye", "target"):
            seed_camera = original_doc["camera"][field]
            framed = [f32(f32(value) + f32(offset)) for value, offset in zip(seed_camera, origin, strict=True)]
            assert bits(doc["camera"][field]) == bits(framed), (name, field, doc["camera"], framed)
        assert bits([doc["camera"]["fov_y_deg"]]) == bits([original_doc["camera"]["fov_y_deg"]])
        for field in ("direction", "color"):
            assert bits(doc["light"][field]) == bits(original_doc["light"][field])
        assert bits([doc["light"]["intensity"]]) == bits([original_doc["light"]["intensity"]])
        for key in ("roughness", "metallic"):
            assert bits([actor["material"][key]]) == bits([prior["material"][key]]), (actor, prior)
        assert bits(actor["material"]["base_color"]) == bits(prior["material"]["base_color"])
        assert not any(key in doc for key in ("clip", "fps", "timeline", "animations")), doc
        for label, exporter in [("candidate", engine), ("issued", issued)]:
            recopied = root / f"{name} reexport {label}.glb"
            export(exporter, recopied, clip, "--scene", out)
            assert recopied.read_bytes() == before, (name, label)
        if name in ("ordinary", "authored"):
            proof["native_png_pixels_sha256"] = comparable_views(issued, engine, root, name, clip, original_doc, doc, keys)
        assert source.read_bytes() == before
        outcomes[name] = proof
    return outcomes


def rewrite_glb(source, doc=None, binary=None, json_length=None):
    previous = source.read_bytes()
    end = 20 + struct.unpack_from("<I", previous, 12)[0]
    if binary is None:
        binary = previous[end+8:]
    if doc is None:
        text = previous[20:end]
    else:
        text = json.dumps(doc, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    if json_length is not None:
        assert len(text) <= json_length and json_length % 4 == 0
        text += b" " * (json_length - len(text))
    else:
        text += b" " * (-len(text) % 4)
    assert len(binary) % 4 == 0
    return (struct.pack("<4sIII4s", b"glTF", 2, 28 + len(text) + len(binary), len(text), b"JSON")
            + text + struct.pack("<I4s", len(binary), b"BIN\0") + binary)


def change_element(glb, index, row, overrides):
    spec = glb.doc["accessors"][index]
    view = glb.doc["bufferViews"][spec["bufferView"]]
    component = {5123: "H", 5126: "f"}[spec["componentType"]]
    count = {"SCALAR":1,"VEC3":3,"VEC4":4,"MAT4":16}[spec["type"]]
    width = struct.calcsize("<" + component)
    stride = view.get("byteStride", width * count)
    offset = view.get("byteOffset", 0) + spec.get("byteOffset", 0) + row * stride
    assert 0 <= row < spec["count"] and all(0 <= i < count for i in overrides)
    orig = glb.path.read_bytes()
    body_start = 28 + struct.unpack_from("<I", orig, 12)[0]
    result = bytearray(orig)
    for i, adjust in overrides.items():
        at = body_start + offset + i * width
        old, = struct.unpack_from("<" + component, orig, at)
        struct.pack_into("<" + component, result, at, adjust(old))
    assert result != orig and len(result) == len(orig)
    return bytes(result)


def binary_mutations(source):
    glb = Glb(source)
    doc = glb.doc
    prim = doc["meshes"][0]["primitives"][0]
    attrs = prim["attributes"]
    anim = doc["animations"][0]
    trans = anim["samplers"][0]["output"]
    assert anim["channels"][0]["target"]["path"] == "translation"
    rotating = anim["samplers"][1]["output"]
    assert anim["channels"][1]["target"]["path"] == "rotation"
    weights, _ = decoded(glb, attrs["WEIGHTS_0"], "VEC4", 5126, VERTICES, 34962)
    slot, values = next((i, w) for i,w in enumerate(weights) if sum(1 for v in w if v > .02) >= 2)
    a, b = [i for i, v in enumerate(values) if v > .02][:2]
    joint_rows, _ = decoded(glb, attrs["JOINTS_0"], "VEC4", 5123, VERTICES, 34962)
    other = next(j for j in range(JOINTS) if j not in joint_rows[slot])
    table = [
        ("translated key", change_element(glb, trans, 7, {0: lambda x: x + .001})),
        # Same exact quaternion orientation with a different authored sign is
        # outside this byte-canonical import; it is not silently normalized.
        ("rotated key sign", change_element(glb, rotating, 8, {i: lambda x: -x for i in range(4)})),
        ("bind matrix", change_element(glb, doc["skins"][0]["inverseBindMatrices"], 10, {12: lambda x: x + .001})),
        ("noncanonical weights", change_element(glb, attrs["WEIGHTS_0"], slot, {a: lambda x: x + .015625, b: lambda x: x - .015625})),
        ("different active joint", change_element(glb, attrs["JOINTS_0"], slot, {a: lambda _: other})),
        ("edited mesh", change_element(glb, attrs["POSITION"], 151, {0: lambda x: x + .00025})),
    ]
    return table


def refusal(result, code, path=None):
    assert result.returncode != 0 and not result.stdout, (result.args, result.stdout, result.stderr)
    doc = json.loads(result.stderr)
    assert doc["ok"] is False and doc["error"]["code"] == code, (result.args, doc)
    if path:
        assert doc["error"]["path"] == path, (result.args, doc)
    return doc["error"]


def negatives(issued, engine, root, inputs, base):
    ordinary = inputs["ordinary"][1]
    authored = inputs["authored"][1]
    edge = inputs["native-precision-edge"][1]
    held = root / "prior.scene.json"
    sentinel = b"user-owned prior data, never replace"
    held.write_bytes(sentinel)
    absent = root / "untouched.scene.json"
    original = ordinary.read_bytes()
    reject = lambda path, out=absent: invoke(engine, "import-stock-animation", "--asset", path, "--out", out)
    reject_cases = []
    for label, blob in binary_mutations(ordinary):
        reject_cases.append((label, blob, "unsupported_stock_animation"))
    doc = deepcopy(Glb(ordinary).doc)
    doc["nodes"][42]["name"] += "-edited"
    reject_cases.append(("renamed bone", rewrite_glb(ordinary, doc), "unsupported_stock_animation"))
    doc = deepcopy(Glb(ordinary).doc)
    doc["animations"][0]["name"] = "Run"
    reject_cases.append(("matching label wrong tracks", rewrite_glb(ordinary, doc), "unsupported_stock_animation"))
    doc = deepcopy(Glb(ordinary).doc)
    doc["asset"]["extras"] = {"opaque_note":"valid JSON, not the canonical archive"}
    reject_cases.append(("extra metadata", rewrite_glb(ordinary, doc), "unsupported_stock_animation"))
    doc = deepcopy(Glb(ordinary).doc)
    doc["buffers"][0]["uri"] = "must-not-be-opened.bin"
    reject_cases.append(("external buffer", rewrite_glb(ordinary, doc), "unsupported_stock_animation"))
    doc = deepcopy(Glb(edge).doc)
    doc["nodes"][-1]["translation"][0] = NEXT_EDGE
    reject_cases.append(("native precision past edge", rewrite_glb(edge, doc), "insufficient_precision"))
    bad_json = bytearray(original)
    bad_json[20] = ord("[")
    reject_cases += [
        ("bad magic", b"NOPE" + original[4:], "invalid_stock_glb"),
        ("tail truncated", original[:-1], "invalid_stock_glb"),
        ("invalid JSON", bytes(bad_json), "invalid_stock_glb"),
        ("exact JSON byte cap", rewrite_glb(ordinary, json_length=64*1024), "unsupported_stock_animation"),
        ("past JSON byte cap", rewrite_glb(ordinary, json_length=64*1024+4), "invalid_stock_glb"),
    ]
    for label, size, code in [("exact asset cap", 1024**2, "invalid_stock_glb"),
                              ("past asset cap", 1024**2+1, "input_too_large")]:
        reject_cases.append((label, original + bytes(size-len(original)), code))

    materialized = {}
    for label, blob, code in reject_cases:
        path = root / f"refusal {label}.glb"
        path.write_bytes(blob)
        info = refusal(reject(path), code, "--asset" if code == "input_too_large" else None)
        assert path.read_bytes() == blob and not absent.exists()
        assert held.read_bytes() == sentinel and ordinary.read_bytes() == original
        materialized[label] = info["code"]

    alternative = [
        ("alternate rate", "walk", 30, ("--preset", "human")),
        ("different clip", "wave", 60, ("--preset", "human")),
    ]
    changed = deepcopy(base)
    actor_of(changed)["geometry"]["height"] = 1.8
    morph = root / "non-stock shape.scene.json"
    canonical_json(morph, changed)
    alternative.append(("different shape", "walk", 60, ("--scene", morph)))
    bare_source = root / "original bare.scene.json"
    canonical_json(bare_source, base)
    alternative.append(("stock garment", "walk", 60, ("--scene", bare_source, "--stock-athletic-top")))
    for label, clip, fps, options in alternative:
        old = root / f"real {label}.glb"
        export(issued, old, clip, *options, fps=fps)
        blob = old.read_bytes()
        materialized[label] = refusal(reject(old), "unsupported_stock_animation")["code"]
        assert not absent.exists() and old.read_bytes() == blob

    # Regular/static import is deliberately a separate path. Compare its
    # exact old error for animated GLB and its actual output for a static GLB.
    legacy_codes = []
    for path in (ordinary, authored):
        a, b = [refusal(invoke(binpath, "import", "--asset", path, "--out", absent),
                        "unsupported_glb") for binpath in (issued, engine)]
        assert a == b and not absent.exists()
        legacy_codes.append(a["code"])
    static = root / "ordinary static.glb"
    checked(invoke(issued, "export", "--preset", "studio", "--out", static))
    materialized["static into animation route"] = refusal(reject(static), "unsupported_stock_animation")["code"]
    legacy_outputs = []
    for binpath, label in ((issued, "old"), (engine, "new")):
        restored = root / f"{label} static restore.json"
        checked(invoke(binpath, "import", "--asset", static, "--out", restored))
        legacy_outputs.append(restored.read_bytes())
    assert legacy_outputs[0] == legacy_outputs[1]

    # The existing stock shirt command/export remain independent of this
    # bare-only import. Generate and export the same embedded PNG on both.
    repo = Path(__file__).resolve().parents[1]
    textured = []
    embedded = []
    for binpath, label in ((issued, "old"), (engine, "new")):
        project = root / f"{label} painted stock.scene.json"
        checked(invoke(binpath, "stock-top-texture", "--scene", repo / "examples/human-stock-top.scene.json",
                       "--png", repo / "examples/stock-top-detail-256.png", "--out", project))
        embedded.append(project.read_bytes())
        glb = root / f"{label} painted stock.glb"
        export(binpath, glb, "walk", "--scene", project, "--stock-top-textured")
        textured.append(glb.read_bytes())
        assert len(Glb(glb).doc["meshes"][0]["primitives"]) == 2
        materialized[f"{label} textured"] = refusal(reject(glb), "unsupported_stock_animation")["code"]
    assert textured[0] == textured[1] and embedded[0] == embedded[1]
    wrong_suffix = root / "must be explicit.scene.json.tmp"
    refusal(reject(ordinary, wrong_suffix), "usage", "--out")
    assert not wrong_suffix.exists()

    alias = root / "symbolic alias.scene.json"
    alias.symlink_to(ordinary.name)
    linked = root / "hard alias.scene.json"
    linked.hardlink_to(held)
    for dest in (held, alias, linked):
        refusal(reject(ordinary, dest), "output_conflict")
        assert ordinary.read_bytes() == original and held.read_bytes() == sentinel
        assert linked.samefile(held) and alias.readlink() == Path(ordinary.name)
    alias.unlink()
    linked.unlink()
    external = root / "linked asset.glb"
    external.symlink_to(ordinary.name)
    refusal(reject(external), "input_file_type")
    external.unlink()
    assert not absent.exists()
    assert not list(root.glob(".rozz-*.tmp"))
    assert ordinary.read_bytes() == original
    assert held.read_bytes() == sentinel
    return {"refusals": materialized, "legacy_animated_codes": legacy_codes,
            "legacy_static_equal_sha256": digest(legacy_outputs[0]),
            "legacy_textured_equal_sha256": digest(textured[0])}


def path(value):
    return Path(value).resolve(strict=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=path)
    parser.add_argument("--issued", type=path, required=True, help="pinned R107 exporter")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir()
    inputs, base = fixtures(args.issued, root)
    outcomes = positive(args.engine, args.issued, root, inputs)
    controls = negatives(args.issued, args.engine, root, inputs, base)
    print(json.dumps({"restored": outcomes, "controls": controls, "public_cli_depth": None}, sort_keys=True))


if __name__ == "__main__":
    main()
