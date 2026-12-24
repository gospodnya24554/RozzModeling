#!/usr/bin/env python3
"""Independent authored GLB and reference skinning for a small jointed assembly.

Fixtures use three rigid, visibly distinct mesh panels, three external joints,
nonidentity rigid inverse binds and common exact LINEAR animation keys. The
first stage runs the issued ordinary import, not an engine mock.
"""
import argparse
import base64
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess

from reference_scene_png import inspect_png
from verify_stock_top_textured import Glb

if not __debug__:
    raise RuntimeError("run without Python optimization")

CLIP = "LinkageSweep"
SHAPE = "jointed-assembly"
JOINT_ORDER = [3, 1, 2]  # GLB skin columns deliberately not in hierarchy order.
DEFAULT_ROOT = (0.25, 0.125, -0.0625)
IDENTITY = (0., 0., 0., 1.)
BIND = {
    1: (DEFAULT_ROOT, IDENTITY),
    2: ((0.625, 0.25, 0.125), (0., 0., 1., 0.)),
    3: ((0.375, -0.25, 0.25), (0., 1., 0., 0.)),
}
TIMES = (0., 0.375, 0.875)
TRACKS = {
    (1, "translation"): (DEFAULT_ROOT, (0.5, 0.3125, -0.125), (0.375, -0.125, 0.1875)),
    (2, "rotation"): (BIND[2][1], (0.5, 0.5, 0.5, 0.5), (-0.5, -0.5, 0.5, 0.5)),
    (3, "translation"): (BIND[3][0], (0.5, -0.125, 0.375), (0.25, -0.4375, 0.125)),
    (3, "rotation"): (BIND[3][1], (0.5, -0.5, 0.5, 0.5), (-0.5, 0.5, 0.5, 0.5)),
}
PANEL_MESH = [
    (-0.875, -0.3125, 0.1875), (-0.1875, -0.375, 0.1875), (-0.0625, 0.125, 0.1875), (-0.75, 0.25, 0.1875),
    (0.625, 0.0625, 0.375), (1.3125, 0.1875, 0.375), (1.1875, 0.6875, 0.375), (0.5625, 0.5625, 0.375),
    (0.125, 0.8125, 0.625), (0.625, 0.875, 0.625), (0.5625, 1.375, 0.625), (0.0625, 1.25, 0.625),
]
FACE_INDICES = tuple(k + i for k in (0, 4, 8) for i in (0, 1, 2, 0, 2, 3))
MATERIAL = {"baseColorFactor": [0.1875, 0.625, 0.375, 1.], "roughnessFactor": 0.5625, "metallicFactor": 0.125}
AXES = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))


def run(binary, *args):
    return subprocess.run([binary, *map(str, args)], capture_output=True, timeout=45)


def good(result):
    assert result.returncode == 0 and not result.stderr, (result.args, result.stderr.decode())
    msg = json.loads(result.stdout)
    assert msg["ok"] is True, msg
    return msg


def refused(result, code, path=None):
    assert result.returncode != 0 and not result.stdout, (result.args, result.stdout, result.stderr)
    doc = json.loads(result.stderr)
    assert doc["ok"] is False and doc["error"]["code"] == code, (result.args, doc)
    if path is not None:
        assert doc["error"]["path"] == path, (result.args, doc)
    return doc["error"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def add(a, b):
    return tuple(x+y for x, y in zip(a, b, strict=True))


def negate(a):
    return tuple(-x for x in a)


def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def times(a, scale):
    return tuple(x*scale for x in a)


def rotate(q, v):
    axis, w = q[:3], q[3]
    c = cross(axis, v)
    return add(v, times(add(times(c, w), cross(axis, c)), 2.))


def compose(q, r):
    # Independent Hamilton product: applying r locally, then q globally.
    xyz = add(add(times(q[:3], r[3]), times(r[:3], q[3])), cross(q[:3], r[:3]))
    return xyz + (q[3]*r[3] - dot(q[:3], r[:3]),)


def globals_at(key=None):
    globals_ = {}
    parent_p, parent_q = (0., 0., 0.), IDENTITY
    for node, (p, q) in BIND.items():
        if key is not None:
            p = TRACKS[(node, "translation")][key] if (node, "translation") in TRACKS else p
            q = TRACKS[(node, "rotation")][key] if (node, "rotation") in TRACKS else q
        parent_p, parent_q = add(parent_p, rotate(parent_q, p)), compose(parent_q, q)
        assert dot(parent_q, parent_q) == 1.
        globals_[node] = (parent_p, parent_q)
    return globals_


def inverse_bind_rows(order=JOINT_ORDER):
    bind = globals_at()
    result = []
    for node in order:
        p, q = bind[node]
        inverse_q = negate(q[:3]) + (q[3],)
        shift = rotate(inverse_q, negate(p))
        columns = [rotate(inverse_q, basis) + (0.,) for basis in AXES] + [shift + (1.,)]
        result.append(tuple(c for column in columns for c in column))
    assert all(any(value for value in ib[12:15]) for ib in result)
    return result


def affine(matrix, v, w):
    return tuple(sum(matrix[i + 4*j]*x for j, x in enumerate(v + (w,))) for i in range(3))


def mesh_at(key):
    ibs, pose = inverse_bind_rows(), globals_at(key)
    positions, normals = [], []
    for i, bind_point in enumerate(PANEL_MESH):
        joint = i // 4 + 1
        transform = ibs[JOINT_ORDER.index(joint)]
        p, q = pose[joint]
        positions.append(add(p, rotate(q, affine(transform, bind_point, 1.))))
        normals.append(rotate(q, affine(transform, AXES[2], 0.)))
    assert all(dot(n, n) == 1. for n in normals)
    for i, j, k in zip(FACE_INDICES[::3], FACE_INDICES[1::3], FACE_INDICES[2::3], strict=True):
        normal = cross(add(positions[j], negate(positions[i])), add(positions[k], negate(positions[i])))
        assert dot(normal, normals[i]) > 0.01
    if key == 0:
        assert positions == PANEL_MESH and normals == [AXES[2]]*len(PANEL_MESH)
    return positions, normals


class Builder:
    def __init__(self):
        self.binary = bytearray()
        self.views = []
        self.accessors = []

    def store(self, raw, target=None):
        self.binary.extend(bytes(-len(self.binary) % 4))
        view = {"buffer": 0, "byteOffset": len(self.binary), "byteLength": len(raw)}
        if target is not None:
            view["target"] = target
        self.views.append(view)
        self.binary.extend(raw)
        return len(self.views) - 1

    def rows(self, rows, shape, component=5126, target=None, *, bounds=False):
        code = {5126: "f", 5123: "H", 5121: "B"}[component]
        data = b"".join(struct.pack("<" + code*len(row), *row) for row in rows)
        accessor = {"bufferView": self.store(data, target), "componentType": component, "count": len(rows),
                    "type": shape}
        if bounds:
            columns = list(zip(*rows))
            accessor.update(min=[min(c) for c in columns], max=[max(c) for c in columns])
        self.accessors.append(accessor)
        return len(self.accessors) - 1

    def write(self, doc, path):
        self.binary.extend(bytes(-len(self.binary) % 4))
        doc.update(bufferViews=self.views, accessors=self.accessors, buffers=[{"byteLength": len(self.binary)}])
        write_glb(path, doc, self.binary)


def write_glb(path, doc, binary):
    meta = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
    meta += b" " * (-len(meta) % 4)
    raw = (struct.pack("<4sIII4s", b"glTF", 2, 28 + len(meta) + len(binary), len(meta), b"JSON")
           + meta + struct.pack("<I4s", len(binary), b"BIN\0") + binary)
    path.write_bytes(raw)


def fixture(path, *, key=None, joint_order=JOINT_ORDER, one_hot_slot=0, joint_component=5123):
    doc = {"asset": {"version": "2.0", "generator": "independent linkage authoring oracle"},
           "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": SHAPE}],
           "materials": [{"pbrMetallicRoughness": deepcopy(MATERIAL), "alphaMode": "OPAQUE"}]}
    build = Builder()
    positions, normals = (PANEL_MESH, [AXES[2]]*len(PANEL_MESH)) if key is None else mesh_at(key)
    attributes = {
        "POSITION": build.rows(positions, "VEC3", target=34962, bounds=True),
        "NORMAL": build.rows(normals, "VEC3", target=34962),
    }
    index = build.rows([(i,) for i in FACE_INDICES], "SCALAR", 5123, 34963)
    doc["meshes"] = [{"primitives": [{"attributes": attributes, "indices": index, "mode": 4, "material": 0}]}]
    if key is None:
        joints = [tuple(joint_order.index(i // 4 + 1) if slot == one_hot_slot else 0 for slot in range(4))
                  for i in range(len(PANEL_MESH))]
        weight = tuple(1. if slot == one_hot_slot else 0. for slot in range(4))
        attributes["JOINTS_0"] = build.rows(joints, "VEC4", joint_component, 34962)
        attributes["WEIGHTS_0"] = build.rows([weight]*len(PANEL_MESH), "VEC4", target=34962)
        doc["nodes"][0]["skin"] = 0
        doc["scenes"][0]["nodes"].append(1)
        for node, (p, q) in BIND.items():
            joint = {"name": f"external_joint_{node}", "translation": p, "rotation": q}
            if node != 3:
                joint["children"] = [node + 1]
            doc["nodes"].append(joint)
        doc["skins"] = [{"skeleton": 1, "joints": joint_order, "inverseBindMatrices": build.rows(inverse_bind_rows(joint_order), "MAT4")}]
        times = build.rows([(t,) for t in TIMES], "SCALAR", bounds=True)
        samplers, channels = [], []
        for (node, name), values in TRACKS.items():
            channels.append({"sampler": len(samplers), "target": {"node": node, "path": name}})
            samplers.append({"input": times, "output": build.rows(values, "VEC3" if name == "translation" else "VEC4"),
                             "interpolation": "LINEAR"})
        doc["animations"] = [{"name": CLIP, "channels": channels, "samplers": samplers}]
    build.write(doc, path)


def frozen_control(issued, root):
    external = root / "authored linkage.glb"
    fixture(external)
    raw = external.read_bytes()
    frozen_frames = []
    for i in range(len(TIMES)):
        static = root / f"static mathematical key {i}.glb"
        fixture(static, key=i)
        out = root / f"old static key {i}.scene.json"
        report = good(run(issued, "import", "--asset", static, "--out", out))
        assert report["import"]["vertices"] == 12 and report["import"]["triangles"] == 6
        frozen_frames.append((static, out))
    assert len({sha(a.read_bytes()) for a, _ in frozen_frames}) == len(TIMES)
    held, absent = root / "prior.scene.json", root / "never create.scene.json"
    sentinel = b"prior authored output remains untouched on frozen animated input\n"
    held.write_bytes(sentinel)
    rejects = []
    for out in (held, absent):
        rejects.append(refused(run(issued, "import", "--asset", external, "--out", out), "unsupported_glb", "asset"))
        assert raw == external.read_bytes() and held.read_bytes() == sentinel and not absent.exists()
    assert not list(root.glob(".rozz-*.tmp"))
    return external, frozen_frames, {"sha256": sha(raw), "size": len(raw), "joints": len(BIND),
                                      "keys": len(TIMES), "times": TIMES, "prior_and_absent_refused": rejects}


def skeletal_snapshot(engine, source, key, out):
    return run(engine, "import-skeletal-snapshot", "--asset", source, "--key", key, "--out", out)


def explicit_witness(engine, root, source, frozen_red):
    held = root / "prior.scene.json"
    absent = root / "never create.scene.json"
    old = held.read_bytes()
    source_bytes = source.read_bytes()
    if frozen_red:
        replies = [refused(skeletal_snapshot(engine, source, 1, out), "usage", "import-skeletal-snapshot")
                   for out in (held, absent)]
        assert held.read_bytes() == old and not absent.exists() and source.read_bytes() == source_bytes
        assert not list(root.glob(".rozz-*.tmp"))
        return {"actual_explicit_red": replies, "no_files_written": True}

    restored = root / "key one restored.scene.json"
    answer = good(skeletal_snapshot(engine, source, 1, restored))
    assert restored.is_file() and source.read_bytes() == source_bytes
    return {"actual_snapshot": answer}

def bits(items):
    return struct.pack("<" + "f"*len(items), *items)


def world_words(rows):
    # Arithmetic signed zero is not additional spatial data. All nonzero
    # dyadic output components must match bit-for-bit, without an epsilon.
    return b"".join(bits([v if v != 0. else 0. for v in row]) for row in rows)


def native_rows(field, parts):
    if isinstance(field, str):
        raw = base64.b64decode(field, validate=True)
        return list(struct.iter_unpack("<" + "f"*parts, raw))
    return list(map(tuple, field))


def native_indices(field):
    if isinstance(field, str):
        kind, payload = field.split(":")
        return [v for (v,) in struct.iter_unpack({"u16le":"<H", "u32le":"<I"}[kind], base64.b64decode(payload, validate=True))]
    return field


def compare_native(native, key):
    expected_p, expected_n = mesh_at(key)
    assert native["version"] == 1 and len(native["objects"]) == 1
    assert not set(native) & {"animations", "skins", "timeline", "clip", "key", "fps", "stock_athletic_top"}
    assert not native.get("images")
    obj = native["objects"][0]
    assert set(obj) == {"id", "position", "geometry", "material"}, obj.keys()
    g = obj["geometry"]
    p = [add(p, tuple(obj["position"])) for p in native_rows(g["positions"], 3)]
    n = native_rows(g["normals"], 3)
    assert world_words(p) == world_words(expected_p), (key, p, expected_p)
    assert world_words(n) == world_words(expected_n), (key, n, expected_n)
    assert native_indices(g["indices"]) == list(FACE_INDICES) and not g.get("uv")
    material = obj["material"]
    assert bits(material["base_color"]) == bits(MATERIAL["baseColorFactor"][:3])
    assert bits([material["roughness"], material["metallic"]]) == bits(
        [MATERIAL["roughnessFactor"], MATERIAL["metallicFactor"]]
    )
    return {"world_P_f32_sha256": sha(world_words(p)), "world_N_f32_sha256": sha(world_words(n))}


def compare_static_glb(path, key):
    g = Glb(path)
    doc = g.doc
    assert not doc.get("animations") and not doc.get("skins") and not doc.get("images")
    assert len(doc["meshes"]) == len(doc["materials"]) == 1
    prim, = doc["meshes"][0]["primitives"]
    assert prim["mode"] == 4 and prim["material"] == 0
    assert set(prim["attributes"]) == {"POSITION", "NORMAL"}
    for field, expected in zip(("POSITION", "NORMAL"), mesh_at(key), strict=True):
        _, fmt, raw = g.accessor(prim["attributes"][field], "VEC3", (5126,), 12, 34962)
        assert world_words(fmt.iter_unpack(raw)) == world_words(expected), (key, field)
    _, fmt, raw = g.accessor(prim["indices"], "SCALAR", (5123, 5125), len(FACE_INDICES), 34963)
    assert [i for (i,) in fmt.iter_unpack(raw)] == list(FACE_INDICES)
    mat = doc["materials"][0]
    assert mat.get("alphaMode", "OPAQUE") == "OPAQUE"
    pbr = mat["pbrMetallicRoughness"]
    for field in ("roughnessFactor", "metallicFactor"):
        assert bits([pbr[field]]) == bits([MATERIAL[field]])
    assert bits(pbr["baseColorFactor"]) == bits(MATERIAL["baseColorFactor"])


def render(engine, scene, out):
    size = 195, 153
    good(run(engine, "render", "--scene", scene, "--backend", "cpu", "--width", size[0], "--height", size[1],
             "--out", out))
    info = inspect_png(out, *size)
    assert info["nonuniform"], info
    return info["pixel_sha256"]


def json_file(path, doc):
    path.write_text(json.dumps(doc, separators=(",", ":"), allow_nan=False), encoding="utf-8")


def compare_fixed_cpu(engine, issued, root, key, native, control):
    # The source GLB has no meaningful view. Apply the same independent
    # authored camera/light to both full saved projects before comparing.
    camera = {"eye":[2.675, 2.155, 4.25], "target":[0.45,0.42,0.25], "fov_y_deg":40.0}
    light = {"direction":[0.31,0.72,0.52], "color":[0.89,0.96,1.0], "intensity":3.0}
    checks = []
    shots = []
    for label, runner, path in (("candidate", engine, native), ("frozen", issued, control)):
        copy = json.loads(path.read_bytes())
        copy.update(camera=camera, light=light)
        fixed = root / f"{label} visible oracle key {key}.scene.json"
        png = root / f"{label} visible oracle key {key}.png"
        json_file(fixed, copy)
        checks.append(render(runner, fixed, png))
        shots.append(png.read_bytes())
    assert checks[0] == checks[1] and shots[0] == shots[1], key
    return checks[0]


def check_receipt(report, key, destination):
    assert report["command"] == "import-skeletal-snapshot" and report["scope"] == "static_skeletal_key"
    assert report["animation"] == CLIP and report["key"] == key
    assert bits([report["time_seconds"]]) == bits([TIMES[key]])
    assert (report["keys"], report["joints"], report["vertices"], report["triangles"]) == (3, 3, 12, 6)
    assert report["rig_saved"] is False and report["animation_saved"] is False
    assert report["output_bytes"] == destination.stat().st_size
    assert report["out"] == str(destination)


def positive(engine, issued, root, source, controls):
    old_bytes = source.read_bytes()
    reports = {}
    outputs = {}
    cpu_hashes = []
    for key, (static, control) in enumerate(controls):
        candidate = root / f"snapshot author key {key}.scene.json"
        receipt = good(skeletal_snapshot(engine, source, key, candidate))
        check_receipt(receipt, key, candidate)
        raw = candidate.read_bytes()
        doc = json.loads(raw)
        assert doc["objects"][0]["geometry"]["kind"] == "mesh_compact"
        evidence = compare_native(doc, key)
        old_doc = json.loads(control.read_bytes())
        assert evidence == compare_native(old_doc, key)
        assert doc["camera"] == old_doc["camera"] and doc["light"] == old_doc["light"], key
        frozen_new = root / f"unchanged ordinary static import {key}.scene.json"
        good(run(engine, "import", "--asset", static, "--out", frozen_new))
        assert frozen_new.read_bytes() == control.read_bytes()
        evidence["exact_CPU_pixels"] = compare_fixed_cpu(engine, issued, root, key, candidate, control)
        cpu_hashes.append(evidence["exact_CPU_pixels"])
        outputs[key] = candidate
        reports[str(key)] = evidence
    assert len(set(cpu_hashes)) == len(TIMES), "all author keys must create visibly different poses"

    shifted = root / "externally permuted joint columns.glb"
    fixture(shifted, joint_order=[2, 3, 1], one_hot_slot=2, joint_component=5121)
    assert shifted.read_bytes() != old_bytes
    permuted = root / "same pose despite different JOINTS and IBM columns.scene.json"
    good(skeletal_snapshot(engine, shifted, 1, permuted))
    compare_native(json.loads(permuted.read_bytes()), 1)
    assert permuted.read_bytes() == outputs[1].read_bytes()
    reports["columns_permuted_active_weight_slot_two"] = True

    moved = root / "portable only"
    moved.mkdir()
    witness = moved / "only static pose.scene.json"
    outputs[1].rename(witness)
    aside = root / "source moved aside"
    aside.mkdir()
    source.rename(aside / source.name)
    assert (aside / source.name).read_bytes() == old_bytes
    png = root / "relocated raw native camera.png"
    reports["relocated_static_pose_pixel_sha256"] = render(engine, witness, png)
    glb = root / "relocated static pose.glb"
    good(run(engine, "export", "--scene", witness, "--out", glb))
    compare_static_glb(glb, 1)
    assert set(moved.iterdir()) == {witness}
    return reports

def replace_lane(blob, doc, i, row, ch, value):
    out = bytearray(blob)
    accessor = doc["accessors"][i]
    v = doc["bufferViews"][accessor["bufferView"]]
    kind = struct.Struct({5121:"<B", 5123:"<H", 5125:"<I", 5126:"<f"}[accessor["componentType"]])
    columns = {"SCALAR":1, "VEC3":3, "VEC4":4, "MAT4":16}[accessor["type"]]
    assert 0 <= row < accessor["count"] and 0 <= ch < columns
    start = 28 + struct.unpack_from("<I", blob, 12)[0]
    offset = start + v.get("byteOffset", 0) + accessor.get("byteOffset", 0) + (row * columns + ch) * kind.size
    kind.pack_into(out, offset, value)
    assert out != blob
    return bytes(out)


def negatives(engine, issued, root, source, static):
    room = root / "typed refusals"
    room.mkdir()
    raw = source.read_bytes()
    asset = Glb(source)
    doc = asset.doc
    prim = doc["meshes"][0]["primitives"][0]
    attrs = prim["attributes"]
    timeline = doc["animations"][0]["samplers"][0]["input"]
    turns = doc["animations"][0]["samplers"][1]["output"]
    translation_keys = doc["animations"][0]["samplers"][0]["output"]
    bind = doc["skins"][0]["inverseBindMatrices"]
    invalid, unsupported = "invalid_skeletal_glb", "unsupported_skeletal_snapshot"
    absent, prior, changing = (room / n for n in ("never.scene.json", "prior.scene.json", "changed external.glb"))
    sentinel = b"existing output for rejection probes"
    prior.write_bytes(sentinel)

    cases = [
        ("nonaffine inverse bind row", replace_lane(raw, doc, bind, 0, 3, 0.125), invalid, "skins.inverseBindMatrices", 1),
        ("improper inverse bind columns", replace_lane(raw, doc, bind, 1, 0, -1.0), invalid, "skins.inverseBindMatrices", 1),
        ("nonfinite inverse bind", replace_lane(raw, doc, bind, 2, 12, float("inf")), invalid, "skins.inverseBindMatrices", 0),
        ("duplicate time with valid min/max", replace_lane(raw, doc, timeline, 1, 0, 0.0), invalid, "animations.time", 0),
        ("invalid quaternion even in unused key", replace_lane(raw, doc, turns, 2, 0, 0.0), invalid, "animations.rotation", 0),
        ("finite translated position beyond native bound", replace_lane(raw, doc, translation_keys, 1, 0, 8192.0),
         invalid, "POSITION", 1),
        ("active JOINTS id out of palette", replace_lane(raw, doc, attrs["JOINTS_0"], 0, 0, 3), invalid, "JOINTS_0", 1),
        ("unused JOINTS id still outside palette", replace_lane(raw, doc, attrs["JOINTS_0"], 0, 3, 3), invalid, "JOINTS_0", 1),
        ("nonfinite weight", replace_lane(raw, doc, attrs["WEIGHTS_0"], 0, 1, float("nan")), unsupported, "WEIGHTS_0", 1),
        ("smooth blend outside rigid profile", replace_lane(
            replace_lane(raw, doc, attrs["WEIGHTS_0"], 0, 0, .75), doc, attrs["WEIGHTS_0"], 0, 1, .25),
         unsupported, "WEIGHTS_0", 1),
        ("out of range vertex index", replace_lane(raw, doc, prim["indices"], 0, 0, 12), invalid, "indices", 1),
        ("nonunit authored normal", replace_lane(raw, doc, attrs["NORMAL"], 0, 2, 2.0), invalid, "mesh attributes", 1),
        ("truncated envelope", raw[:-1], invalid, "header", 1),
        ("asset cap exceeded", raw + bytes(4 * 1024 * 1024 + 1 - len(raw)), "input_too_large", "--asset", 1),
    ]
    njson = struct.unpack_from("<I", raw, 12)[0]
    meta = raw[20:20+njson]
    binchunk = raw[20+njson:]
    too_long = 128 * 1024 + 4
    oversized = (struct.pack("<4sIII4s", b"glTF", 2, 20 + too_long + len(binchunk), too_long, b"JSON")
                 + meta + b" "*(too_long-len(meta)) + binchunk)
    cases.append(("JSON cap exceeded", oversized, invalid, "chunks", 1))

    def metadata(label, mutate, code, path):
        changed_doc = deepcopy(doc)
        mutate(changed_doc)
        write_glb(changing, changed_doc, bytes(asset.bin))
        cases.append((label, changing.read_bytes(), code, path, 1))

    metadata("unclaimed external BIN URI", lambda d: d["buffers"][0].update(uri="never-open-local.bin"), invalid, "JSON")
    metadata("nonneutral node scale", lambda d: d["nodes"][2].update(scale=[1., 1.125, 1.]), unsupported, "nodes.scale")
    metadata("matrix node outside TRS profile", lambda d: d["nodes"][0].update(matrix=list(inverse_bind_rows()[1])), invalid, "JSON")
    metadata("skinned mesh root moved", lambda d: d["nodes"][0].update(translation=[0.125, 0., 0.]), unsupported, "nodes.mesh")
    metadata("joint cycle through root", lambda d: d["nodes"][3].update(children=[1]), invalid, "nodes.children")
    metadata("duplicate skin joint", lambda d: d["skins"][0]["joints"].__setitem__(1, 3), invalid, "skins.joints")
    metadata("non-joint animation target", lambda d: d["animations"][0]["channels"][0]["target"].update(node=0), invalid, "animations.target")
    metadata("duplicate joint/channel pair", lambda d: d["animations"][0]["channels"][3].update(
        target=deepcopy(d["animations"][0]["channels"][1]["target"])), invalid, "animations.channels")
    metadata("STEP interpolation", lambda d: d["animations"][0]["samplers"][0].update(interpolation="STEP"), unsupported, "animations.samplers")
    metadata("SCALE animation channel", lambda d: d["animations"][0]["channels"][0]["target"].update(path="scale"), unsupported, "animations.target")
    metadata("independent animation times accessor", lambda d: d["animations"][0]["samplers"][1].update(input=attrs["NORMAL"]),
             unsupported, "animations.samplers")
    metadata("missing authored normal", lambda d: d["meshes"][0]["primitives"][0]["attributes"].pop("NORMAL"), invalid, "JSON")
    metadata("UV semantics outside initial profile", lambda d: d["meshes"][0]["primitives"][0]["attributes"].update(TEXCOORD_0=0),
             invalid, "JSON")
    metadata("normal map URI metadata", lambda d: d.update(images=[{"uri":"not-local.png"}]), invalid, "JSON")
    metadata("nonopaque material", lambda d: d["materials"][0].update(alphaMode="BLEND"), unsupported, "materials")
    metadata("scalar alpha not one", lambda d: d["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"].__setitem__(3, 0.5),
             unsupported, "materials")

    recorded = {}
    for label, blob, code, path, key in cases:
        assert blob != raw
        changing.write_bytes(blob)
        recorded[label] = refused(skeletal_snapshot(engine, changing, key, absent), code, path)["code"]
        assert changing.read_bytes() == blob and source.read_bytes() == raw
        assert prior.read_bytes() == sentinel and not absent.exists()
        assert set(room.iterdir()) == {prior, changing}

    recorded["key three missing; index is zero based"] = refused(
        skeletal_snapshot(engine, source, 3, absent), "skeletal_snapshot_key", "--key")["code"]
    recorded["new output must be absent"] = refused(
        skeletal_snapshot(engine, source, 1, prior), "output_conflict")["code"]
    symlink = room / "occupied linked.scene.json"
    symlink.symlink_to(source)
    hardlink = room / "occupied hardlink.scene.json"
    hardlink.hardlink_to(prior)
    for alias in (symlink, hardlink):
        recorded[alias.name] = refused(skeletal_snapshot(engine, source, 1, alias), "output_conflict")["code"]
    assert symlink.is_symlink() and symlink.readlink() == source
    assert hardlink.read_bytes() == prior.read_bytes() == sentinel
    linked_input = room / "symlink input.glb"
    linked_input.symlink_to(source)
    recorded["symlink input"] = refused(skeletal_snapshot(engine, linked_input, 1, absent), "input_file_type", "--asset")["code"]
    plain_out = room / "wrong suffix.json"
    recorded["explicit output suffix"] = refused(skeletal_snapshot(engine, source, 1, plain_out), "usage", "--out")["code"]
    assert not plain_out.exists() and not absent.exists() and source.read_bytes() == raw

    old, new = [refused(run(binary, "import", "--asset", source, "--out", absent), "unsupported_glb", "asset")
                for binary in (issued, engine)]
    assert old == new and not absent.exists()
    assert static.is_file()  # Positive comparisons still use real old static import.

    # A different (still proper-rigid) authored inverse bind really changes
    # native P. This rules out regenerating inverse binds from default nodes.
    calibrated = room / "same rig with proper authored bind offset.glb"
    row = JOINT_ORDER.index(1)
    original_ibm_x = inverse_bind_rows()[row][12]
    calibrated.write_bytes(replace_lane(raw, doc, bind, row, 12, original_ibm_x + 0.125))
    restored = room / "rigid bind offset restored.scene.json"
    good(skeletal_snapshot(engine, calibrated, 1, restored))
    cooked = json.loads(restored.read_bytes())["objects"][0]
    got = [add(p, tuple(cooked["position"])) for p in native_rows(cooked["geometry"]["positions"], 3)]
    before, normals = mesh_at(1)
    known = [add(p, (0.125, 0., 0.)) if i < 4 else p for i, p in enumerate(before)]
    assert world_words(got) == world_words(known) != world_words(before)
    assert world_words(native_rows(cooked["geometry"]["normals"], 3)) == world_words(normals)
    return recorded


def stock_unchanged(engine, issued, root, examples):
    results = {}
    actor = "adult_manikin"
    good(run(issued, "export-animation", "--preset", "human", "--actor", actor, "--clip", "walk",
             "--fps", 60, "--out", root / "frozen bare stock walk.glb"))
    painted_scene = root / "frozen painted stock top.scene.json"
    good(run(issued, "stock-top-texture", "--scene", examples / "human-stock-top.scene.json",
             "--png", examples / "stock-top-pattern-64.png", "--out", painted_scene))
    good(run(issued, "export-animation", "--scene", painted_scene, "--actor", actor, "--clip", "run",
             "--fps", 60, "--stock-top-textured", "--out", root / "frozen painted stock run.glb"))
    for name, clip, flags in (("bare", "walk", ()), ("painted", "run", ("--stock-top-textured",))):
        stock = root / f"frozen {name} stock {clip}.glb"
        before = stock.read_bytes()
        controls = []
        for label, binary in (("frozen", issued), ("candidate", engine)):
            scene = root / f"{label} unchanged {name}.scene.json"
            reexported = root / f"{label} unchanged {name} stock.glb"
            reply = good(run(binary, "import-stock-animation", "--asset", stock, "--out", scene, *flags))
            assert reply["clip"] == clip.title() and reply["joints"] == 163
            export_options = ("--scene", scene, "--actor", actor, "--clip", clip, "--fps", 60, *flags)
            good(run(binary, "export-animation", *export_options, "--out", reexported))
            assert before == reexported.read_bytes()
            controls.append(scene.read_bytes())
        assert controls[0] == controls[1] and stock.read_bytes() == before
        results[name] = sha(before)
    return results

def exact_scalar_metadata(engine, root, source):
    room = root / "exact JSON scalar metadata"
    room.mkdir()
    original = Glb(source)
    raw = source.read_bytes()
    default = deepcopy(original.doc)
    default["animations"][0]["samplers"][0].pop("interpolation")
    omitted, native = room / "omitted interpolation.glb", room / "default linear.scene.json"
    write_glb(omitted, default, bytes(original.bin))
    good(skeletal_snapshot(engine, omitted, 1, native))
    assert native.read_bytes() == (root / "key one restored.scene.json").read_bytes()

    # 0.5000000298023223876953125 is the exact tie between 0x3f000000
    # and 0x3f000001. Python/JSON f64 conversion would lose the tiny
    # excess before f32 parsing; write the authored decimal verbatim.
    midpoint_plus = b"0.50000002980232238769531250000000000001"
    no_padding = json.dumps(default, separators=(",", ":"), allow_nan=False).encode()
    old = b'"baseColorFactor":[0.1875,0.625,0.375,1.0]'
    assert no_padding.count(old) == 1
    meta = no_padding.replace(old, b'"baseColorFactor":[' + midpoint_plus + b',-0,-0.0,1.0]')
    meta += b" " * (-len(meta) % 4)
    binchunk = raw[20 + struct.unpack_from("<I", raw, 12)[0]:]
    edge = room / "one bit above midpoint.glb"
    posed = room / "exact factors.scene.json"
    edge.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, 20 + len(meta) + len(binchunk), len(meta), b"JSON")
                     + meta + binchunk)
    good(skeletal_snapshot(engine, edge, 1, posed))
    authored = json.loads(posed.read_bytes())["objects"][0]["material"]["base_color"]
    expected = (0x3F000001, 0x80000000, 0x80000000)
    assert struct.unpack("<III", bits(authored)) == expected, authored
    emitted = room / "reopened exact factors.glb"
    good(run(engine, "export", "--scene", posed, "--out", emitted))
    factors = Glb(emitted).doc["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"]
    assert struct.unpack("<IIII", bits(factors)) == (*expected, 0x3F800000), factors

    default["animations"][0]["samplers"][0]["interpolation"] = None
    explicit_null = room / "null interpolation.glb"
    absent, prior = room / "never.scene.json", room / "prior.scene.json"
    prior.write_bytes(b"untouched")
    write_glb(explicit_null, default, bytes(original.bin))
    bad = explicit_null.read_bytes()
    refused(skeletal_snapshot(engine, explicit_null, 1, absent), "invalid_skeletal_glb", "JSON")
    refused(skeletal_snapshot(engine, explicit_null, 1, prior), "output_conflict")
    assert not absent.exists() and prior.read_bytes() == b"untouched"
    assert source.read_bytes() == raw and explicit_null.read_bytes() == bad
    assert set(room.iterdir()) == {omitted, native, edge, posed, emitted, explicit_null, prior}
    return {"base_color_f32": [f"{word:08x}" for word in expected],
            "omitted_interpolation_is_linear": True, "null_refused_without_writes": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True, help="candidate, or frozen R112 for explicit red")
    parser.add_argument("--issued", type=Path, required=True, help="frozen R112")
    parser.add_argument("--work", type=Path, required=True, help="new directory for generated witnesses")
    parser.add_argument("--frozen-red", action="store_true", help="assert actual frozen unknown route only")
    parser.add_argument("--examples", type=Path, default=Path(__file__).resolve().parents[1] / "examples",
                        help="repository examples for unchanged stock commands")
    args = parser.parse_args()
    args.work.mkdir()
    root = args.work.resolve()
    issued, engine = args.issued.resolve(), args.engine.resolve()
    source, controls, report = frozen_control(issued, root)
    report.update(explicit_witness(engine, root, source, args.frozen_red))
    if not args.frozen_red:
        report["typed_refusals"] = negatives(engine, issued, root, source, controls[0][0])
        report["stock_routes_unchanged"] = stock_unchanged(engine, issued, root, args.examples.resolve())
        report["exact_scalar_metadata"] = exact_scalar_metadata(engine, root, source)
        report["exact_static_key_witnesses"] = positive(engine, issued, root, source, controls)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
