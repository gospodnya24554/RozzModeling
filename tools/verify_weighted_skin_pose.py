#!/usr/bin/env python3
"""Independent external two-weight GLB, scalar oracle and real CLI regressions."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import struct

from verify_external_skin_pose import (
    AXES, Builder, add, bits, compare_fixed_cpu, compose, cross, dot, good,
    native_indices, native_rows, negate, refused, render, run, sha, times,
    world_words, write_glb,
)
from verify_stock_top_textured import Glb

CLIP = "RibbonFlex"
FLAG = "--blend-two-weights"
TIMES = (0., .375, .875)
ROOT_T = ((-.5, .125, .25), (-.25, .25, .125), (-.375, 0., .375))
CHILD_T = ((1., .125, 0.), (1.125, .1875, .125), (.875, .25, -.125))
BIND_TURN = (0., 0., 1., 0.)
SPINS = ((0., 0., 0., 1.), (.5, .5, .5, .5), (-.5, .5, .5, .5))
WEIGHT_ROOT = (1., 1., .875, .75, .625, .375, .25, .125, 0., 0.)
# skin.joints = [child, root], independent of the order of hierarchy traversal.
# Five joined cross sections, not disconnected rigid panels. Their true
# authored plane normal is proportional to (1,2,4), not a skin axis.
POSITIONS = tuple((x, y, .1875 - x/4 - y/2)
                  for x in (-1., -.5, 0., .5, 1.) for y in (-.375, .375))
INDICES = tuple(j for i in range(0, 8, 2) for j in (i, i+2, i+3, i, i+3, i+1))
MATERIAL = {"baseColorFactor": [.15625, .59375, .4375, 1.], "roughnessFactor": .5, "metallicFactor": .1875}


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def unit(v):
    magnitude = math.sqrt(dot(v, v))
    assert magnitude > 1e-10
    return tuple(x/magnitude for x in v)


AUTHORED_NORMAL = tuple(map(f32, unit((1., 2., 4.))))


def child_spin(key, v):
    # Closed-form signed axis permutations, independently of the quaternions
    # serialized to the GLB. The root only translates.
    x, y, z = v
    return ((x, y, z), (z, x, y), (-y, z, -x))[key]


def pose_at(key, *, overrides=None, child_rotation=None, authored_normals=None, divide=True):
    root_bind, child_bind = ROOT_T[0], add(ROOT_T[0], CHILD_T[0])
    root_world, child_world = ROOT_T[key], add(ROOT_T[key], CHILD_T[key])
    rotate_child = child_rotation or (lambda v: child_spin(key, v))
    positions, normals = [], []
    for i, (p, w) in enumerate(zip(POSITIONS, WEIGHT_ROOT, strict=True)):
        w, k = (overrides or {}).get(i, (w, 1. - w))
        world_root = add(add(p, negate(root_bind)), root_world)
        world_child = add(rotate_child(add(p, negate(child_bind))), child_world)
        numerator = add(times(world_root, w), times(world_child, k))
        positions.append(tuple(f32(x/(w+k) if divide else x) for x in numerator))
        n = (authored_normals or {}).get(i, AUTHORED_NORMAL)
        normals.append(tuple(map(f32, unit(add(times(n, w), times(rotate_child(n), k))))))
    return positions, normals


def distinguishing_controls():
    # A tempting wrong implementation is the inverse-transpose of the
    # *blend*, rather than blending each joint's transformed source normal.
    p, n = pose_at(1)
    w = WEIGHT_ROOT[4]
    a, b, c = [add(times(axis, w), times(child_spin(1, axis), 1.-w)) for axis in AXES]
    cofactors = (cross(b, c), cross(c, a), cross(a, b))
    assert dot(a, cofactors[0]) > 0.
    inverse_of_blend = unit(tuple(sum(column[i]*AUTHORED_NORMAL[j] for j, column in enumerate(cofactors))
                                  for i in range(3)))
    inverse_gap = max(abs(a-b) for a,b in zip(inverse_of_blend, n[4], strict=True))
    i, j, k = INDICES[6:9]
    recomputed_face = unit(cross(add(p[j], negate(p[i])), add(p[k], negate(p[i]))))
    geometry_gap = max(abs(a-b) for a,b in zip(recomputed_face, n[k], strict=True))
    assert inverse_gap > .05 and geometry_gap > .05, (inverse_gap, geometry_gap)
    return {"inverse_of_blend_normal_gap": inverse_gap, "recomputed_face_normal_gap": geometry_gap}


def inverse_bind_rows():
    # The frozen child rest rotates 180 degrees about Z. Its inverse
    # orientation has the same diagonal [-1,-1,+1], with a different shift.
    x, y, z = add(ROOT_T[0], CHILD_T[0])
    rx, ry, rz = ROOT_T[0]
    return [
        (-1., 0., 0., 0., 0., -1., 0., 0., 0., 0., 1., 0., x, y, -z, 1.),
        (1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., -rx, -ry, -rz, 1.),
    ]


def fixture(path, key=None, *, one_hot=False, swap_active=False):
    """Emit the weighted source or an independently posed ordinary static GLB."""
    b = Builder()
    doc = {"asset": {"version": "2.0", "generator": "independent bent ribbon oracle"},
           "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "ribbon"}],
           "materials": [{"pbrMetallicRoughness": deepcopy(MATERIAL), "alphaMode": "OPAQUE"}]}
    p, n = (POSITIONS, [AUTHORED_NORMAL]*len(POSITIONS)) if key is None else pose_at(key)
    attrs = {
        "POSITION": b.rows(p, "VEC3", target=34962, bounds=True),
        "NORMAL": b.rows(n, "VEC3", target=34962),
    }
    prim = {"attributes": attrs, "indices": b.rows([(i,) for i in INDICES], "SCALAR", 5123, 34963),
            "mode": 4, "material": 0}
    doc["meshes"] = [{"primitives": [prim]}]
    if key is None:
        joints, weights = [], []
        for i, w in enumerate(WEIGHT_ROOT):
            a, z = (1, 3) if i % 2 else (0, 2)
            if swap_active:
                a, z = z, a
            row_j, row_w = [0]*4, [0.]*4
            if one_hot:
                row_j[a], row_w[a] = (1 if w >= .5 else 0), 1.
            else:
                if w:
                    row_j[a], row_w[a] = 1, w
                if w < 1.:
                    row_j[z], row_w[z] = 0, 1. - w
            joints.append(tuple(row_j))
            weights.append(tuple(row_w))
        attrs["JOINTS_0"] = b.rows(joints, "VEC4", 5121, 34962)
        attrs["WEIGHTS_0"] = b.rows(weights, "VEC4", target=34962)
        doc["nodes"][0]["skin"] = 0
        doc["nodes"] += [
            {"name": "ribbon-root", "translation": ROOT_T[0], "children": [2]},
            {"name": "ribbon-hinge", "translation": CHILD_T[0], "rotation": BIND_TURN},
        ]
        doc["scenes"][0]["nodes"].append(1)
        doc["skins"] = [{"skeleton": 1, "joints": [2, 1], "inverseBindMatrices": b.rows(inverse_bind_rows(), "MAT4")}]
        timeline = b.rows([(v,) for v in TIMES], "SCALAR", bounds=True)
        tracks = [(1, "translation", ROOT_T), (2, "translation", CHILD_T),
                  (2, "rotation", [compose(q, BIND_TURN) for q in SPINS])]
        samplers, channels = [], []
        for node, kind, rows in tracks:
            output = b.rows(rows, "VEC4" if kind == "rotation" else "VEC3")
            channels.append({"sampler": len(samplers), "target": {"node": node, "path": kind}})
            samplers.append({"input": timeline, "output": output, "interpolation": "LINEAR"})
        doc["animations"] = [{"name": CLIP, "channels": channels, "samplers": samplers}]
    b.write(doc, path)


def snapshot(engine, source, key, out, *, blend):
    flags = (FLAG,) if blend else ()
    return run(engine, "import-skeletal-snapshot", "--asset", source, "--key", key, "--out", out, *flags)


def frozen_red(issued, source, room):
    raw = source.read_bytes()
    absent, prior = room / "never.scene.json", room / "prior.scene.json"
    sentinel = b"occupied user destination is unchanged"
    prior.write_bytes(sentinel)
    start = set(room.iterdir())
    default = refused(snapshot(issued, source, 1, absent, blend=False),
                      "unsupported_skeletal_snapshot", "WEIGHTS_0")
    explicit = [refused(snapshot(issued, source, 1, p, blend=True), "usage", "import-skeletal-snapshot")
                for p in (absent, prior)]
    assert source.read_bytes() == raw and prior.read_bytes() == sentinel and not absent.exists()
    assert set(room.iterdir()) == start
    return {"frozen_default_weighted_refusal": default, "frozen_explicit_red": explicit, "no_writes": True}


def exact_snapshot_rows(path, expected):
    doc = json.loads(path.read_bytes())
    assert len(doc["objects"]) == 1 and not doc.get("images") and not doc.get("skins") and not doc.get("animations")
    obj = doc["objects"][0]
    assert set(obj) == {"id", "position", "geometry", "material"}
    geo = obj["geometry"]
    p = [add(row, obj["position"]) for row in native_rows(geo["positions"], 3)]
    n = native_rows(geo["normals"], 3)
    assert world_words(p) == world_words(expected[0]), p
    assert world_words(n) == world_words(expected[1]), n
    assert native_indices(geo["indices"]) == list(INDICES) and not geo.get("uv")
    m = obj["material"]
    assert bits(m["base_color"]) == bits(MATERIAL["baseColorFactor"][:3])
    assert bits([m["roughness"], m["metallic"]]) == bits([MATERIAL["roughnessFactor"], MATERIAL["metallicFactor"]])
    return doc


def exact_static_export(path, key):
    glb = Glb(path)
    doc = glb.doc
    prim, = doc["meshes"][0]["primitives"]
    assert not doc.get("skins") and not doc.get("animations") and not doc.get("images")
    assert set(prim["attributes"]) == {"POSITION", "NORMAL"} and prim["mode"] == 4
    for field, want in zip(("POSITION", "NORMAL"), pose_at(key), strict=True):
        _, fmt, raw = glb.accessor(prim["attributes"][field], "VEC3", (5126,), len(POSITIONS), 34962)
        assert world_words(fmt.iter_unpack(raw)) == world_words(want), field
    _, fmt, raw = glb.accessor(prim["indices"], "SCALAR", (5123, 5125), len(INDICES), 34963)
    assert tuple(i for (i,) in fmt.iter_unpack(raw)) == INDICES
    m = doc["materials"][prim["material"]]
    assert m.get("alphaMode", "OPAQUE") == "OPAQUE"
    for field, want in MATERIAL.items():
        got = m["pbrMetallicRoughness"][field]
        assert bits(got if isinstance(want, list) else [got]) == bits(want if isinstance(want, list) else [want])


def check_receipt(report, key, out, blended):
    assert report["command"] == "import-skeletal-snapshot"
    assert report["scope"] == ("static_skeletal_key" if blended is None else "static_skeletal_key_blend_two_weights")
    assert report.get("blended_vertices") == blended
    if blended is None:
        assert "blended_vertices" not in report
    assert report["animation"] == CLIP and report["key"] == key
    assert bits([report["time_seconds"]]) == bits([TIMES[key]])
    assert (report["keys"], report["joints"], report["vertices"], report["triangles"]) == (3, 2, len(POSITIONS), len(INDICES)//3)
    assert report["rig_saved"] is False and report["animation_saved"] is False
    assert Path(report["out"]) == out and report["output_bytes"] == out.stat().st_size


def candidate_positive(issued, engine, root, source, controls):
    room = root / "exact snapshots"
    room.mkdir()
    original = source.read_bytes()
    out, hashes = [], []
    for key, (static, frozen) in enumerate(controls):
        native = room / f"weighted key {key}.scene.json"
        if key == 2:
            # Legal standalone flag at a pair boundary other than the end.
            reply = good(run(engine, "import-skeletal-snapshot", "--asset", source, FLAG,
                             "--key", key, "--out", native))
        else:
            reply = good(snapshot(engine, source, key, native, blend=True))
        check_receipt(reply, key, native, 6)
        model = exact_snapshot_rows(native, pose_at(key))
        assert model["objects"][0]["geometry"]["kind"] == "mesh_compact"
        baseline = exact_snapshot_rows(frozen, pose_at(key))
        assert (model["camera"], model["light"]) == (baseline["camera"], baseline["light"])
        legacy = room / f"legacy static key {key}.scene.json"
        good(run(engine, "import", "--asset", static, "--out", legacy))
        assert legacy.read_bytes() == frozen.read_bytes()
        hashes.append(compare_fixed_cpu(engine, issued, room, key, native, frozen))
        out.append(native)
    assert len(set(hashes)) == len(TIMES), "authored keys must produce three visible poses"

    rigid_source = room / "explicitly one-hot ribbon.glb"
    fixture(rigid_source, one_hot=True)
    rigid = []
    for variant, runner, opt_in in (("issued", issued, False), ("current", engine, False), ("opt-in", engine, True)):
        native = room / f"{variant} one-hot.scene.json"
        reply = good(snapshot(runner, rigid_source, 1, native, blend=opt_in))
        check_receipt(reply, 1, native, 0 if opt_in else None)
        rigid.append((native.read_bytes(), reply))
    assert rigid[0][0] == rigid[1][0] == rigid[2][0]
    assert {k:v for k,v in rigid[0][1].items() if k != "out"} == {k:v for k,v in rigid[1][1].items() if k != "out"}

    relocated = room / "isolated native project"
    relocated.mkdir()
    isolated = relocated / "weighted snapshot.scene.json"
    archived_source = room / "removed external source.glb"
    out[1].rename(isolated)
    source.rename(archived_source)
    try:
        assert set(relocated.iterdir()) == {isolated} and not source.exists()
        proof_png = room / "relocated snapshot.png"
        reference_png = room / "relocated reference.png"
        reopened = render(engine, isolated, proof_png)
        assert render(issued, controls[1][1], reference_png) == reopened
        assert proof_png.read_bytes() == reference_png.read_bytes()
        reexport = room / "relocated ordinary static mesh.glb"
        good(run(engine, "export", "--scene", isolated, "--out", reexport))
        exact_static_export(reexport, 1)
    finally:
        archived_source.rename(source)
    assert source.read_bytes() == original
    return {"pixels_sha256_by_key": hashes, "relocated_native_pixels_sha256": reopened,
            "exact_one_hot_default_bytes_and_receipt": True, "exact_opt_in_one_hot_native": True}


def float_word(word):
    return struct.unpack("<f", struct.pack("<I", word))[0]


def weighted_edge_cases(engine, source, root):
    room = root / "bounded weighted controls"
    room.mkdir()
    original = source.read_bytes()
    model = Glb(source)
    doc = model.doc
    prim = doc["meshes"][0]["primitives"][0]
    attrs = prim["attributes"]
    weight, joint, normal = attrs["WEIGHTS_0"], attrs["JOINTS_0"], attrs["NORMAL"]
    rotation = doc["animations"][0]["samplers"][2]["output"]
    invalid, unsupported = "invalid_skeletal_glb", "unsupported_skeletal_snapshot"
    absent, prior, mutated = (room / n for n in ("never.scene.json", "prior.scene.json", "perturbed ribbon.glb"))
    sentinel = b"occupied, never truncate"
    prior.write_bytes(sentinel)

    def lanes(blob, i, row, edits):
        accessor = doc["accessors"][i]
        view = doc["bufferViews"][accessor["bufferView"]]
        fmt = struct.Struct({5121: "<B", 5126: "<f"}[accessor["componentType"]])
        cols = {"VEC3": 3, "VEC4": 4}[accessor["type"]]
        start = 28 + struct.unpack_from("<I", blob, 12)[0] + view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        data = bytearray(blob)
        assert 0 <= row < accessor["count"]
        for col, value in edits:
            assert 0 <= col < cols
            fmt.pack_into(data, start + (row*cols + col)*fmt.size, value)
        return bytes(data)

    # Above +4e-7 but below the f32 midpoint: an erroneous f32 tolerance
    # would round it down to +3.5762786865234375e-7 and accept.
    inside = (float_word(0x3E000002), float_word(0x3F600006))
    outside = (float_word(0x3E000003), inside[1])
    assert 0. < sum(inside)-1. < 4e-7 < sum(outside)-1. < 4.172325134277344e-7
    assert f32(sum(outside))-1. < 4e-7
    blob_inside = lanes(original, weight, 4, ((0, inside[0]), (2, inside[1])))
    blob_outside = lanes(original, weight, 4, ((0, outside[0]), (2, outside[1])))

    measured = room / "near-unit sum.glb"
    cooked = room / "renormalized visible point.scene.json"
    measured.write_bytes(blob_inside)
    reply = good(snapshot(engine, measured, 1, cooked, blend=True))
    check_receipt(reply, 1, cooked, 6)
    expected = pose_at(1, overrides={4: inside})
    # Explicitly rule out omitting the homogeneous w divide; this scene's
    # coordinates cross an f32 rounding boundary when no division is used.
    no_divide = pose_at(1, overrides={4: inside}, divide=False)[0][4]
    assert bits(expected[0][4]) != bits(no_divide)
    exact_snapshot_rows(cooked, expected)
    assert measured.read_bytes() == blob_inside

    # Child local -identity combined with its authored 180 degree bind
    # makes the child skin transform rotate +X to -X, unlike the identity root.
    # This seam has no normal fallback: keep geometry and every other N valid.
    opposed = lanes(original, rotation, 1, ((0, 0.), (1, 0.), (2, 0.), (3, -1.)))
    opposed = lanes(opposed, normal, 4, ((0, 1.), (1, 0.), (2, 0.)))
    exact_zero = lanes(opposed, weight, 4, ((0, .5), (2, .5)))
    near_zero = lanes(opposed, weight, 4, ((0, .5 + 2**-15), (2, .5 - 2**-15)))
    near_legal = lanes(opposed, weight, 4, ((0, .5 + 2**-14), (2, .5 - 2**-14)))
    assert 2**-14 < 1e-4 < 2**-13
    legal_source = room / "opposed but above relative normal floor.glb"
    legal_scene = room / "normal floor positive.scene.json"
    legal_source.write_bytes(near_legal)
    check_receipt(good(snapshot(engine, legal_source, 1, legal_scene, blend=True)), 1, legal_scene, 6)
    reference = pose_at(1, overrides={4: (.5 + 2**-14, .5 - 2**-14)},
                        child_rotation=lambda v: (-v[0], -v[1], v[2]),
                        authored_normals={4: (1., 0., 0.)})
    assert reference[1][4] == (1., 0., 0.)
    exact_snapshot_rows(legal_scene, reference)

    # Joint/palette-lane order is not the blend direction. Negative zero
    # remains an inactive weight, not a third influence.
    swapped = room / "same active influences in opposite lanes.glb"
    fixture(swapped, swap_active=True)
    alternate = room / "permuted blend exact.scene.json"
    check_receipt(good(snapshot(engine, swapped, 1, alternate, blend=True)), 1, alternate, 6)
    ordinary = room / "unmodified weighted control.scene.json"
    good(snapshot(engine, source, 1, ordinary, blend=True))
    assert ordinary.read_bytes() == alternate.read_bytes()
    zero_weight = room / "negative-zero inactive lane.glb"
    zero_weight.write_bytes(lanes(original, weight, 4, ((1, -0.0),)))
    assert zero_weight.read_bytes() != original
    zero_model = room / "negative-zero same scene.scene.json"
    good(snapshot(engine, zero_weight, 1, zero_model, blend=True))
    assert zero_model.read_bytes() == ordinary.read_bytes()

    cases = [
        ("raw f64 sum above tolerance", blob_outside, unsupported, "WEIGHTS_0"),
        ("opposed transformed normals cancel", exact_zero, invalid, "NORMAL"),
        ("relative transformed normal below floor", near_zero, invalid, "NORMAL"),
        ("duplicate active palette index", lanes(original, joint, 4, ((2, 1),)), unsupported, "WEIGHTS_0"),
        ("three positively weighted lanes", lanes(original, weight, 4, ((0, .25), (1, .25), (2, .5))), unsupported, "WEIGHTS_0"),
        ("all four weights zero", lanes(original, weight, 4, ((0, 0.), (2, 0.))), unsupported, "WEIGHTS_0"),
        ("negative finite influence", lanes(original, weight, 4, ((1, -.125),)), unsupported, "WEIGHTS_0"),
        ("nonfinite influence in late row", lanes(original, weight, 9, ((0, float("nan")),)), unsupported, "WEIGHTS_0"),
        ("infinite influence", lanes(original, weight, 4, ((0, float("inf")),)), unsupported, "WEIGHTS_0"),
        ("weight above one", lanes(original, weight, 4, ((0, 1.125),)), unsupported, "WEIGHTS_0"),
        ("single influence must equal one exactly", lanes(original, weight, 0, ((0, float_word(0x3F7FFFFF)),)),
         unsupported, "WEIGHTS_0"),
        ("zero-weight lane still needs legal palette id", lanes(original, joint, 4, ((1, 2),)), invalid, "JOINTS_0"),
    ]
    recorded = {}
    permanent = set(room.iterdir())
    for label, blob, code, path in cases:
        assert blob != original, label
        mutated.write_bytes(blob)
        recorded[label] = refused(snapshot(engine, mutated, 1, absent, blend=True), code, path)["code"]
        assert mutated.read_bytes() == blob and prior.read_bytes() == sentinel and not absent.exists()
        assert set(room.iterdir()) == permanent | {mutated}, label
    refused(snapshot(engine, source, 1, absent, blend=False), unsupported, "WEIGHTS_0")
    refused(snapshot(engine, source, 1, prior, blend=True), "output_conflict")
    alias = room / "linked destination.scene.json"
    alias.symlink_to(source)
    refused(snapshot(engine, source, 1, alias, blend=True), "output_conflict")
    assert alias.is_symlink() and alias.readlink() == source
    refused(run(engine, "import-skeletal-snapshot", FLAG, "--asset", source, "--key", "1", "--out", absent, FLAG),
            "usage")
    assert source.read_bytes() == original and prior.read_bytes() == sentinel and not absent.exists()
    return {"typed_refusals": recorded, "relative_floor_above_accepts": True,
            "near_unit_sum_delta": sum(inside)-1., "default_weighted_refusal": True,
            "opposite_lane_order_and_inactive_negative_zero_exact": True,
            "all_occupied_or_failed_destinations_untouched": True}


def main():
    if not __debug__:
        raise SystemExit("run this oracle without python -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, help="candidate; omit for frozen red only")
    parser.add_argument("--issued", type=Path, required=True, help="frozen R113")
    parser.add_argument("--work", type=Path, required=True, help="new directory for generated witnesses")
    args = parser.parse_args()
    args.work.mkdir()
    room = args.work.resolve()
    source = room / "external weighted ribbon.glb"
    fixture(source)
    controls, static_sha = [], []
    for key in range(len(TIMES)):
        static, native = room / f"hand posed key {key}.glb", room / f"frozen static key {key}.scene.json"
        fixture(static, key)
        receipt = good(run(args.issued.resolve(), "import", "--asset", static, "--out", native))
        assert receipt["import"]["vertices"] == len(POSITIONS) and receipt["import"]["triangles"] == len(INDICES)//3
        controls.append((static, native))
        static_sha.append(sha(static.read_bytes()))
    assert len(set(static_sha)) == len(TIMES)
    receipt = frozen_red(args.issued.resolve(), source, room)
    if args.engine is not None:
        receipt["candidate"] = candidate_positive(args.issued.resolve(), args.engine.resolve(), room, source, controls)
        receipt["guards"] = weighted_edge_cases(args.engine.resolve(), source, room)
    print(json.dumps({"external_bytes": source.stat().st_size, "external_sha256": sha(source.read_bytes()),
                      "joints": 2, "keys": TIMES, "vertices": len(POSITIONS), "triangles": len(INDICES)//3,
                      "static_key_glb_sha256": static_sha, **distinguishing_controls(), **receipt}, sort_keys=True))


if __name__ == "__main__":
    main()
