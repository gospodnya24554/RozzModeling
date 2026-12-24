"""Real native forearm pick and independent held GLB decode for the gated stock leaf."""
import argparse
from hashlib import file_digest
import json
import math
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from verify_nose_patch import cli, glb, mcp

ACTOR = "adult_manikin"
NEW = "demo_forearm_leaf"
PROFILE = "stock_weighted_leaf_v1"
PARENT = "lowerarm02.R"
ACTION = "CustomWeightedLeafPose"
RAY = [-0.432, 1.148, 0.25]
ORIGIN = [1.25, 0.375, -0.625]
R80 = "8804c60fe853a635285f176140920f5f6ff804e5a36861f5aa3e4981122b94c2"


def cmds(*items):
    return {"version": 1, "commands": list(items)}


def add(hit, *, profile=PROFILE, parent=PARENT, radius=0.028, angle=10):
    return {"op": "add_custom_joint", "id": ACTOR, "joint": {
        "id": NEW, "profile": profile, "parent": parent, "axis": "x",
        "triangle_index": hit["triangle_index"], "barycentric": hit["barycentric"],
        "radius_m": radius, "angle_deg": angle,
    }}


def pick(tool, sid, ray):
    return tool("scene_pick_rig_surface", {
        "scene_id": sid, "actor": ACTOR, "origin_local_m": ray, "direction_local": [0, 0, -1],
    })


def pinned(binary):
    with binary.open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == R80


def probe(binary, red=False):
    with mcp(binary) as tool:
        sid = tool("scene_open", {})["scene_id"]
        inspect = {"scene_id": sid, "actor": ACTOR}
        move = {"op": "modify_object", "id": ACTOR, "position": ORIGIN}
        if not red:
            start = tool("scene_apply", {"scene_id": sid, "expected_revision": 0, "batch": cmds(move)})
            assert start["revision"] == 1
        baseline = tool("scene_inspect_rig", inspect)
        picked = pick(tool, sid, RAY)
        h = picked["surface"]["hit"]
        assert h["triangle_index"] == 7217 and h["vertex_indices"] == [3769, 3500, 3517]
        assert picked["surface"]["space"] == "object_local_m"
        assert picked["surface"]["state"] == "unbent_morphed_bind"
        assert picked["revision"] == baseline["revision"]
        validate = lambda op, code=None: tool("scene_validate", {"scene_id": sid, "batch": cmds(op)}, code=code)
        if red:
            err = validate(add(h, parent="head"), "invalid_json")["error"]
            assert "unknown variant `stock_weighted_leaf_v1`" in err["message"], err
            full = validate(add(h), "invalid_json")["error"]
            assert "expected `head`" in full["message"], full
            old = validate(add(h, profile="stock_nose_patch_v1"), "invalid_json")["error"]
            assert "expected `head`" in old["message"], old
            assert tool("scene_inspect_rig", inspect) == baseline
            print("issued R80 RED: forearm ray truly hits 7217; proposed new profile and old non-head are rejected")
            return h
        assert validate(add(h))["geometry_scope"] == "bind_only"
        bad = [
            (add(h, radius=0.012), "custom_joint_support", "radius_m"),
            (add(h, parent="head"), "custom_joint_support", "radius_m"),
            (add(h, parent="upperarm02.R"), "custom_joint_support", "radius_m"),
            (add(h, parent="lowerArm02.R"), "unknown_custom_joint_parent", "parent"),
            (add({**h, "triangle_index": 26756}), "invalid_custom_joint", "triangle_index"),
            (add(h, profile="stock_nose_patch_v1", parent="head", radius=0.018),
             "invalid_custom_joint", "triangle_index"),
        ]
        cheek = pick(tool, sid, [0.05019663, 1.59123516, 0.20])["surface"]["hit"]
        assert cheek["triangle_index"] == 23291
        bad.append((add(cheek, parent="head", radius=0.012), "custom_joint_weight_budget", "radius_m"))
        for op, code, field in bad:
            e = validate(op, code)["error"]
            assert e["path"].endswith("custom_joint." + field), e
            if code == "custom_joint_weight_budget":
                assert "fifth" in e["message"], e
        assert "expected `head`" in validate(add(h, profile="stock_nose_v1"), "invalid_json")["error"]["message"]
        assert tool("scene_inspect_rig", inspect) == baseline
        edit = {"scene_id": sid, "batch": cmds(add(h))}
        tool("scene_apply", {**edit, "expected_revision": 0}, code="revision_conflict")
        saved = tool("scene_apply", {**edit, "expected_revision": picked["revision"]})
        assert saved["revision"] == 2 and saved["geometry_scope"] == "bind_only"
        live = tool("scene_inspect_rig", inspect)
        rig = live["rig"]
        assert rig["joint_count"] == 164 and rig["joints"][163]["parent_index"] == 79
        assert rig["joints"][79]["name"] == PARENT and rig["joints"][163]["name"] == NEW
        assert rig["custom_joint"]["weighted_vertices"] == 24
        tool("scene_preview", {"scene_id": sid, "width": 96, "height": 64}, code="custom_joint_pose_required")
        view = {"scene_id": sid, "actor": ACTOR, "width": 96, "height": 64,
                "custom_joint_pose": {"joint_id": NEW, "expected_revision": 2}}
        tool("scene_preview", {**view, "actor": "studio_ground"}, code="not_human")
        tool("scene_preview", {**view, "custom_joint_pose": {"joint_id": NEW, "expected_revision": 1}},
             code="revision_conflict")
        shown = tool("scene_preview", view)
        assert shown["revision"] == 2 and shown["png_bytes"] > 0 and shown["custom_joint"]["parent_index"] == 79
        assert live == tool("scene_inspect_rig", inspect)
        assert tool("scene_undo", {"scene_id": sid, "expected_revision": 2})["revision"] == 3
        assert tool("scene_inspect_rig", inspect)["rig"] == baseline["rig"]
        assert tool("scene_redo", {"scene_id": sid, "expected_revision": 3})["revision"] == 4
        assert tool("scene_inspect_rig", inspect)["rig"] == rig
        print("MCP: actual ray, explicit revision-gated edit, 24 weighted vertices, all typed negatives and Undo/Redo")
        return h


def fail(cli_bin, path, code, *args):
    path.write_bytes(b"previous file must survive")
    p = subprocess.run([cli_bin, *map(str, args), "--out", path], capture_output=True, timeout=20)
    assert p.returncode == 1 and json.loads(p.stderr)["error"]["code"] == code, p
    assert path.read_bytes() == b"previous file must survive"


def transforms(reference, output, hit, angle, world_path, cpu=None):
    a, ra = glb(reference)
    b, rb = glb(output)
    sa, sb = a["skins"][0], b["skins"][0]
    assert sb["joints"][:163] == sa["joints"] and len(sb["joints"]) == 164
    parent, leaf = sb["joints"][79], sb["joints"][163]
    assert b["nodes"][parent]["name"] == PARENT and b["nodes"][leaf]["name"] == NEW
    assert b["nodes"][parent]["children"] == a["nodes"][parent]["children"] + [leaf]
    assert b["nodes"][sb["skeleton"]]["translation"] == ORIGIN
    for i in sa["joints"]:
        if i != parent:
            assert a["nodes"][i] == b["nodes"][i]
    block0, block1 = ra(sa["inverseBindMatrices"]), rb(sb["inverseBindMatrices"])
    assert block0 == block1[:len(block0)]
    root79 = [-x for x in struct.unpack_from("<16f", block1, 79 * 64)[12:15]]
    p0 = struct.unpack_from("<16f", block1, 163 * 64)[12:15]
    pivot = [-x for x in p0]
    assert math.dist(pivot, hit["anchor_m"]) < 3e-7
    assert math.dist([x + y for x, y in zip(root79, b["nodes"][leaf]["translation"])], pivot) < 3e-7
    a0, b0 = (doc["meshes"][0]["primitives"][0] for doc in (a, b))
    for tag in ("POSITION", "NORMAL"):
        assert ra(a0["attributes"][tag]) == rb(b0["attributes"][tag])
    assert ra(a0["indices"]) == rb(b0["indices"])
    held = b["animations"][0]
    assert held["name"] == ACTION
    s = held["samplers"][0]
    assert struct.unpack("<2f", rb(s["input"])) == (0.0, 1.0)
    if angle:
        assert held["channels"] == [{"sampler": 0, "target": {"node": leaf, "path": "rotation"}}]
        keys = list(struct.iter_unpack("<4f", rb(s["output"])))
        assert len(keys) == 2 and keys[0] == keys[1]
        q0 = keys[0]
    else:
        root = b["nodes"][sb["skeleton"]]["children"][0]
        assert held["channels"] == [{"sampler": 0, "target": {"node": root, "path": "translation"}}]
        keys = list(struct.iter_unpack("<3f", rb(s["output"])))
        assert len(keys) == 2 and keys[0] == keys[1]
        assert math.dist(keys[0], b["nodes"][root]["translation"]) < 1e-7
        q0 = b["nodes"][leaf]["rotation"]
    assert math.dist(q0, [math.sin(math.radians(angle / 2)), 0, 0, math.cos(math.radians(angle / 2))]) < 3e-7
    x, _, _, w = [k / math.hypot(*q0) for k in q0]
    cos, sin = 1.0 - 2.0 * x * x, 2.0 * w * x
    rotate = lambda v: (v[0], cos * v[1] - sin * v[2], sin * v[1] + cos * v[2])
    old = [struct.iter_unpack(fmt, ra(a0["attributes"][tag])) for fmt, tag in
           (("<4H","JOINTS_0"), ("<4f","WEIGHTS_0"))]
    new = [struct.iter_unpack(fmt, rb(b0["attributes"][tag])) for fmt, tag in
           (("<4H","JOINTS_0"), ("<4f","WEIGHTS_0"), ("<3f","POSITION"), ("<3f","NORMAL"))]
    world_doc, rw = glb(world_path)
    mesh = world_doc["meshes"][0]["primitives"][0]
    assert rw(mesh["indices"]) == ra(a0["indices"])
    world_pos, world_normals = (rw(mesh["attributes"][tag]) for tag in ("POSITION", "NORMAL"))
    assert len(world_pos) == len(world_normals) == 13380 * 12
    n, max_weight, exact = 0, 0, 0
    max_position = matched_world_error = active_local_error = bind_basis_gap = 0.0
    for idx, (j0, w0, j1, w1, p, normal) in enumerate(zip(*old, *new, strict=True)):
        q = 0.0
        if 163 in j1:
            d0 = {j: round(w_i * 65535) for j, w_i in zip(j0, w0) if w_i > 0}
            d1 = {j: round(w_i * 65535) for j, w_i in zip(j1, w1) if w_i > 0}
            units = d1.pop(163)
            assert sum(d1.values()) + units == 65535
            d1[79] = d1.get(79, 0) + units
            assert d1 == d0
            q = w1[j1.index(163)] / sum(w1)
            actual_units = round(d0[79] * max(0.0, 1.0 - math.dist(p, pivot)**2 / 0.028**2)**2)
            assert abs(actual_units - units) <= 1, (idx, actual_units, units)
            max_weight = max(max_weight, units)
            n += 1
        else:
            assert j0 == j1 and w0 == w1
        world_p = struct.unpack_from("<3f", world_pos, idx * 12)
        world_n = struct.unpack_from("<3f", world_normals, idx * 12)
        assert math.dist(world_p, [v + at for v, at in zip(p, ORIGIN)]) < 3e-7
        bind_basis_gap = max(bind_basis_gap, math.dist(normal, world_n))
        if cpu is not None:
            c = struct.unpack_from("<6f", cpu, idx * 24)
            d = [v - o for v, o in zip(p, pivot)]
            transformed = [v + at + q * (new - old) for v, at, new, old in zip(p, ORIGIN, rotate(d), d)]
            max_position = max(max_position, math.dist(c[:3], transformed))
            if q == 0.0:
                # World-built static normals are the old CPU baseline. A
                # local bind normal may differ after an f32 world translation.
                assert cpu[24*idx:24*idx+24] == struct.pack("<6f", *world_p, *world_n)
                exact += 1
            else:
                def transport(source):
                    n_new = [a + q * (b - a) for a, b in zip(source, rotate(source))]
                    return [k / math.hypot(*n_new) for k in n_new]
                matched_world_error = max(matched_world_error, math.dist(c[3:], transport(world_n)))
                active_local_error = max(active_local_error, math.dist(c[3:], transport(normal)))
    assert n == 24 and max_weight == 31502
    if cpu is not None:
        assert exact == 13356 and max_position < 3e-7
        assert matched_world_error < 3e-7 and active_local_error < 2e-5
        print(f"{angle:+}° CPU/GLB: position {max_position:.3g} m, active world-basis normals {matched_world_error:.3g},"
              f" active local comparison {active_local_error:.3g}; {exact} outside rows exact")
    elif not angle:
        print(f"0° emitted GLB: neutral transforms, {n} retained donor splits, old world/local bind normal gap {bind_basis_gap:.3g}")



def parent_pose_offline(wave_path, neutral_path, positive_path):
    """Offline composition only: the public mixed-clip route remains refused."""
    wave, wa = glb(wave_path)
    neutral, na = glb(neutral_path)
    positive, pa = glb(positive_path)
    sw, sn, sp = [d["skins"][0] for d in (wave, neutral, positive)]
    assert sn["joints"] == sp["joints"] and sw["joints"] == sn["joints"][:163]
    parent, leaf = sn["joints"][79], sn["joints"][163]
    anim = wave["animations"][0]
    assert anim["name"] == "Wave"

    def transform(q, v):
        x, y, z, w = [k / math.hypot(*q) for k in q]
        return (1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w), v[0],
                2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w), v[1],
                2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y), v[2], 0., 0., 0., 1.)

    def product(a,b):
        return tuple(math.fsum(a[4*r+k]*b[4*k+c] for k in range(4)) for r in range(4) for c in range(4))

    def inv_bind(slot, skin, get):
        column = struct.unpack_from("<16f", get(skin["inverseBindMatrices"]), slot * 64)
        return tuple(column[4*c+r] for r in range(4) for c in range(4))

    time_acc = anim["samplers"][0]["input"]
    times = [a[0] for a in struct.iter_unpack("<f", wa(time_acc))]
    key = len(times)//4
    trans = {i:node["translation"] for i,node in enumerate(wave["nodes"]) if "translation" in node}
    rots = {i:node["rotation"] for i,node in enumerate(wave["nodes"]) if "rotation" in node}
    for channel in anim["channels"]:
        sample = anim["samplers"][channel["sampler"]]
        assert sample["input"] == time_acc
        path, node = channel["target"]["path"], channel["target"]["node"]
        if path == "rotation":
            rots[node] = struct.unpack_from("<4f", wa(sample["output"]), 16*key)
        else:
            assert path == "translation"
            trans[node] = struct.unpack_from("<3f", wa(sample["output"]), 12*key)
    worlds = {}
    identity = (1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.)
    pending = [(sw["skeleton"], identity)]
    while pending:
        node, upstream = pending.pop()
        assert node not in worlds
        local = transform(rots[node], trans[node])
        worlds[node] = product(upstream,local)
        pending.extend((child, worlds[node]) for child in wave["nodes"][node].get("children", ()))
    donor_world = worlds[parent]
    turn = math.degrees(math.acos(max(-1.,min(1.,(sum(donor_world[i] for i in (0,5,10))-1)/2))))
    assert turn > 5., (times[key],turn)
    orig = [product(worlds[j],inv_bind(i,sw,wa)) for i,j in enumerate(sw["joints"])]
    child = neutral["nodes"][leaf]
    step = positive["animations"][0]
    assert step["channels"][0]["target"] == {"node":leaf,"path":"rotation"}
    rotated = struct.unpack_from("<4f", pa(step["samplers"][0]["output"]))
    b0, b1 = [inv_bind(163, s, a) for s,a in ((sn,na),(sp,pa))]
    assert b0 == b1 and child["translation"] == positive["nodes"][leaf]["translation"]
    neutral_m = product(product(donor_world,transform(child["rotation"],child["translation"])),b0)
    signed_m = product(product(donor_world,transform(rotated,child["translation"])),b1)
    wrong_m = product(product(donor_world,transform(child["rotation"],child["translation"])),inv_bind(79,sw,wa))
    matrix_error = max(abs(a-b) for a,b in zip(orig[79],neutral_m))
    assert matrix_error < 3e-7, matrix_error

    attrs = lambda doc: doc["meshes"][0]["primitives"][0]["attributes"]
    wa0,na0,pa0 = [attrs(d) for d in (wave,neutral,positive)]
    for attr in ("JOINTS_0","WEIGHTS_0","POSITION"):
        assert na(na0[attr]) == pa(pa0[attr])
    before = [struct.iter_unpack(fmt,wa(wa0[tag])) for fmt,tag in
              (("<4H","JOINTS_0"),("<4f","WEIGHTS_0"),("<3f","POSITION"))]
    after = [struct.iter_unpack(fmt,na(na0[tag])) for fmt,tag in
             (("<4H","JOINTS_0"),("<4f","WEIGHTS_0"))]

    def blend(js, ws, point, extra=None):
        denom = sum(ws)
        hp = (*point, 1.)
        terms = [(w, extra if j == 163 else orig[j]) for j,w in zip(js,ws) if w > 0.]
        return tuple(math.fsum(w * math.fsum(m[4*r+k]*hp[k] for k in range(4))
                               for w,m in terms)/denom for r in range(3))

    neutral_worst = signed_peak = wrong_peak = 0.0
    unchanged = touched = 0
    for j0, w0, p0, j1, w1 in zip(*before,*after,strict=True):
        old = blend(j0,w0,p0)
        n = blend(j1,w1,p0,neutral_m)
        s = blend(j1,w1,p0,signed_m)
        if 163 not in j1:
            assert old == n == s
            unchanged += 1
        else:
            neutral_worst = max(neutral_worst,math.dist(old,n))
            signed_peak = max(signed_peak,math.dist(n,s))
            wrong_peak = max(wrong_peak,math.dist(old,blend(j1,w1,p0,wrong_m)))
            touched += 1
    assert (unchanged,touched) == (13356,24)
    assert neutral_worst < 3e-7 and 0.0003 < signed_peak < 0.001
    assert wrong_peak > 0.001
    print(f"offline actual Wave key {times[key]:.5g}s, parent {turn:.4g}°: neutral matrix {matrix_error:.3g}; "
          f"skin {neutral_worst:.3g}m, outside {unchanged} exact; signed {signed_peak*1000:.4g}mm, "
          f"wrong inverse bind {wrong_peak*1000:.4g}mm")

def external(binary, hit, baseline, cpu):
    if baseline:
        pinned(baseline)
    with TemporaryDirectory(prefix="rozz-stock-leaf-") as tmp:
        folder = Path(tmp); op = folder / "commands.json"; scene = folder / "scene.json"
        origin = {"op": "modify_object", "id": ACTOR, "position": ORIGIN}
        op.write_text(json.dumps(cmds(origin)), encoding="utf-8")
        plain = folder / "plain.json"; ref = folder / "wave.glb"
        cli(binary, "apply", "--preset", "human", "--commands", op, "--out", plain)
        cli(binary, "export-animation", "--scene", plain, "--clip", "wave", "--out", ref)
        world = folder / "old-world.glb"
        cli(baseline or binary, "export", "--scene", plain, "--out", world)
        if cpu:
            raw = cpu.read_bytes()
            mesh_size = 13380 * 24
            assert len(raw) == 2 * mesh_size
        for i, angle in enumerate((10, -10, 0)):
            op.write_text(json.dumps(cmds(origin, add(hit, angle=angle))), encoding="utf-8")
            cli(binary, "apply", "--preset", "human", "--commands", op, "--out", scene)
            out = folder / f"held{angle}.glb"
            gl = cli(binary, "export-animation", "--scene", scene, "--actor", ACTOR, "--custom-joint-pose", NEW,
                     "--out", out)
            assert gl["clip"] == ACTION and gl["custom_joint"]["parent_index"] == 79
            transforms(ref, out, hit, angle, world, raw[i*mesh_size:(i+1)*mesh_size] if cpu and angle else None)
            fail(binary, folder/"unchanged.glb", "custom_joint_pose_required", "export-animation", "--scene", scene)
            fail(binary, folder/"unchanged.glb", "custom_joint_pose_required", "export", "--scene", scene)
            fail(binary, folder/"unchanged.glb", "usage", "export-animation", "--scene", scene,
                 "--actor", ACTOR, "--custom-joint-pose", NEW, "--clip", "wave")
        parent_pose_offline(ref, folder/"held0.glb", folder/"held10.glb")
        clear = {"op":"clear_custom_joint", "id":ACTOR, "joint_id":NEW}
        op.write_text(json.dumps(cmds(clear)), encoding="utf-8")
        cleared, cleared_wave = folder/"cleared.json", folder/"cleared-wave.glb"
        cli(binary, "apply", "--scene", scene, "--commands", op, "--out", cleared)
        cli(binary, "export-animation", "--scene", cleared, "--clip", "wave", "--out", cleared_wave)
        assert cleared.read_bytes() == plain.read_bytes() and cleared_wave.read_bytes() == ref.read_bytes()
        op.write_text(json.dumps(cmds(add(hit, radius=0.012))), encoding="utf-8")
        fail(binary, folder/"unchanged.json", "custom_joint_support", "apply", "--preset", "human", "--commands", op)
        print("independent emitted GLB: exact bind, old rows, donor-only transfer, parent-relative pivot; signed held channels")
        if baseline:
            legacy = {"triangle_index": 346, "barycentric": [1.0 / 3] * 3}
            new_nose = cli(baseline, "pick-rig-surface", "--preset", "human", "--actor", ACTOR,
                           "--origin", "-.002591429123,1.606847484907,.2", "--direction", "0,0,-1")["surface"]["hit"]
            assert new_nose["triangle_index"] == 347
            for profile, prior, old_parent in (
                ("stock_nose_v1", legacy, "head"),
                ("stock_nose_v1", legacy, {"head": None}),
                ("stock_nose_patch_v1", new_nose, "head"),
            ):
                op.write_text(json.dumps(cmds(add(prior, profile=profile, parent=old_parent, radius=.018))),
                              encoding="utf-8")
                pairs = []
                for i, exe in enumerate((baseline, binary)):
                    s = folder / f"legacy{i}.json"; g = folder / f"legacy{i}.glb"; w = folder / f"walk{i}.glb"
                    cli(exe, "apply", "--preset", "human", "--commands", op, "--out", s)
                    cli(exe, "export-animation", "--scene", s, "--actor", ACTOR, "--custom-joint-pose", NEW, "--out", g)
                    cli(exe, "export-animation", "--preset", "human", "--clip", "walk", "--out", w)
                    pairs.append([p.read_bytes() for p in (s,g,w)])
                assert pairs[0] == pairs[1]
            print("exact issued R80 JSON/GLBs for both nose profiles, legacy head object and stock Walk unchanged")


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("binary", type=Path)
    args.add_argument("--red", action="store_true")
    args.add_argument("--against-r80", type=Path)
    args.add_argument("--cpu-dump", type=Path)
    opt = args.parse_args()
    binary = opt.binary.resolve(strict=True)
    if opt.red:
        pinned(binary)
    h = probe(binary, opt.red)
    if not opt.red:
        external(binary, h, opt.against_r80.resolve(strict=True) if opt.against_r80 else None, opt.cpu_dump)


if __name__ == "__main__":
    main()
