"""Live canonical ray/MCP and GLB checks for the optional three-triangle nose patch."""
import argparse
from contextlib import contextmanager
from hashlib import file_digest
import json
import math
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

ACTOR = "adult_manikin"
JOINT = "close_nose_pose"
PATCH = "stock_nose_patch_v1"
LEGACY = "stock_nose_v1"
ISSUED_R75 = "2a658cd097c99af27a91b9cdfff646779db50433b174b7d857b376ebe7ab9294"
RAYS = (
    (347, [-0.002591429123, 1.606847484907, 0.20], (291, 200, 290), 76),
    (9051, [-0.001286831529, 1.610607345899, 0.20], (164, 200, 201), 67),
)
CHEEK = [0.05019663, 1.59123516, 0.20]
BACK = [-0.002591429123, 1.606847484907, -0.25]


@contextmanager
def mcp(binary):
    with subprocess.Popen(
        [binary, "mcp", "--preset", "human"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    ) as process:
        request_id = 0

        def tool(name, args, code=None):
            nonlocal request_id
            request_id += 1
            request = {"jsonrpc": "2.0", "id": request_id, "method": "tools/call", "params": {
                "name": name, "arguments": args, "_meta": {
                    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                    "io.modelcontextprotocol/clientCapabilities": {},
                },
            }}
            process.stdin.write(json.dumps(request) + "\n")
            process.stdin.flush()
            result = json.loads(process.stdout.readline())
            assert result["id"] == request_id and result["result"]["isError"] == (code is not None), result
            data = result["result"]["structuredContent"]
            if code is not None:
                assert data["error"]["code"] == code, data
                assert all(item["type"] != "image" for item in result["result"]["content"])
            return data

        try:
            yield tool
        finally:
            process.stdin.close()
            assert process.wait(timeout=5) == 0, process.stderr.read()


def pick(tool, scene, origin, actor=ACTOR, code=None, direction=(0, 0, -1)):
    return tool("scene_pick_rig_surface", {
        "scene_id": scene, "actor": actor, "origin_local_m": origin, "direction_local": direction,
    }, code=code)


def batch(hit, *, actor=ACTOR, profile=PATCH, radius=0.018, name=JOINT):
    return {"version": 1, "commands": [{"op": "add_custom_joint", "id": actor, "joint": {
        "id": name, "profile": profile, "parent": "head", "axis": "x", "angle_deg": 10,
        "triangle_index": hit["triangle_index"], "barycentric": hit["barycentric"], "radius_m": radius,
    }}]}


def live(binary, red):
    captured = []
    with mcp(binary) as tool:
        for expected, origin, corners, count in RAYS:
            scene = tool("scene_open", {})["scene_id"]
            inspect = {"scene_id": scene, "actor": ACTOR}
            before = tool("scene_inspect_rig", inspect)
            picked = pick(tool, scene, origin)
            assert picked["revision"] == before["revision"] == 0 and picked["scene_id"] == scene
            surface = picked["surface"]
            assert surface["actor"] == ACTOR and surface["state"] == "unbent_morphed_bind"
            assert surface["space"] == "object_local_m"
            hit = surface["hit"]
            assert hit["triangle_index"] == expected and tuple(hit["vertex_indices"]) == corners, hit
            candidate = {"scene_id": scene, "batch": batch(hit)}
            if red:
                if expected == RAYS[0][0]:
                    assert pick(tool, scene, BACK, direction=(0, 0, 1))["surface"]["hit"]["triangle_index"] == 1435
                error = tool("scene_validate", candidate, code="invalid_json")["error"]
                assert "unknown variant `stock_nose_patch_v1`" in error["message"], error
                assert tool("scene_inspect_rig", inspect) == before
                print(f"issued R75 RED: real ray selects {expected}, new profile rejected with no commit")
                continue
            assert tool("scene_validate", candidate)["geometry_scope"] == "bind_only"
            assert tool("scene_inspect_rig", inspect) == before
            old = tool("scene_validate", {
                "scene_id": scene, "batch": batch(hit, profile=LEGACY),
            }, code="invalid_custom_joint")["error"]
            assert old["path"].endswith("custom_joint.triangle_index"), old
            if expected == RAYS[0][0]:
                cheek = pick(tool, scene, CHEEK)["surface"]["hit"]
                # Same projected point as the first nose ray from behind:
                # a picker that filters to the patch first would pass through the skull.
                rear = pick(tool, scene, BACK, direction=(0, 0, 1))["surface"]["hit"]
                assert rear["triangle_index"] == 1435 and cheek["triangle_index"] == 23291
                for outside in (cheek, rear):
                    out = tool("scene_validate", {"scene_id": scene, "batch": batch(outside)},
                               code="invalid_custom_joint")["error"]
                    assert out["path"].endswith("custom_joint.triangle_index"), out
                for radius in (0.012, 0.022):
                    wide = tool("scene_validate", {"scene_id": scene, "batch": batch(hit, radius=radius)},
                                code="invalid_custom_joint")["error"]
                    assert wide["path"].endswith("custom_joint.radius_m"), wide
                pick(tool, scene, origin, actor="studio_ground", code="not_human")
                tool("scene_apply", {"scene_id": scene, "expected_revision": 0,
                    "batch": batch(hit, actor="studio_ground")}, code="not_human")
                bad_scene = tool("scene_open", {})["scene_id"]
                other_actor = "wrong_morph"
                reseed = {"version": 1, "commands": [
                    {"op": "duplicate_object", "id": ACTOR, "new_id": other_actor, "position": [1, 0, 0]},
                    {"op": "modify_object", "id": other_actor, "geometry": {
                        "kind": "human", "height": 1.76, "build": 0.12, "shoulder_width": 0.16, "age": 42.0}},
                ]}
                assert tool("scene_apply", {"scene_id": bad_scene, "expected_revision": 0,
                    "batch": reseed})["revision"] == 1
                wrong = tool("scene_apply", {"scene_id": bad_scene, "expected_revision": 1,
                    "batch": batch(hit, actor=other_actor)}, code="custom_joint_conflict")["error"]
                assert "direct stock adult" in wrong["message"], wrong
                assert tool("scene_inspect_rig", {"scene_id": bad_scene, "actor": other_actor})["revision"] == 1
                assert tool("scene_inspect_rig", inspect) == before
                edit = {"version": 1, "commands": [{"op": "modify_object", "id": ACTOR, "position": [0.25, 0, 0]}]}
                assert tool("scene_apply", {"scene_id": scene, "expected_revision": 0, "batch": edit})["revision"] == 1
                tool("scene_apply", {**candidate, "expected_revision": picked["revision"]}, code="revision_conflict")
                assert tool("scene_inspect_rig", inspect)["rig"]["joint_count"] == 163
                picked = pick(tool, scene, origin)
                assert picked["revision"] == 1 and picked["surface"]["hit"] == hit
            receipt = tool("scene_apply", {**candidate, "expected_revision": picked["revision"]})
            assert receipt["revision"] == picked["revision"] + 1 and receipt["geometry_scope"] == "bind_only"
            rig = tool("scene_inspect_rig", inspect)["rig"]
            joint = rig["custom_joint"]
            assert rig["joint_count"] == 164 and rig["joints"][163]["parent_index"] == 103
            assert joint["joint"]["triangle_index"] == expected and joint["joint"]["profile"] == PATCH
            assert joint["weighted_vertices"] == count and joint["anchor_m"] == hit["anchor_m"]
            tool("scene_apply", {"scene_id": scene, "expected_revision": receipt["revision"],
                "batch": batch(hit, name="must_not_add_again")}, code="custom_joint_conflict")
            captured.append((hit, count))
            print(f"native pick -> explicit apply: triangle {expected}, {count} weighted vertices, pivot {hit['anchor_m']}")
    return captured


def cli(binary, *args):
    p = subprocess.run([binary, *map(str, args)], capture_output=True, check=True, timeout=15)
    assert not p.stderr, p.stderr
    return json.loads(p.stdout)


def glb(path):
    raw = path.read_bytes()
    tag, version, total, length, chunk = struct.unpack_from("<4sIII4s", raw)
    assert (tag, version, total, chunk) == (b"glTF", 2, len(raw), b"JSON")
    doc = json.loads(raw[20:20 + length])
    size, kind = struct.unpack_from("<I4s", raw, 20 + length)
    payload = memoryview(raw)[28 + length:]
    assert kind == b"BIN\0" and len(payload) == size

    def accessor(index):
        a = doc["accessors"][index]
        v = doc["bufferViews"][a["bufferView"]]
        widths = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}
        width = widths[a["type"]] * {5123: 2, 5125: 4, 5126: 4}[a["componentType"]]
        count = a["count"]
        offset = v.get("byteOffset", 0)
        start = offset + a.get("byteOffset", 0)
        stride = v.get("byteStride", width)
        assert v.get("buffer", 0) == 0 and count > 0 and stride >= width
        end = start + (count - 1) * stride + width
        assert end <= len(payload) and end <= offset + v["byteLength"]
        if stride == width:
            return payload[start:end]
        return b"".join(payload[i:i + width] for i in range(start, end, stride))

    return doc, accessor


def validate_glb(stock, posed, hit, count):
    old, old_access = glb(stock)
    new, new_access = glb(posed)
    sa, sb = old["skins"][0], new["skins"][0]
    assert len(sa["joints"]) == 163 and sb["joints"][:163] == sa["joints"] and len(sb["joints"]) == 164
    leaf = sb["joints"][163]
    head = sb["joints"][103]
    j = new["nodes"][leaf]
    assert j["name"] == JOINT and j["rotation"] == [0.0, 0.0, 0.0, 1.0]
    assert new["nodes"][head]["name"] == "head" and leaf in new["nodes"][head]["children"]
    pa, pb = (d["meshes"][0]["primitives"][0] for d in (old, new))
    for attr in ("POSITION", "NORMAL"):
        assert old_access(pa["attributes"][attr]) == new_access(pb["attributes"][attr])
    assert old_access(pa["indices"]) == new_access(pb["indices"])
    inv0, inv = old_access(sa["inverseBindMatrices"]), new_access(sb["inverseBindMatrices"])
    assert inv0 == inv[:len(inv0)]
    inverse_head = struct.unpack_from("<16f", inv, 103 * 64)
    world_pivot = [local - back for local, back in zip(j["translation"], inverse_head[12:15])]
    assert math.dist(world_pivot, hit["anchor_m"]) < 3e-7, (world_pivot, hit)
    inverse_leaf = struct.unpack_from("<16f", inv, 163 * 64)
    assert math.dist([-v for v in inverse_leaf[12:15]], hit["anchor_m"]) < 3e-7
    old_rows = (struct.iter_unpack(fmt, old_access(pa["attributes"][shape]))
                for fmt, shape in (("<4H", "JOINTS_0"), ("<4f", "WEIGHTS_0")))
    new_rows = (struct.iter_unpack(fmt, new_access(pb["attributes"][shape]))
                for fmt, shape in (("<4H", "JOINTS_0"), ("<4f", "WEIGHTS_0")))
    moved = 0
    for j0, w0, j1, w1 in zip(*old_rows, *new_rows, strict=True):
        if 163 not in j1:
            assert j0 == j1 and w0 == w1
            continue
        before = {idx: round(w * 65535) for idx, w in zip(j0, w0) if w > 0}
        after = {idx: round(w * 65535) for idx, w in zip(j1, w1) if w > 0}
        taken = after.pop(163)
        assert taken > 0 and sum(after.values()) + taken == 65535
        after[103] = after.get(103, 0) + taken
        assert before == after
        moved += 1
    assert moved == count
    held = new["animations"][0]
    assert held["name"] == "CustomNosePose"
    assert held["channels"] == [{"sampler": 0, "target": {"node": leaf, "path": "rotation"}}]
    sampler = held["samplers"][0]
    assert struct.unpack("<2f", new_access(sampler["input"])) == (0.0, 1.0)
    keys = list(struct.iter_unpack("<4f", new_access(sampler["output"])))
    expected = [math.sin(math.radians(5)), 0.0, 0.0, math.cos(math.radians(5))]
    assert len(keys) == 2 and all(math.dist(key, expected) < 2e-7 for key in keys)


def old_hash(path):
    with path.open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == ISSUED_R75


def export_checks(binary, captured, baseline):
    with TemporaryDirectory(prefix="rozz-nose-patch-") as d:
        d = Path(d)
        stock = d / "stock.glb"
        cli(binary, "export-animation", "--preset", "human", "--clip", "wave", "--out", stock)
        for hit, count in captured:
            key = hit["triangle_index"]
            commands, scene, posed = [d / f"{key}.{suffix}" for suffix in ("commands.json", "scene.json", "glb")]
            commands.write_text(json.dumps(batch(hit)), encoding="utf-8")
            cli(binary, "apply", "--preset", "human", "--commands", commands, "--out", scene)
            descriptor = json.loads(scene.read_bytes())["objects"][0]["geometry"]["custom_joint"]
            assert descriptor == batch(hit)["commands"][0]["joint"]
            report = cli(binary, "export-animation", "--scene", scene, "--actor", ACTOR,
                         "--custom-joint-pose", JOINT, "--out", posed)
            assert report["joints"] == 164 and report["clip"] == "CustomNosePose"
            validate_glb(stock, posed, hit, count)
            sentinel = d / "wrong.glb"
            sentinel.write_bytes(b"keep old output")
            result = subprocess.run([binary, "export-animation", "--scene", scene, "--actor", "studio_ground",
                                     "--custom-joint-pose", JOINT, "--out", sentinel],
                                    capture_output=True, timeout=15)
            assert result.returncode == 1 and json.loads(result.stderr)["error"]["code"] == "not_human"
            assert sentinel.read_bytes() == b"keep old output"
            print(f"independent GLB: {key}, real leaf weights match {count} vertices and head-only transfer")
        if baseline:
            old_hash(baseline)
            commands = d / "old.commands.json"
            commands.write_text(json.dumps(batch({"triangle_index": 346, "barycentric": [1.0 / 3.0] * 3},
                profile=LEGACY)), encoding="utf-8")
            outputs = []
            for idx, exe in enumerate((baseline, binary)):
                scene, glb_out, wave = [d / f"comparison{idx}.{suf}" for suf in ("json", "glb", "wave.glb")]
                args = ("--preset", "human", "--commands", commands, "--out", scene)
                cli(exe, "apply", *args)
                cli(exe, "export-animation", "--scene", scene, "--actor", ACTOR, "--custom-joint-pose", JOINT,
                    "--out", glb_out)
                cli(exe, "export-animation", "--preset", "human", "--clip", "wave", "--out", wave)
                outputs.append([p.read_bytes() for p in (scene, glb_out, wave)])
            assert outputs[0] == outputs[1]
            print("exact issued R75 legacy scene, held GLB and ordinary Wave GLB unchanged")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--red", action="store_true")
    options.add_argument("--against-r75", type=Path)
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    if args.red:
        old_hash(binary)
    captured = live(binary, args.red)
    if not args.red:
        export_checks(binary, captured, args.against_r75.resolve(strict=True) if args.against_r75 else None)


if __name__ == "__main__":
    main()
