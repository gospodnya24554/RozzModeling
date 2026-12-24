"""Independent local-ray oracle and actual existing-controller end-to-end proof."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile


def run(binary, *args, ok=True):
    proc = subprocess.run([str(binary), *map(str, args)], capture_output=True, timeout=40)
    assert (proc.returncode == 0) == ok, (args, proc.stdout, proc.stderr)
    return json.loads(proc.stdout if ok else proc.stderr)


def glb(path):
    raw = path.read_bytes()
    magic, version, size = struct.unpack_from("<4sII", raw)
    assert (magic, version, size) == (b"glTF", 2, len(raw))
    n_json, kind = struct.unpack_from("<I4s", raw, 12)
    assert kind == b"JSON"
    doc = json.loads(raw[20:20 + n_json])
    cursor = 20 + n_json
    n_bin, kind = struct.unpack_from("<I4s", raw, cursor)
    assert kind == b"BIN\0"
    data = memoryview(raw)[cursor + 8:cursor + 8 + n_bin]

    def accessor(index):
        a = doc["accessors"][index]
        v = doc["bufferViews"][a["bufferView"]]
        offset = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        fmt = {5123: "H", 5125: "I", 5126: "f"}[a["componentType"]]
        fmt = "<" + fmt * {"SCALAR": 1, "VEC3": 3}[a["type"]]
        byte_count = struct.calcsize(fmt)
        stride = v.get("byteStride", byte_count)
        rows = tuple(bytes(data[offset + i * stride:offset + i * stride + byte_count])
                     for i in range(a["count"]))
        return tuple(struct.unpack(fmt, row) for row in rows), rows

    meshes = []
    for m in doc["meshes"]:
        [p] = m["primitives"]
        xyz, xyz_bytes = accessor(p["attributes"]["POSITION"])
        _, norm_bytes = accessor(p["attributes"]["NORMAL"])
        idx, idx_bytes = accessor(p["indices"])
        indices = [x for [x] in idx]
        triangles = tuple(tuple(indices[i:i+3]) for i in range(0, len(indices), 3))
        meshes.append((xyz, triangles, xyz_bytes, norm_bytes, idx_bytes))
    return meshes


def subtract(a, b):
    return tuple(x-y for x,y in zip(a,b))


def add(a,b):
    return tuple(x+y for x,y in zip(a,b))


def scale(a,b):
    return tuple(x*b for x in a)


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def cross(a,b):
    x,y,z=a
    u,v,w=b
    return y*w-z*v, z*u-x*w, x*v-y*u


def oracle(positions, triangles, origin, direction):
    # Original triangle plane intersection + 3-D Gram barycentrics,
    # independently of the implementation's ray-sheared edge functions.
    nearest = []
    for i, inds in enumerate(triangles):
        a,b,c = (positions[k] for k in inds)
        ab, ac = subtract(b,a), subtract(c,a)
        normal = cross(ab, ac)
        denominator = dot(normal, direction)
        if abs(denominator) < 1e-19: continue
        t = dot(normal, subtract(a, origin)) / denominator
        if t <= 0.: continue
        p = add(origin, scale(direction, t))
        ap = subtract(p,a)
        aa, bb, abac = dot(ab,ab), dot(ac,ac), dot(ab,ac)
        au, bu = dot(ab,ap), dot(ac,ap)
        det = aa * bb - abac * abac
        if det <= 0.: continue
        v = (au * bb - bu * abac)/det
        w = (bu * aa - au * abac)/det
        weights = 1. - v - w, v, w
        if min(weights) < -1e-10: continue
        nearest.append((t, i, inds, p, weights))
    nearest.sort()
    if not nearest: return None, []
    t = nearest[0][0]
    tied = [item for item in nearest if abs(item[0]-t) < 1e-12]
    return min(tied,key=lambda item:item[1]), nearest


def query(cli, path, actor, ray, expected):
    origin, direction = ray
    trim = lambda v: ",".join(map(repr,v))
    actual = run(cli, "pick-rig-surface", "--scene", path, "--actor", actor,
                 "--origin", trim(origin), "--direction", trim(direction))["surface"]
    assert actual["actor"] == actor
    assert actual["space"] == "object_local_m"
    assert actual["state"] == "unbent_morphed_bind"
    hit = actual["hit"]
    if expected is None:
        assert hit is None, actual
        return
    distance, face, ids, point, weights = expected
    assert hit["triangle_index"] == face and tuple(hit["vertex_indices"]) == ids, (hit, expected)
    err_m = math.dist(point, hit["anchor_m"])
    err_w = max(abs(a-b) for a,b in zip(weights, hit["barycentric"]))
    err_d = abs(distance-hit["distance_m"])
    assert err_m < 2e-7 and err_w < 4e-9 and err_d < 5e-11, (hit,expected)
    print(f"{actor}: T{face} XYZ err {err_m:.3g} m; weights err {err_w:.3g}; t err {err_d:.3g} m")
    return hit


def check(old, new, example, temp):
    raw = json.loads(example.read_text())
    # First two meshes are the original human and ground. The third has
    # different proportions and nonzero world translation but the same topology.
    a = copy.deepcopy(raw["objects"][0])
    a["id"], a["position"] = "alternate", [2.1,0.12,-0.4]
    a["geometry"].update(height=2.05,build=0.8,shoulder_width=-0.55,age=64.)
    raw["objects"][1].update(position=[.083,1.02,.25], geometry={"kind":"box","size":[.3,.3,.1]})
    raw["objects"].append(a)
    source = temp/"world.json"
    source.write_text(json.dumps(raw), encoding="utf-8")
    snapshot = source.read_bytes()
    unshifted = copy.deepcopy(raw)
    unshifted["objects"][2]["position"] = [0.,0.,0.]
    local_source = temp/"local.json"
    local_source.write_text(json.dumps(unshifted), encoding="utf-8")
    run(old, "export", "--scene", local_source, "--out", temp/"old-local.glb")
    run(old, "export", "--scene", source, "--out", temp/"old-world.glb")
    run(new, "export", "--scene", source, "--out", temp/"new-world.glb")
    assert (temp/"old-world.glb").read_bytes() == (temp/"new-world.glb").read_bytes()
    originals = glb(temp/"old-world.glb")
    local = glb(temp/"old-local.glb")
    assert len(local) == 3
    ray = ((.083,1.02,.5),(0,0,-1))
    checked = {}
    for (j, name, want) in [(0,"adult_manikin",21472),(2,"alternate",21393)]:
        verts, indices, *_ = local[j]
        assert len(verts) == 13380 and len(indices) == 26756
        expected, intersections = oracle(verts, indices, *ray)
        assert expected[1] == want and len(intersections) >= 2
        assert intersections[1][0] - intersections[0][0] > 0.19
        print(f"{name}: {len(intersections)} actual crossings; nearest vs next delta {intersections[1][0]-intersections[0][0]:.6f} m")
        checked[name] = query(new, source, name, ray, expected)

    vertices, indices, *_ = local[0]
    base_face = indices[21472]
    for ia, ib in [(base_face[0],base_face[1]),(base_face[1],base_face[2]),(base_face[0],base_face[2])]:
        a,b = vertices[ia], vertices[ib]
        cx,cy = ((a[i]+b[i])/2 for i in range(2))
        nx,ny = b[1]-a[1], a[0]-b[0]
        mag = math.hypot(nx,ny)
        if mag == 0: continue
        eps = 5e-9
        center = ((cx,cy,.5),(0,0,-1))
        middle, hits = oracle(vertices,indices,*center)
        tied = [row for row in hits if abs(row[0]-middle[0]) < 1e-12]
        if len(tied) != 2 or 21472 not in [row[1] for row in tied]: continue
        rays = [((cx+e*eps*nx/mag,cy+e*eps*ny/mag,.5),(0,0,-1)) for e in (-1,1)]
        sides = [oracle(vertices,indices,*r)[0] for r in rays]
        if any(s is None for s in sides) or {row[1] for row in sides} != {row[1] for row in tied}: continue
        print(f"Actual stock shared edge ({ia},{ib}), tied faces {[row[1] for row in tied]}, sides ±5 nm")
        query(new, source, "adult_manikin", center, middle)
        for r,want in zip(rays,sides):
            query(new, source, "adult_manikin", r,want)
        break
    else:
        raise AssertionError("no isolated shared edge in torso witness")

    p = checked["adult_manikin"]["anchor_m"]
    d = (.09,-.14,-.98)
    d = scale(d, 1/math.sqrt(dot(d,d)))
    angled = (subtract(p,scale(d,.47)), d)
    want,_ = oracle(vertices,indices,*angled)
    query(new,source,"adult_manikin",angled,want)
    query(new,source,"adult_manikin",((3,1,.5),(0,0,-1)),None)

    # End to end: copy the returned f32 anchor into the *existing* command.
    hit = checked["alternate"]
    anchor = hit["anchor_m"]
    radius = .05
    cmd = {"version":1,"commands":[{"op":"set_point_bend","id":"alternate","controller":{
        "id":"torso_surface","space":"object_local_m","anchor_m":anchor,
        "axis":[0,1,0],"radius_m":radius,"angle_deg":28.,"falloff":"quartic_sphere",
    }}]}
    batch = temp/"bend.json"
    batch.write_text(json.dumps(cmd), encoding="utf-8")
    changed = temp/"changed.json"
    run(new,"apply","--scene",source,"--commands",batch,"--out",changed)
    assert source.read_bytes() == snapshot
    after_scene = json.loads(changed.read_bytes())
    assert after_scene["objects"][:2] == raw["objects"][:2]
    assert [o["id"] for o in after_scene["objects"]] == [o["id"] for o in raw["objects"]]
    assert after_scene["objects"][2]["geometry"]["point_bend"]["id"] == "torso_surface"
    assert query(new, changed, "alternate", ray, oracle(local[2][0],local[2][1],*ray)[0]) == hit
    guard = temp/"guard.glb"
    guard.write_bytes(b"do not replace")
    error = run(new,"export","--scene",changed,"--out",guard,ok=False)
    assert error["error"]["code"] == "point_bend_export"
    assert guard.read_bytes() == b"do not replace"
    run(new,"export","--scene",changed,"--actor","alternate","--bake-point-bend","torso_surface",
        "--out",temp/"baked-world.glb")
    output = glb(temp/"baked-world.glb")
    assert output[:2] == originals[:2]
    assert output[2][1] == originals[2][1] and output[2][4] == originals[2][4]
    out_px = out_norm = untouched = expected_support = 0
    for v, p0, p1, n0, n1 in zip(local[2][0], originals[2][2], output[2][2],
                                  originals[2][3],output[2][3]):
        d = math.dist(v,anchor)
        if d > radius + 1e-7:
            assert (p0,n0) == (p1,n1)
            untouched += 1
        elif d < radius - 1e-7:
            expected_support += 1
        else:
            raise AssertionError("fixture places a vertex at an unresolvable support boundary")
        out_px += p0 != p1
        out_norm += n0 != n1
    # Determine the expected count from the actual old raw GLB points before
    # testing output, not from a minimum guessed for a different body density.
    assert expected_support == 9 and untouched + expected_support == 13380
    assert out_px == expected_support and out_norm == expected_support, (out_px,out_norm,untouched)
    print(f"Existing set_point_bend moved {out_px} P / {out_norm} N on alternate; {untouched} outside exact P/N, siblings P/N and all index bytes exact.")
    print(f"Untouched bare GLB SHA256 {hashlib.sha256((temp/'new-world.glb').read_bytes()).hexdigest()}")
    for name in ("world.json", "changed.json", "old-world.glb", "baked-world.glb"):
        print(name, hashlib.sha256((temp/name).read_bytes()).hexdigest())


def main():
    p=argparse.ArgumentParser()
    for arg in ["old","new","example","work"]:
        p.add_argument(arg,type=Path)
    args=p.parse_args()
    folder=Path(tempfile.mkdtemp(prefix="rig-surface-verify-",dir=args.work.resolve()))
    check(args.old.resolve(),args.new.resolve(),args.example.resolve(),folder)


if __name__=="__main__":
    main()
