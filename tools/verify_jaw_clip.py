"""Independently inspect an exported canonical Jaw animation using double precision."""
from pathlib import Path
import argparse
import json
import math
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    data = path.read_bytes()
    magic, version, size, js, tag = struct.unpack_from("<4sIII4s", data)
    assert (magic, version, size, tag) == (b"glTF", 2, len(data), b"JSON")
    doc = json.loads(data[20:20+js])
    count, tag = struct.unpack_from("<I4s", data, 20+js)
    blob = data[28+js:]
    assert tag == b"BIN\0" and count == len(blob) == doc["buffers"][0]["byteLength"]
    return doc, blob


def attrs(doc, blob, index):
    a = doc["accessors"][index]
    view = doc["bufferViews"][a["bufferView"]]
    width = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a["type"]]
    f = struct.Struct("<" + {5123: "H", 5125: "I", 5126: "f"}[a["componentType"]] * width)
    base = view["byteOffset"] + a.get("byteOffset", 0)
    stride = view.get("byteStride", f.size)
    return [f.unpack_from(blob, base+i*stride) for i in range(a["count"])]


def verify(path, cpu):
    doc, blob = read(path)
    access = lambda i: attrs(doc, blob, i)
    nodes = doc["nodes"]
    skin = doc["skins"][0]
    joints = skin["joints"]
    assert len(joints) == 163
    jaw = next(i for i, node in enumerate(joints) if nodes[node]["name"] == "jaw")
    assert jaw == 104 and joints[jaw] in nodes[joints[103]]["children"]
    assert nodes[joints[103]]["name"] == "head"
    nest = [joints[jaw]]
    for joint in nest:
        nest.extend(nodes[joint].get("children", []))
    k = {joints.index(n) for n in nest}
    assert len(k) == 19

    assert len(doc["animations"]) == 1
    anim = doc["animations"][0]
    assert anim["name"] == "Jaw"
    assert anim["channels"] == [{"sampler": 0, "target": {"node": joints[jaw], "path": "rotation"}}]
    assert len(anim["samplers"]) == 1 and anim["samplers"][0]["interpolation"] == "LINEAR"
    sampler = anim["samplers"][0]
    times = [item[0] for item in access(sampler["input"])]
    q = access(sampler["output"])
    assert len(q) == 9 and q[0] == q[-1] == (0., 0., 0., 1.)
    assert abs(times[-1] - 1.6) < 1e-6
    theta = math.radians(7.)
    for i, (x, y, z, w) in enumerate(q):
        half = .25 * theta * (1 - math.cos(2*math.pi*i/(len(q)-1)))
        assert math.dist((x, y, z, w), (math.sin(half), 0., 0., math.cos(half))) < 1e-7

    pbr = doc["meshes"][0]["primitives"][0]
    assert "targets" not in pbr
    a = pbr["attributes"]
    coords, normals, vj, weights = (access(a[n]) for n in ["POSITION", "NORMAL", "JOINTS_0", "WEIGHTS_0"])
    assert len(coords) == 13380 and len(access(pbr["indices"])) == 26756*3
    pivot = tuple(-x for x in access(skin["inverseBindMatrices"])[jaw][12:15])
    jaws = [sum(w for j, w in zip(js, ws) if j in k) for js, ws in zip(vj, weights)]
    eyes = {i for i, n in enumerate(joints) if nodes[n]["name"] in ("eye.L", "eye.R")}
    ocular = [i for i, (js, ws) in enumerate(zip(vj, weights)) if any(j in eyes and w > 0 for j, w in zip(js, ws))]
    assert sum(w > 0 for w in jaws) == 831
    assert len(ocular) == 80 and all(jaws[i] == 0 for i in ocular)

    def at(frame, i):
        x, y, z = (p-c for p, c in zip(coords[i], pivot))
        u, d = q[frame][0], q[frame][3]
        sin, cos = 2*u*d, 1-2*u*u
        w = jaws[i]
        position = tuple(p+c*w for p,c in zip(coords[i], (0.,(cos-1)*y-sin*z,sin*y+(cos-1)*z)))
        nx, ny, nz = normals[i]
        normal = (nx, ny+w*((cos-1)*ny-sin*nz), nz+w*(sin*ny+(cos-1)*nz))
        size = math.hypot(*normal)
        return position, tuple(n/size for n in normal)

    maximum = max(math.dist(p, at(4, i)[0]) for i, p in enumerate(coords))
    lip = at(0,493)[0][1] - at(4,493)[0][1]
    assert 0.0123 < maximum < 0.0125 and .0106 < lip < .0108
    assert at(0,474)[0] == at(4,474)[0]
    if cpu:
        samples = [line.split()[1:] for line in cpu.read_text().splitlines() if line.startswith("jaw-ref ")]
        assert len(samples) == 25
        pe = ne = 0.
        for row in samples:
            frame, v = map(int,row[:2])
            expected, normal = at(frame,v)
            floats = list(map(float,row[2:]))
            pe=max(pe, math.dist(expected, floats[:3])); ne=max(ne, math.dist(normal, floats[3:]))
        assert pe<2e-6 and ne<2e-6
        print(f"CPU comparison: {len(samples)} samples / five exact keys; max {pe:.3g} m and {ne:.3g} normal")
    print(f"Jaw export: {len(joints)} joints, one rotation channel, {len(q)} keys; 831 vertices, 80 eye vertices untouched; max {maximum*1000:.4f} mm, centre lip delta {lip*1000:.4f} mm")


if __name__ == "__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("binary",type=Path)
    a.add_argument("--cpu-log",type=Path)
    a.add_argument("--output",type=Path)
    args=a.parse_args()
    with tempfile.TemporaryDirectory() as d:
        path=args.output if args.output else Path(d)/"jaw.glb"
        proc=subprocess.run([str(args.binary.resolve()),"export-animation","--scene",
            str(ROOT/"examples/human.scene.json"),"--clip","jaw","--fps","5","--out",str(path)],capture_output=True)
        assert proc.returncode==0,proc.stderr.decode()
        verify(path,args.cpu_log)
