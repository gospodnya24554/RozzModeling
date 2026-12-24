#!/usr/bin/env python3
"""Independent CLI round-trip witness for one reflected, nonuniformly scaled GLB."""
import json
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

exe = Path(sys.argv[1]).resolve()
source = struct.pack("<18f", 0, 0, 0, 1, 0, 0, 0, 1, 0, *([0.6, 0, 0.8] * 3))
doc = {
    "asset": {"version": "2.0"},
    "buffers": [{"byteLength": len(source)}],
    "bufferViews": [{"buffer": 0, "byteOffset": k, "byteLength": 36} for k in (0, 36)],
    "accessors": [
        dict(bufferView=i, componentType=5126, count=3, type="VEC3",
             **({"min": [0, 0, 0], "max": [1, 1, 0]} if i == 0 else {}))
        for i in range(2)
    ],
    "scenes": [{"nodes": [0]}],
    "nodes": [{"mesh": 0, "scale": [-2, 1, 1]}],
    "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}}]}],
}
header = json.dumps(doc).encode()
header += b" " * (-len(header) % 4)
glb = struct.pack("<4sII", b"glTF", 2, 28 + len(header) + len(source))
glb += struct.pack("<I4s", len(header), b"JSON") + header
glb += struct.pack("<I4s", len(source), b"BIN\0") + source
with tempfile.TemporaryDirectory() as d:
    base = Path(d)
    (base / "in.glb").write_bytes(glb)
    def cli(*args):
        return json.loads(subprocess.check_output([exe, *args], cwd=base))
    cli("import", "--asset", "in.glb", "--out", "saved.json")
    native = json.loads((base / "saved.json").read_bytes())["objects"][0]["geometry"]
    cli("export", "--scene", "saved.json", "--out", "out.glb")
    data = (base / "out.glb").read_bytes()

length = struct.unpack_from("<I", data, 12)[0]
out = json.loads(data[20:20 + length])
primitive = out["meshes"][0]["primitives"][0]
normal = out["accessors"][primitive["attributes"]["NORMAL"]]
view = out["bufferViews"][normal["bufferView"]]
offset = 28 + length + view.get("byteOffset", 0) + normal.get("byteOffset", 0)
pixels = [struct.unpack_from("<3f", data, offset + view.get("byteStride", 12) * i) for i in range(3)]
den = math.hypot(-0.3, 0.8)
expected = (-0.3 / den, 0, 0.8 / den)
assert native["indices"] == [0, 2, 1]
assert len(native["normals"]) == normal["count"] == 3
for n in native["normals"] + pixels:
    assert math.dist(n, expected) < 1e-6, (n, expected)
print("Authored normals match the independent inverse-transpose reference in native JSON and re-exported GLB.")
