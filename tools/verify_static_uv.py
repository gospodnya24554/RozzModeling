#!/usr/bin/env python3
"""Independent CLI witness for float and normalized integer authored UVs."""
import json, math, struct, subprocess, sys, tempfile
from pathlib import Path

exe = Path(sys.argv[1]).resolve()
positions = struct.pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0)
normals = struct.pack("<9f", *([0, 0, 1] * 3))
cases = [
    (5126, "<6f", [-0.25, 1.5, 0.5, 0.125, 1.25, -0.125], 1),
    (5121, "<6B", [0, 255, 100, 43, 72, 199], 255),
    (5123, "<6H", [0, 65535, 9999, 52421, 6, 32767], 65535),
]
with tempfile.TemporaryDirectory() as tmp:
    cwd = Path(tmp)
    for normal in (False, True):
        for component, fmt, raw, scale in cases:
            encoded = struct.pack(fmt, *raw)
            if component == 5121:
                encoded = b"".join(encoded[i:i+2] + b"\0\0" for i in (0,2,4))
            # View starts at an aligned address for its component, not necessarily
            # a multiple of 4. Accessor-local offset stays 0; vertex stride stays 4.
            padding = {5121: 1, 5123: 2}.get(component, 0)
            binary = positions + normals + (b"\0" * padding) + encoded
            binary += b"\0" * (-len(binary) % 4)
            attributes = {"POSITION": 0, "TEXCOORD_0": 2}
            if normal:
                attributes["NORMAL"] = 1
            doc = {
                "asset": {"version": "2.0"},
                "buffers": [{"byteLength": len(binary)}],
                "bufferViews": [{"buffer": 0, "byteOffset": i, "byteLength": size} for i,size in [(0,36),(36,36),(72+padding,len(encoded))]],
                "accessors": [
                    dict(bufferView=0, componentType=5126, count=3, type="VEC3", min=[0,0,0], max=[1,1,0]),
                    dict(bufferView=1, componentType=5126, count=3, type="VEC3"),
                    dict(bufferView=2, componentType=component, count=3, type="VEC2", normalized=component != 5126),
                ],
                "scenes": [{"nodes":[0,1]}],
                "nodes": [{"mesh":0,"scale":[-2,1,1]}, {"mesh":1}],
                "meshes": [{"primitives":[{"attributes":attributes}]}, {"primitives":[{"attributes":{"POSITION":0}}]}],
            }
            if component == 5121:
                doc["bufferViews"][2]["byteStride"] = 4
            hdr = json.dumps(doc).encode()
            hdr += b" " * (-len(hdr) % 4)
            (cwd/"in.glb").write_bytes(struct.pack("<4sII", b"glTF", 2, 28+len(hdr)+len(binary)) + struct.pack("<I4s",len(hdr),b"JSON")+hdr+struct.pack("<I4s",len(binary),b"BIN\0")+binary)
            def cli(*args):
                return json.loads(subprocess.check_output([exe,*args],cwd=cwd))
            cli("import","--asset","in.glb","--out","scene.json")
            mesh = json.loads((cwd/"scene.json").read_bytes())["objects"][0]["geometry"]
            cli("export","--scene","scene.json","--out","out.glb")
            data = (cwd/"out.glb").read_bytes()
            n, = struct.unpack_from("<I",data,12)
            pack = json.loads(data[20:20+n])
            attr = pack["meshes"][0]["primitives"][0]["attributes"]
            a = pack["accessors"][attr["TEXCOORD_0"]]
            view = pack["bufferViews"][a["bufferView"]]
            offset = 28+n+view.get("byteOffset",0)+a.get("byteOffset",0)
            expected = [(raw[i]/scale,raw[i+1]/scale) for i in (0,2,4)]
            if not normal:
                expected = [expected[i] for i in (0,2,1)]
            exported = [struct.unpack_from("<2f",data,offset+i*view.get("byteStride",8)) for i in range(3)]
            assert all(math.dist(actual, want)<1e-7 for actual,want in zip(exported,expected)), (component, normal, exported, expected)
            assert all(math.dist(actual, want)<1e-7 for actual,want in zip(mesh["uv"],expected))
            assert "TEXCOORD_0" not in pack["meshes"][1]["primitives"][0]["attributes"]
            assert "images" not in pack
    doc["accessors"][2]["count"] = 2
    hdr = json.dumps(doc).encode()
    hdr += b" " * (-len(hdr) % 4)
    (cwd/"bad.glb").write_bytes(struct.pack("<4sII", b"glTF", 2, 28+len(hdr)+len(binary)) + struct.pack("<I4s",len(hdr),b"JSON")+hdr+struct.pack("<I4s",len(binary),b"BIN\0")+binary)
    saved = cwd/"protected.json"
    saved.write_bytes(b"untouched")
    bad = subprocess.run([exe,"import","--asset","bad.glb","--out","protected.json"],cwd=cwd,capture_output=True)
    assert bad.returncode and json.loads(bad.stderr)["error"]["code"] == "invalid_glb"
    assert saved.read_bytes() == b"untouched"
print("Float, normalized U8 and U16 UVs preserved in six actual GLB save/re-export cases; malformed UV leaves destination untouched.")
