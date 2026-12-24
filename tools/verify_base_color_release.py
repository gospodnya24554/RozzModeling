#!/usr/bin/env python3
"""Check standalone PNG binding against a frozen ordinary CPU renderer."""
from pathlib import Path
import base64
import hashlib
import json
import struct
import subprocess
import sys
import zlib

if not __debug__:
    raise RuntimeError("run this witness without Python -O")
if len(sys.argv) != 4:
    sys.exit("usage: verify_base_color_release.py ENGINE FROZEN_ENGINE NEW_DIRECTORY")
new, old, root = (Path(s).resolve() for s in sys.argv[1:])
root.mkdir()
scene = root / "source scene.json"
incoming = root / "selected PNG.rgba.png"
authored = root / "selected scene.json"
expected = root / "independent scene.json"

def png(channels, rows):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 2 if channels == 3 else 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"".join(b"\0" + bytes(r) for r in rows))) + chunk(b"IEND", b""))

def call(exe, *args):
    p = subprocess.run([exe, *args], capture_output=True, check=True, timeout=30)
    assert not p.stderr
    result = json.loads(p.stdout)
    assert result["ok"] is True
    return result

old_png = png(3, [[40, 190, 130, 180, 90, 60], [40, 130, 180, 220, 200, 30]])
new_png = png(4, [[250, 30, 12, 0,  20, 45, 205, 230], [22, 185, 71, 123, 130, 10, 168, 255]])
enc = lambda b: base64.b64encode(b).decode("ascii")
quad = {"kind": "mesh", "positions": [[-.625,-.75,0],[.625,-.75,0],[.625,.75,0],[-.625,.75,0]],
        "normals": [[0,0,1]]*4, "indices": [2,0,1,3,0,2],
        "uv": [[-.25,1.25],[1.25,1.25],[1.25,-.25],[-.25,-.25]]}
objs = [{"id": name, "position": [x,0,0], "geometry": quad,
         "material": {"base_color":[.75,.5,.875],"roughness":.625,"metallic":.125},
         "base_color_texture":{"image":0,"alpha_factor":.625}}
        for name,x in (("chosen",-0.8),("sibling",0.8))]
native = {"version":1,"camera":{"eye":[0,0,4],"target":[0,0,0],"fov_y_deg":40},
          "light":{"direction":[0,0,1],"color":[1,1,1],"intensity":2},"objects":objs,"images":[enc(old_png)]}
scene_data = json.dumps(native).encode()
scene.write_bytes(scene_data)
incoming.write_bytes(new_png)
r = call(new, "texture-base-color", "--scene", scene, "--object", "chosen", "--png", incoming, "--out", authored)
assert r["disposition"] == "appended" and r["alpha_mode"] == "opaque" and r["image"] == 1
assert r["width"] == r["height"] == 2 and r["embedded_bytes"] == len(new_png)
assert r["output_bytes"] == authored.stat().st_size
assert scene.read_bytes() == scene_data and incoming.read_bytes() == new_png
native["images"].append(enc(new_png))
objs[0]["base_color_texture"]["image"] = 1
assert json.loads(authored.read_bytes()) == native
expected.write_text(json.dumps(native))
relocated = root / "relocated"
relocated.mkdir()
placed = relocated / "reopened.scene.json"
authored.rename(placed)
incoming.unlink()  # The output must now depend only on its native bytes.
renders = []
for exe, source, tag in ((old, expected, "expected"), (new, placed, "actual"), (old, scene, "old-image")):
    pic = root / f"{tag}.png"
    call(exe, "render", "--backend", "cpu", "--scene", source, "--out", pic, "--width", "193", "--height", "127")
    renders.append(pic.read_bytes())
assert renders[0] == renders[1] and renders[1] != renders[2]
glb = root / "new.glb"
call(new, "export", "--scene", placed, "--out", glb)
data = glb.read_bytes()
magic, ver, length = struct.unpack_from("<4sII", data)
assert (magic, ver, length) == (b"glTF", 2, len(data))
n, tag = struct.unpack_from("<I4s", data, 12)
assert tag == b"JSON"
doc = json.loads(data[20:20+n])
m, tag = struct.unpack_from("<I4s", data, 20+n)
assert tag == b"BIN\0" and len(data) == 28+n+m
binary = data[28+n:]
def encoded(row):
    view = doc["bufferViews"][row["bufferView"]]
    at = view.get("byteOffset", 0)
    return binary[at:at+view["byteLength"]]
assert {encoded(row) for row in doc["images"]} == {old_png, new_png}
bound = []
for mesh in doc["meshes"]:
    for primitive in mesh["primitives"]:
        assert "TEXCOORD_0" in primitive["attributes"]
        mat = doc["materials"][primitive["material"]]
        assert mat.get("alphaMode","OPAQUE") == "OPAQUE"
        info = mat["pbrMetallicRoughness"]
        assert info["baseColorFactor"] == [.75,.5,.875,.625]
        tex = doc["textures"][info["baseColorTexture"]["index"]]
        bound.append(encoded(doc["images"][tex["source"]]))
assert sorted(bound) == sorted((old_png,new_png))
print(json.dumps({"frozen_r103_exact_cpu_png": hashlib.sha256(renders[1]).hexdigest(),
                  "exact_glb_pngs": [hashlib.sha256(b).hexdigest() for b in bound],
                  "standalone_after_loose_png_removed": True, "receipt": r}, sort_keys=True))
