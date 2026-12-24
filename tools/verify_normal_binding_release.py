#!/usr/bin/env python3
"""Actual normal-only texture replacements vs frozen authored R105 controls."""
import base64
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import zlib

if not __debug__:
    raise RuntimeError("run without Python -O")
if len(sys.argv) != 4:
    sys.exit("usage: verify_normal_binding_release.py ENGINE FROZEN_ENGINE NEW_DIRECTORY")
new, old, root = (Path(s).resolve() for s in sys.argv[1:])
root.mkdir()

def call(exe, *argv):
    p = subprocess.run([exe, *argv], capture_output=True, check=True, timeout=30)
    assert not p.stderr
    result = json.loads(p.stdout)
    assert result["ok"] is True
    return result

def png(channels, rows):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag+data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR",struct.pack(">IIBBBBB", 2, 2, 8, 2 if channels == 3 else 6, 0, 0, 0))
            + chunk(b"sRGB",b"\0") + chunk(b"IDAT",zlib.compress(b"".join(b"\0"+bytes(row) for row in rows)))
            + chunk(b"IEND",b""))

def sha(data):
    return hashlib.sha256(data).hexdigest()

def write(path,doc):
    path.write_text(json.dumps(doc))
    return path

enc = lambda b: base64.b64encode(b).decode("ascii")
original_png = png(3, [[128,128,255,158,96,230], [144,155,241,111,125,249]])
old_tangent = struct.pack("<4f",-1.,-0.,0.,-1.)
quad = {"kind":"mesh","positions":[[-.625,-.75,0],[.625,-.75,0],[.625,.75,0],[-.625,.75,0]],
        "normals":[[0,0,1]]*4,"indices":[2,0,1,3,0,2],"uv":[[-.25,1.25],[1.25,1.25],[1.25,-.25],[-.25,-.25]]}
objs = [{"id":name,"position":[x,0,0],"geometry":quad,
         "material":{"base_color":[.75,.5,.875],"roughness":.625,"metallic":.125},
         "base_color_texture":{"image":0,"alpha_factor":.625},
         "normal_texture":{"image":0,"scale":.625 if name=="chosen" else .375,
                           "tangents_f32le":enc(old_tangent*4)}}
        for name,x in (("chosen",-0.8),("sibling",0.8))]
native = {"version":1,"camera":{"eye":[0,0,4],"target":[0,0,0],"fov_y_deg":40},
          "light":{"direction":[0.15,0.28,1],"color":[1,1,1],"intensity":2},"objects":objs,"images":[enc(original_png)]}
first = write(root/"original.json",native)
source = first
rows = []
cpu = []
payloads = []
relocated = root/"relocated"
relocated.mkdir()
for name,alpha in (("tilted",(0,255,128,4)),("different-alpha",(197,0,255,18))):
    rgb = [(249,20,231),(21,202,237),(89,127,241),(202,0,255)]
    art = png(4,[list(rgb[0])+[alpha[0]]+list(rgb[1])+[alpha[1]],
                 list(rgb[2])+[alpha[2]]+list(rgb[3])+[alpha[3]]])
    assets = root/(name+".png")
    assets.write_bytes(art)
    before = source.read_bytes()
    output = root/(name+".json")
    r = call(new,"texture-normal","--scene",source,"--object","chosen","--png",assets,"--out",output)
    assert r["data_channels"] == "linear_rgb_forward" and r["image"] == 1
    assert r["disposition"] == ("appended" if not rows else "replaced")
    assert r["output_bytes"] == output.stat().st_size and r["embedded_bytes"] == len(art)
    assert source.read_bytes() == before and assets.read_bytes() == art
    expected = deepcopy(native)
    expected["images"].append(enc(art))
    expected["objects"][0]["normal_texture"]["image"] = 1
    assert json.loads(output.read_bytes()) == expected
    assets.unlink()
    moved = relocated/output.name
    output.rename(moved)
    source = moved
    reference = write(root/("reference-"+name+".json"),expected)
    measured = relocated/("render-"+name+".png")
    expected_pic = root/("reference-"+name+".png")
    for exe,project,pic in ((new,moved,measured),(old,reference,expected_pic)):
        call(exe,"render","--backend","cpu","--scene",project,"--out",pic,"--width","193","--height","127")
    observed = measured.read_bytes()
    assert observed == expected_pic.read_bytes(), name
    cpu.append(observed)
    payloads.append(art)
    rows.append({"variant":name,"disposition":r["disposition"],"cpu_png_sha256":sha(observed)})
old_pic = root/"original.png"
call(old,"render","--backend","cpu","--scene",first,"--out",old_pic,"--width","193","--height","127")
assert cpu[0] == cpu[1] and cpu[0] != old_pic.read_bytes()
glb = root/"signed-tangents.glb"
call(new,"export","--scene",source,"--out",glb)
data = glb.read_bytes()
magic,version,length = struct.unpack_from("<4sII",data)
assert (magic,version,length)==(b"glTF",2,len(data))
n,tag = struct.unpack_from("<I4s",data,12)
assert tag == b"JSON"
doc = json.loads(data[20:20+n])
m,tag = struct.unpack_from("<I4s",data,20+n)
assert tag == b"BIN\0" and len(data) == 28+n+m
binary = data[28+n:]
def encoded(info):
    texture = doc["textures"][info["index"]]
    image = doc["images"][texture["source"]]
    view = doc["bufferViews"][image["bufferView"]]
    at = view.get("byteOffset",0)
    return binary[at:at+view["byteLength"]]
bindings = []
for mesh in doc["meshes"]:
    for p in mesh["primitives"]:
        assert "TEXCOORD_0" in p["attributes"]
        accessor=doc["accessors"][p["attributes"]["TANGENT"]]
        assert accessor["type"]=="VEC4" and accessor["componentType"]==5126 and accessor["count"]==4
        view=doc["bufferViews"][accessor["bufferView"]]
        at=view.get("byteOffset",0)+accessor.get("byteOffset",0)
        step=view.get("byteStride",16)
        actual_tangents=b"".join(binary[at+i*step:at+i*step+16] for i in range(4))
        assert actual_tangents == old_tangent*4
        mat = doc["materials"][p["material"]]
        assert encoded(mat["pbrMetallicRoughness"]["baseColorTexture"]) == original_png
        normal=mat["normalTexture"]
        bindings.append((normal["scale"],encoded(normal)))
assert sorted(bindings) == sorted([(.625,payloads[-1]),(.375,original_png)])
print(json.dumps({"frozen_r105_cpu_png_comparisons":rows,
                  "exact_glb_normal_png":sha(payloads[-1]),"tangent_f32le":old_tangent.hex(),
                  "standalone_after_loose_png_removed":True},ensure_ascii=False,sort_keys=True))
