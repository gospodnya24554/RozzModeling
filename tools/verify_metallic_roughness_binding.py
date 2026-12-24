#!/usr/bin/env python3
"""Actual R105 MR edit vs independent frozen R104 scalar CPU controls."""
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
    sys.exit("usage: verify_metallic_roughness_binding.py ENGINE FROZEN_ENGINE NEW_DIRECTORY")
new, old, root = (Path(s).resolve() for s in sys.argv[1:])
root.mkdir()

def call(exe, *argv):
    p = subprocess.run([exe, *argv], capture_output=True, check=True, timeout=30)
    assert not p.stderr
    result = json.loads(p.stdout)
    assert result["ok"] is True
    return result

def f32(x):
    return struct.unpack("<f",struct.pack("<f", x))[0]

def png(channels, rows):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag+data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR",struct.pack(">IIBBBBB", 2, 2, 8, 2 if channels == 3 else 6, 0, 0, 0))
            + chunk(b"sRGB",b"\x00") + chunk(b"IDAT",zlib.compress(b"".join(b"\0"+bytes(row) for row in rows)))
            + chunk(b"IEND",b""))

def sha(data):
    return hashlib.sha256(data).hexdigest()

def write(path,doc):
    path.write_text(json.dumps(doc))
    return path

old_png = png(3, [[40,190,130, 180,90,60], [40,130,180, 220,200,30]])
enc = lambda b: base64.b64encode(b).decode("ascii")
quad = {"kind":"mesh","positions":[[-.625,-.75,0],[.625,-.75,0],[.625,.75,0],[-.625,.75,0]],
        "normals":[[0,0,1]]*4,"indices":[2,0,1,3,0,2],"uv":[[-.25,1.25],[1.25,1.25],[1.25,-.25],[-.25,-.25]]}
objs = [{"id":name,"position":[x,0,0],"geometry":quad,
         "material":{"base_color":[.75,.5,.875],"roughness":.625,"metallic":.625},
         "base_color_texture":{"image":0,"alpha_factor":.625}}
        for name,x in (("chosen",-0.8),("sibling",0.8))]
native = {"version":1,"camera":{"eye":[0,0,4],"target":[0,0,0],"fov_y_deg":40},
          "light":{"direction":[0.15,0.28,1],"color":[1,1,1],"intensity":2},"objects":objs,"images":[enc(old_png)]}
first = write(root/"original.json",native)
source = first
rows = []
cpu = []
payloads = []
relocated = root/"relocated"
relocated.mkdir()
for name,c in (("base",(4,202,130,255)),("red-alpha",(230,202,130,0)),
               ("green",(230,95,130,0)),("blue",(230,95,40,0))):
    red,g,b,alpha = c
    art = png(4,[list(c)*2,list(c)*2])
    assets = root/(name+".png")
    assets.write_bytes(art)
    before = source.read_bytes()
    output = root/(name+".json")
    r = call(new,"texture-metallic-roughness","--scene",source,"--object","chosen","--png",assets,"--out",output)
    assert r["data_channels"] == "linear_gb" and r["image"] == 1
    assert r["disposition"] == ("appended" if not rows else "replaced")
    assert r["output_bytes"] == output.stat().st_size and r["embedded_bytes"] == len(art)
    assert source.read_bytes() == before and assets.read_bytes() == art
    expected = deepcopy(native)
    expected["images"].append(enc(art))
    expected["objects"][0]["metallic_roughness_texture"] = {"image":1}
    assert json.loads(output.read_bytes()) == expected
    assets.unlink()
    moved = relocated/output.name
    output.rename(moved)
    source = moved
    scalar = deepcopy(native)
    scalar["objects"][0]["material"]["roughness"] = f32(f32(.625)*f32(g/255.))
    scalar["objects"][0]["material"]["metallic"] = f32(f32(.625)*f32(b/255.))
    scalar_path = write(root/("scalar-"+name+".json"),scalar)
    measured = relocated/("render-"+name+".png")
    expected_pic = root/("scalar-"+name+".png")
    for exe,project,pic in ((new,moved,measured),(old,scalar_path,expected_pic)):
        call(exe,"render","--backend","cpu","--scene",project,"--out",pic,"--width","193","--height","127")
    observed = measured.read_bytes()
    assert observed == expected_pic.read_bytes(), name
    cpu.append(observed)
    payloads.append(art)
    rows.append({"variant":name,"rgba":c,"disposition":r["disposition"],"cpu_png_sha256":sha(observed)})
assert cpu[0] == cpu[1] and cpu[1] != cpu[2] and cpu[2] != cpu[3]
glb = root/"separate-role.glb"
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
has_mr = []
for mesh in doc["meshes"]:
    for p in mesh["primitives"]:
        assert "TEXCOORD_0" in p["attributes"]
        mat = doc["materials"][p["material"]]["pbrMetallicRoughness"]
        assert encoded(mat["baseColorTexture"]) == old_png
        assert mat["roughnessFactor"] == mat["metallicFactor"] == .625
        if "metallicRoughnessTexture" in mat:
            has_mr.append(encoded(mat["metallicRoughnessTexture"]))
assert has_mr == [payloads[-1]]
print(json.dumps({"frozen_r104_scalar_cpu_controls":rows,"exact_distinct_glb_mr_png":sha(has_mr[0]),
                  "standalone_after_loose_png_removed":True},ensure_ascii=False,sort_keys=True))
