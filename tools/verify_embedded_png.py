#!/usr/bin/env python3
"""Exercise original embedded PNG preservation and real nearest CPU painting."""
import argparse
import base64
import copy
import hashlib
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("binary",type=Path)
parser.add_argument("--ffmpeg",action="store_true",help="cross-check every output channel via FFmpeg")
parser.add_argument("--proof-dir",type=Path,help="copy the reproducible positive fixtures and images here")
options=parser.parse_args()
BINARY = options.binary.resolve()


def chunk(kind, payload):
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))


def png(width, height, rgba):
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    rows = b"".join(b"\0" + b"".join(bytes(rgba(x, y)) for x in range(width)) for y in range(height))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def parse_chunks(png_bytes):
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    while pos < len(png_bytes):
        length, kind = struct.unpack(">I4s", png_bytes[pos:pos+8])
        yield kind, png_bytes[pos+8:pos+8+length]
        pos += 12 + length


def rgb_pixels(encoded):
    chunks = list(parse_chunks(encoded))
    w, h, depth, color, _, _, interlace = struct.unpack(">IIBBBBB", chunks[0][1])
    assert depth == 8 and color == 2 and not interlace, (w, h, depth, color, interlace)
    raw = zlib.decompress(b"".join(row for kind, row in chunks if kind == b"IDAT"))
    stride = w * 3
    result = bytearray()
    prev = bytearray(stride)
    for i in range(h):
        row = bytearray(raw[i*(stride+1)+1:(i+1)*(stride+1)])
        f = raw[i*(stride+1)]
        for j, x in enumerate(row):
            a = row[j-3] if j >= 3 else 0
            b = prev[j]
            c = prev[j-3] if j >= 3 else 0
            pa, pb, pc = abs(b-c), abs(a-c), abs(a+b-2*c)
            p = a if pa <= pb and pa <= pc else b if pb <= pc else c
            row[j] = (x + (0, a, b, (a+b)//2, p)[f]) & 255
        result.extend(row)
        prev = row
    return w, h, bytes(result)


def fixture(image, modify=None):
    binary = bytearray(struct.pack("<" + "f"*32,
        -1,-1,0, 1,-1,0, 1,1,0, -1,1,0,
        0,0,1, 0,0,1, 0,0,1, 0,0,1,
        0,1, 1,1, 1,0, 0,0))
    binary.extend(struct.pack("<6H", 0,1,2, 0,2,3))
    offset = len(binary)
    binary.extend(image)
    doc = {
        "asset":{"version":"2.0"},
        "buffers":[{"byteLength":len(binary)}],
        "bufferViews":[
            {"buffer":0,"byteLength":48,"target":34962},
            {"buffer":0,"byteOffset":48,"byteLength":48,"target":34962},
            {"buffer":0,"byteOffset":96,"byteLength":32,"target":34962},
            {"buffer":0,"byteOffset":128,"byteLength":12,"target":34963},
            {"buffer":0,"byteOffset":offset,"byteLength":len(image)},
        ],
        "accessors":[
            {"bufferView":0,"componentType":5126,"count":4,"type":"VEC3","min":[-1,-1,0],"max":[1,1,0]},
            {"bufferView":1,"componentType":5126,"count":4,"type":"VEC3"},
            {"bufferView":2,"componentType":5126,"count":4,"type":"VEC2"},
            {"bufferView":3,"componentType":5123,"count":6,"type":"SCALAR"},
        ],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2},"indices":3,"material":0}]}],
        "nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}],"scene":0,
        "materials":[{"pbrMetallicRoughness":{
            "baseColorFactor":[.8,.75,1,.625],"baseColorTexture":{"index":0},
            "roughnessFactor":.6,"metallicFactor":0,
        }}],
        "images":[{"bufferView":4,"mimeType":"image/png"}],
        "textures":[{"source":0,"sampler":0}],
        "samplers":[{"minFilter":9728,"magFilter":9728,"wrapS":10497,"wrapT":10497}],
    }
    if modify:
        modify(doc)
    j = json.dumps(doc, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 4)
    binary.extend(b"\0" * (-len(binary)%4))
    size = 28 + len(j) + len(binary)
    return struct.pack("<4sII",b"glTF",2,size)+struct.pack("<I4s",len(j),b"JSON")+j+struct.pack("<I4s",len(binary),b"BIN\0")+binary


def glb_content(path):
    raw = path.read_bytes()
    jlen, = struct.unpack_from("<I", raw, 12)
    doc = json.loads(raw[20:20+jlen])
    return doc, raw[28+jlen:]


def call(*args, cwd, succeeds=True):
    p = subprocess.run((BINARY,*args), cwd=cwd, capture_output=True)
    if (p.returncode == 0) != succeeds:
        raise AssertionError(f"{args}: exit {p.returncode}; stdout={p.stdout!r}; stderr={p.stderr!r}")
    return json.loads(p.stdout if succeeds else p.stderr)


quad = [(241,14,8,99),(5,238,32,180),(13,27,250,40),(245,238,12,1)]
img = png(4,4,lambda x,y: quad[(y//2)*2+x//2])
with tempfile.TemporaryDirectory() as name:
    d = Path(name)
    (d/"src.glb").write_bytes(fixture(img))
    call("import","--asset","src.glb","--out","scene.json",cwd=d)
    native = json.loads((d/"scene.json").read_text())
    native["camera"] = {"eye":[0,0,3],"target":[0,0,0],"fov_y_deg":45}
    native["light"] = {"direction":[0,0,1],"color":[1,1,1],"intensity":2}
    (d/"scene.json").write_text(json.dumps(native))
    call("render","--scene","scene.json","--width","96","--height","96","--out","paint.png",cwd=d)
    call("export","--scene","scene.json","--out","out.glb",cwd=d)
    pack, body = glb_content(d/"out.glb")
    mat = pack["materials"][0]["pbrMetallicRoughness"]
    assert all(abs(a-b)<1e-6 for a,b in zip(mat["baseColorFactor"],[.8,.75,1,.625])), mat
    tex = pack["textures"][mat["baseColorTexture"]["index"]]
    image = pack["images"][tex["source"]]
    assert image["mimeType"] == "image/png" and "uri" not in image
    v = pack["bufferViews"][image["bufferView"]]
    start = v.get("byteOffset",0)
    assert start % 4 == 0 and body[start:start+v["byteLength"]] == img
    s = pack["samplers"][tex["sampler"]]
    assert s["minFilter"] == s["magFilter"] == 9728
    assert s["wrapS"] == s["wrapT"] == 10497
    call("import","--asset","out.glb","--out","reopened.json",cwd=d)
    reopened = json.loads((d/"reopened.json").read_text())
    reopened["camera"], reopened["light"] = native["camera"], native["light"]
    (d/"reopened.json").write_text(json.dumps(reopened))
    call("render","--scene","reopened.json","--width","96","--height","96","--out","again.png",cwd=d)
    w,h,pixels = rgb_pixels((d/"paint.png").read_bytes())
    assert (w,h,pixels) == rgb_pixels((d/"again.png").read_bytes())
    def rgb(x,y):
        return tuple(pixels[(y*w+x)*3:(y*w+x)*3+3])
    r,g,b,y = (rgb(x,row) for x,row in ((30,30),(65,30),(30,65),(65,65)))
    assert r[0] > max(r[1],r[2])+25 and g[1] > max(g[0],g[2])+25 and b[2] > max(b[0],b[1])+25 and min(y[:2]) > y[2]+25, (r,g,b,y)
    print("cpu quadrants", r,g,b,y, "roundtrip-identical pixels", w*h)
    digest=lambda data:hashlib.sha256(data).hexdigest()
    print("original and exported PNG sha256:",digest(img))
    print("painted RGB24 sha256:",digest(pixels))
    (d/"authored.png").write_bytes(img)
    if options.ffmpeg:
        def decoded(path,fmt):
            return subprocess.run(["ffmpeg","-v","error","-threads","1","-i",str(path),"-f","rawvideo","-pix_fmt",fmt,"-threads","1","pipe:1"],capture_output=True,check=True).stdout
        assert decoded(d/"paint.png","rgb24")==pixels==decoded(d/"again.png","rgb24")
        assert decoded(d/"authored.png","rgba")==b"".join(bytes(quad[(y//2)*2+x//2]) for y in range(4) for x in range(4))
        print("FFmpeg RGB24 and RGBA readbacks agree on all 9,216 output and 16 input pixels")
        assert call("render","--scene","scene.json","--width","96","--height","96","--out","paint.jpg",cwd=d)["format"]=="jpeg"
        jpeg=decoded(d/"paint.jpg","rgb24")
        assert len(jpeg)==len(pixels)
        worst_center=0
        for x,y in ((30,30),(65,30),(30,65),(65,65)):
            i=(y*w+x)*3
            worst_center=max(worst_center,*[abs(a-b) for a,b in zip(jpeg[i:i+3],pixels[i:i+3])])
        assert worst_center<10,worst_center
        print("textured JPEG four reference pixels, max RGB difference from PNG",worst_center)
    # A linear material with no map is an independent reference for each
    # flat quadrant. This also detects applying an sRGB factor or using PNG alpha.
    def linear(c):
        x=c/255
        return x/12.92 if x<=.04045 else ((x+.055)/1.055)**2.4
    for src,(cx,cy) in zip(quad,((30,30),(65,30),(30,65),(65,65))):
        ref=copy.deepcopy(native)
        del ref["images"],ref["objects"][0]["base_color_texture"]
        ref["objects"][0]["material"]["base_color"]=[linear(c)*f for c,f in zip(src,[.8,.75,1])]
        (d/"solid.json").write_text(json.dumps(ref))
        call("render","--scene","solid.json","--width","96","--height","96","--out","solid.png",cwd=d)
        _,_,solid=rgb_pixels((d/"solid.png").read_bytes())
        pos=(cy*w+cx)*3
        assert max(abs(a-b) for a,b in zip(pixels[pos:pos+3],solid[pos:pos+3]))<=1
    print("four linear sRGB × factor reference materials agree within one code value")
    sentinel = b"do not overwrite"
    negatives = {
        "external_uri": (img, lambda p:p["images"][0].update(uri="https://invalid.example/paint.png")),
        "data_uri": (img, lambda p:p["images"][0].update(uri="data:image/png;base64,invalid")),
        "bad_image_view": (img, lambda p:p["images"][0].update(bufferView=500)),
        "bad_texture_source": (img, lambda p:p["textures"][0].update(source=3)),
        "bad_material_texture": (img, lambda p:p["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"].update(index=3)),
        "bad_sampler": (img, lambda p:p["textures"][0].update(sampler=1)),
        "clamp": (img, lambda p:p["samplers"][0].update(wrapT=33071)),
        "linear_filter": (img, lambda p:p["samplers"][0].update(magFilter=9729)),
        "mipmap_filter": (img, lambda p:p["samplers"][0].update(minFilter=9987)),
        "normal_map": (img, lambda p:p["materials"][0].update(normalTexture={"index":0})),
        "metallic_map_uv1":(img, lambda p:p["materials"][0]["pbrMetallicRoughness"].update(metallicRoughnessTexture={"index":0,"texCoord":1})),
        "transform": (img, lambda p:p["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"].update(extensions={"KHR_texture_transform":{"offset":[.5,.5]}})),
        "vertex_color": (img, lambda p:p["meshes"][0]["primitives"][0]["attributes"].update(COLOR_0=1)),
        "double_sided":(img, lambda p:p["materials"][0].update(doubleSided=True)),
        "apng": (img[:33]+chunk(b"acTL",struct.pack(">II",2,0))+img[33:],None),
        "truncated":(img[:-4],None),
        "trailing":(img+b"trailing",None),
        "checksum":(img[:-1]+bytes([img[-1]^1]),None),
        "encoded_budget":(img+b"0"*(768*1024),None),
        "total_texels":(png(512,512,lambda x,y:quad[0]),lambda p:p.update(images=p["images"]*5)),
        "table_cap":(img,lambda p:p.update(images=p["images"]*17)),
        "mime": (img, lambda p:p["images"][0].update(mimeType="image/jpeg")),
        "uv_missing": (img, lambda p:p["meshes"][0]["primitives"][0]["attributes"].pop("TEXCOORD_0")),
        "uv_slot": (img, lambda p:p["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"].update(texCoord=1)),
        "alpha": (img, lambda p:p["materials"][0].update(alphaMode="BLEND")),
        "oversized": (png(1025,2,lambda x,y:quad[0]), None),
        "corrupt_png": (img[:33] + b"\xff"*10 + img[43:], None),
    }
    for name, (bad_image, transform) in negatives.items():
        (d/"bad.glb").write_bytes(fixture(bad_image, transform))
        (d/"stay.json").write_bytes(sentinel)
        actual = call("import","--asset","bad.glb","--out","stay.json",cwd=d,succeeds=False)
        assert actual["error"]["code"] in {"invalid_texture","unsupported_texture","texture_budget"},(name,actual)
        assert (d/"stay.json").read_bytes() == sentinel
    trace_mask=copy.deepcopy(native)
    trace_mask["objects"][0]["base_color_texture"]["alpha_cutoff"]=0.5
    (d/"trace-mask.json").write_text(json.dumps(trace_mask))
    gpu_mask=copy.deepcopy(trace_mask)
    gpu_mask["objects"][0]["geometry"]["uv"][0]=[256,0]
    (d/"gpu-mask.json").write_text(json.dumps(gpu_mask))
    for cmd, name, args in [("trace","trace-mask.json",["--denoise"]),("render","gpu-mask.json",["--backend","gpu"])]:
        (d/"stay.png").write_bytes(sentinel)
        err = call(cmd,"--scene",name,"--width","16","--height","16","--out","stay.png",*args,cwd=d,succeeds=False)
        assert err["error"]["code"] == "unsupported_texture_backend", err
        assert (d/"stay.png").read_bytes() == sentinel
    for fmt,args in [
        ("stay.UsDa",("export",)),
        ("stay.StL",("export",)),
        ("stay.exr",("trace","--denoise","--exr","--width","16","--height","16")),
        ("stay.hdr",("trace","--denoise","--hdr","--width","16","--height","16")),
    ]:
        (d/fmt).write_bytes(sentinel)
        name="trace-mask.json" if args[0]=="trace" else "scene.json"
        err=call(*args,"--scene",name,"--out",fmt,cwd=d,succeeds=False)
        assert err["error"]["code"]=="unsupported_texture_backend",(fmt,err)
        assert (d/fmt).read_bytes()==sentinel
    invalid_native={
      "missing_image":lambda v:v["objects"][0]["base_color_texture"].update(image=5),
      "factor":lambda v:v["objects"][0]["base_color_texture"].update(alpha_factor=-.2),
      "uv":lambda v:v["objects"][0]["geometry"].update(uv=[]),
      "image":lambda v:v.update(images=[base64.b64encode(img[:-4]).decode()]),
      "image_budget":lambda v:v.update(images=[base64.b64encode(negatives["total_texels"][0]).decode()]*5),
    }
    for name,edit in invalid_native.items():
        v=copy.deepcopy(native);edit(v)
        (d/"bad.json").write_text(json.dumps(v))
        (d/"stay.glb").write_bytes(sentinel)
        err=call("export","--scene","bad.json","--out","stay.glb",cwd=d,succeeds=False)
        assert err["error"]["code"] in {"invalid_texture","unsupported_texture","texture_budget"},(name,err)
        assert (d/"stay.glb").read_bytes()==sentinel
    print("sentinel preserved for", len(negatives)+5+len(invalid_native), "texture, native, and backend refusals")
    # Two nodes/one image and the implicit sampler; re-export canonicalizes to
    # explicit nearest/repeat without duplicating data for instances.
    def shared(p):
        p.pop("samplers");p["textures"][0].pop("sampler")
        p["nodes"].append({"mesh":0,"translation":[2,0,0]})
        p["scenes"][0]["nodes"].append(1)
    (d/"shared.glb").write_bytes(fixture(img,shared))
    call("import","--asset","shared.glb","--out","shared.json",cwd=d)
    ns=json.loads((d/"shared.json").read_text())
    assert len(ns["images"])==1 and all(o["base_color_texture"]["image"]==0 for o in ns["objects"])
    call("export","--scene","shared.json","--out","shared-out.glb",cwd=d)
    js,_=glb_content(d/"shared-out.glb")
    assert len(js["images"])==len(js["textures"])==1 and len(js["meshes"])==2
    print("two mesh instances retained one encoded and one decoded source")
    # Named point-bend baking must leave the other, textured object intact.
    project=Path(__file__).resolve().parents[1]
    call("import","--asset","src.glb","--scene",project/"examples/human.scene.json","--out","mixed.json",cwd=d)
    call("apply","--scene","mixed.json","--commands",project/"examples/human-nose.commands.json","--out","mixed-bent.json",cwd=d)
    saved=(d/"mixed-bent.json").read_bytes()
    report=call("export","--scene","mixed-bent.json","--actor","adult_manikin","--bake-point-bend","nose","--out","mixed-baked.glb",cwd=d)
    assert "point_bend_bake" in report and (d/"mixed-bent.json").read_bytes()==saved
    combined,bb=glb_content(d/"mixed-baked.glb")
    assert len(combined["meshes"])>=3 and len(combined["images"])==1
    bindings=[i for i,m in enumerate(combined["materials"]) if "baseColorTexture" in m["pbrMetallicRoughness"]]
    assert len(bindings)==1
    prims=[pr for mesh in combined["meshes"] for pr in mesh["primitives"] if pr["material"]==bindings[0]]
    assert len(prims)==1 and "TEXCOORD_0" in prims[0]["attributes"]
    iv=combined["bufferViews"][combined["images"][0]["bufferView"]]
    assert bb[iv["byteOffset"]:iv["byteOffset"]+iv["byteLength"]]==img
    print("named nose bake and textured backdrop coexist; only backdrop references the original PNG")
    if options.proof_dir:
        options.proof_dir.mkdir(parents=True,exist_ok=True)
        for n in ("authored.png","src.glb","scene.json","paint.png","out.glb","reopened.json","again.png","shared-out.glb"):
            shutil.copyfile(d/n,options.proof_dir/n)
