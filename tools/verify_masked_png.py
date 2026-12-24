#!/usr/bin/env python3
"""Verify CPU MASK using real foreground holes, receiver shadows, and GLB/native round trips."""
import argparse, base64, binascii, json, math, struct, subprocess, tempfile, zlib
from pathlib import Path

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument("binary",type=Path)
ap.add_argument("template",type=Path,help="src.glb from verify_embedded_png.py --proof-dir")
ap.add_argument("--expect-refusal",action="store_true",help="assert OPAQUE-only baseline rejects MASK")
ap.add_argument("--ply",action="store_true",help="also check geometry-only PLY rejection on an integrated candidate")
ap.add_argument("--wave",action="store_true",help="replay named static and animated Wave baking with a separate MASK backdrop")
ap.add_argument("--gltf",action="store_true",help="also replay the self-contained textual glTF round trip")
ap.add_argument("--compact",action="store_true",help="also compare a canonical MASK mesh_compact scene to the ordinary authoring form")
ap.add_argument("--proof-dir",type=Path)
opt=ap.parse_args()
BIN=opt.binary.resolve()
N=161
ALPHA=[255,254,0,128] # starts at the PNG/glTF upper left
COLOR=[.8,.13,.04]
CAM={"eye":[0,0,6],"target":[0,0,0],"fov_y_deg":48}
LIGHT={"direction":[2.5,0,1],"color":[1,1,1],"intensity":4}
CENTERS=[(-.5,.5),(.5,.5),(-.5,-.5),(.5,-.5)]
def chunk(kind,data):
    return struct.pack(">I",len(data))+kind+data+struct.pack(">I",binascii.crc32(kind+data))
def image(alpha=ALPHA,trns=False):
    color=2 if alpha is None else 6
    rows=b"".join(b"\0"+b"".join(bytes([255,255,255] if alpha is None else [255,255,255,alpha[y*2+x]]) for x in range(2)) for y in range(2))
    return (b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",2,2,8,color,0,0,0))
           +(chunk(b"tRNS",struct.pack(">HHH",255,255,255)) if trns else b"")
           +chunk(b"IDAT",zlib.compress(rows))+chunk(b"IEND",b""))
PNG=image()


def unpack(path):
    raw=path.read_bytes(); jlen,=struct.unpack_from("<I",raw,12)
    return json.loads(raw[20:20+jlen]),raw[28+jlen:]
def build(path,factor,cutoff,img=PNG,change=None):
    j,bin=unpack(opt.template)
    # Preserve authored geometry from the known opaque UV fixture, replacing only
    # its terminal PNG view and the material. Refuse a differently structured template.
    assert len(j["images"])==len(j["materials"])==len(j["textures"])==1
    view=j["bufferViews"][j["images"][0]["bufferView"]]
    assert view["byteOffset"]+view["byteLength"] == j["buffers"][0]["byteLength"]
    binary=bin[:view["byteOffset"]]+img
    view["byteLength"]=len(img);j["buffers"][0]["byteLength"]=len(binary)
    m=j["materials"][0];m["alphaMode"]="MASK"
    if cutoff is not None:m["alphaCutoff"]=cutoff
    m["pbrMetallicRoughness"].update(baseColorFactor=COLOR+[factor],roughnessFactor=.8,metallicFactor=0)
    if change:change(j)
    jbin=json.dumps(j,separators=(",",":")).encode();jbin+=b" "*(-len(jbin)%4);binary+=b"\0"*(-len(binary)%4)
    path.write_bytes(struct.pack("<4sII",b"glTF",2,28+len(jbin)+len(binary))+struct.pack("<I4s",len(jbin),b"JSON")+jbin+struct.pack("<I4s",len(binary),b"BIN\0")+binary)
def cli(*args,deny=False):
    p=subprocess.run([BIN,*map(str,args)],capture_output=True)
    if bool(p.returncode)!=deny:raise AssertionError((args,p.returncode,p.stdout,p.stderr))
    return json.loads(p.stderr if deny else p.stdout)
def quad(name,x0,y0,x1,y1,z,color):
    return {"id":name,"position":[0,0,0],"material":{"base_color":color,"roughness":.8,"metallic":0},
      "geometry":{"kind":"mesh","positions":[[x0,y0,z],[x1,y0,z],[x1,y1,z],[x0,y1,z]],"normals":[[0,0,1]]*4,"indices":[0,1,2,0,2,3]}}
def ref_world(bits):
    objs=[quad("receiver",-4,-2.5,4,2.5,-.8,[.23,.24,.26])]
    for i,((x,y),show) in enumerate(zip(CENTERS,bits)):
        if show:objs.append(quad(f"front{i}",x-.5,y-.5,x+.5,y+.5,0,COLOR))
    return {"version":1,"objects":objs,"camera":CAM,"light":LIGHT}
def read_png(path):
    p=subprocess.run(["ffmpeg","-v","error","-threads","1","-i",str(path),"-pix_fmt","rgb24","-f","rawvideo","-threads","1","pipe:1"],capture_output=True,check=True)
    assert len(p.stdout)==3*N*N
    return p.stdout
def render(d,name,world):
    f=d/(name+".json"); f.write_text(json.dumps(world));img=d/(name+".png")
    cli("render","--scene",f,"--width",N,"--height",N,"--out",img)
    return read_png(img)
def probes(rgb):
    result=[]
    for shadow in (False,True):
        for x,y in CENTERS:
            # A ray from the foreground opposite the sun hits receiver z=-.8
            # after moving two metres left. All shadow probes avoid the front plane.
            z=0
            if shadow: x-=2;z=-.8
            half=(6-z)*math.tan(math.radians(24))
            col=round(N/2*(1+x/half)-.5);row=round(N/2*(1-y/half)-.5)
            i=3*(row*N+col);result.append(tuple(rgb[i:i+3]))
    return result
def diff(a,b):return max(abs(x-y) for x,y in zip(a,b))
def run(d):
    allp=probes(render(d,"all",ref_world([1]*4)));none=probes(render(d,"holes",ref_world([0]*4)))
    seps=[diff(a,b) for a,b in zip(allp,none)]
    assert min(seps)>10,(allp,none,seps)
    print("solid-vs-open independently measured channel separations: front",seps[:4],"receiver shadows",seps[4:])
    for name,factor,cutoff,bits,img in [
        ("factor",.5,.5,[1,0,0,0],PNG),
        ("default",1,None,[1,1,0,1],PNG),
        ("zero",1,0,[1,1,1,1],PNG),
        ("over_one",1,1.25,[0,0,0,0],PNG),
        ("rgb",.5,.5,[1,1,1,1],image(None)),
    ]:
        src=d/(name+".glb");build(src,factor,cutoff,img)
        expected=probes(render(d,name+"-reference",ref_world(bits)))
        for i,keep in enumerate(bits*2):
            assert diff(expected[i],allp[i] if keep else none[i])<=3,(name,i,keep,expected[i],allp[i],none[i])
        native=d/(name+"-actual.json")
        if opt.expect_refusal:
            native.write_bytes(b"previous project")
            err=cli("import","--asset",src,"--out",native,deny=True)
            assert err["error"]["code"]=="unsupported_texture" and native.read_bytes()==b"previous project",err
            print(name,"reference bits",bits,"current rejection verified; NOT implemented")
            continue
        cli("import","--asset",src,"--out",native)
        js=json.loads(native.read_text()); js.update(camera=CAM,light=LIGHT)
        js["objects"].append(ref_world([])["objects"][0])
        worst=0
        for label in ["native","reopened"]:
            actual=probes(render(d,name+"-"+label,js))
            worst=max(worst,*[diff(a,r) for a,r in zip(actual,expected)])
            assert actual==expected,(name,label,actual,expected)
            if label=="native":
                f=d/(name+"-native.json");out=d/(name+"-roundtrip.glb")
                cli("export","--scene",f,"--out",out)
                doc,body=unpack(out)
                m=[m for m in doc["materials"] if m.get("alphaMode")=="MASK"]
                assert len(m)==1 and m[0].get("alphaCutoff",.5)==(.5 if cutoff is None else cutoff)
                p=m[0]["pbrMetallicRoughness"]; assert p["baseColorFactor"][3]==factor
                t=doc["textures"][p["baseColorTexture"]["index"]]
                v=doc["bufferViews"][doc["images"][t["source"]]["bufferView"]]
                start=v.get("byteOffset",0); assert body[start:start+v["byteLength"]]==img
                cli("import","--asset",out,"--out",native)
                js=json.loads(native.read_text());js.update(camera=CAM,light=LIGHT)
        print(name,"holes/receiver shadow probe error max",worst,"/255; original image and mask retained")
    if opt.expect_refusal:
        return
    # A transparency key is unsupported for MASK, not a removal of the
    # pre-existing OPAQUE route which ignores linear alpha coverage.
    key=image(None,trns=True)
    build(d/"opaque-key.glb",1,None,key,lambda j:j["materials"][0].update(alphaMode="OPAQUE"))
    cli("import","--asset",d/"opaque-key.glb","--out",d/"opaque-key.json")
    cli("export","--scene",d/"opaque-key.json","--out",d/"opaque-key-out.glb")
    doc,body=unpack(d/"opaque-key-out.glb"); view=doc["bufferViews"][doc["images"][0]["bufferView"]]
    assert doc["materials"][0].get("alphaMode","OPAQUE")=="OPAQUE"
    assert body[view["byteOffset"]:view["byteOffset"]+view["byteLength"]]==key
    sentinel=b"the previous export"
    bad=[
        ("negative cutoff", -.1, PNG, None),
        ("nonfinite cutoff",1e39,PNG,None),
        ("keyed tRNS PNG",.5,image(None,trns=True),None),
        ("untextured mask",.5,PNG,lambda j:j["materials"][0]["pbrMetallicRoughness"].pop("baseColorTexture")),
        ("blend mode",.5,PNG,lambda j:j["materials"][0].update(alphaMode="BLEND")),
    ]
    for name,cutoff,img,change in bad:
        p=d/"bad.glb";build(p,1,cutoff,img,change)
        out=d/"previous.json";out.write_bytes(sentinel)
        err=cli("import","--asset",p,"--out",out,deny=True)
        assert err["error"]["code"] in ("unsupported_texture","invalid_texture","invalid_glb"),(name,err)
        assert out.read_bytes()==sentinel,name
    shared=d/"factor-native.json"
    gpu_out_of_range=d/"gpu-mask-other-uv.json"
    large=json.loads(shared.read_text())
    large["objects"][0]["geometry"]["uv"][0]=[256,0]
    gpu_out_of_range.write_text(json.dumps(large))
    typed=[
        ("out.png",("render","--backend","gpu","--width",16,"--height",16)),
        ("out.png",("trace","--denoise","--width",16,"--height",16)),
        ("out.exr",("trace","--denoise","--exr","--width",16,"--height",16)),
        ("out.hdr",("trace","--denoise","--hdr","--width",16,"--height",16)),
        ("out.USDA",("export",)),
        ("out.StL",("export",)),
    ]
    if opt.ply:typed.append(("out.PLY",("export",)))
    for name,args in typed:
        out=d/name;out.write_bytes(sentinel)
        err=cli(*args,"--scene",gpu_out_of_range if "--backend" in args else shared,"--out",out,deny=True)
        assert err["error"]["code"]=="unsupported_texture_backend",(name,err)
        assert out.read_bytes()==sentinel,name
    for n,cutoff in [("negative",-1),("explicit null",None),("overflow",1e39)]:
        scene=json.loads(shared.read_text());scene["objects"][0]["base_color_texture"]["alpha_cutoff"]=cutoff
        p=d/"bad-native.json";p.write_text(json.dumps(scene));out=d/"keep.glb";out.write_bytes(sentinel)
        err=cli("export","--scene",p,"--out",out,deny=True)
        assert err["error"]["code"] in ("invalid_texture","invalid_json"),(n,err)
        assert out.read_bytes()==sentinel,n
    print("atomic refusals",len(bad)+len(typed)+3,"including invalid bindings and unsupported exporters/backends")
    if opt.gltf:
        text=d/"factor-text.gltf"
        cli("export","--scene",shared,"--out",text)
        doc=json.loads(text.read_text())
        prefix="data:application/gltf-buffer;base64,"
        buf=doc["buffers"][0]
        assert buf["uri"].startswith(prefix)
        body=base64.b64decode(buf["uri"][len(prefix):],validate=True)
        assert len(body)==buf["byteLength"]
        m=[m for m in doc["materials"] if m.get("alphaMode")=="MASK"]
        assert len(m)==1 and m[0]["alphaCutoff"]==.5
        p=m[0]["pbrMetallicRoughness"];assert p["baseColorFactor"][3]==.5
        tex=doc["textures"][p["baseColorTexture"]["index"]]
        im=doc["images"][tex["source"]]
        assert im["mimeType"]=="image/png" and "uri" not in im
        v=doc["bufferViews"][im["bufferView"]]
        assert body[v["byteOffset"]:v["byteOffset"]+v["byteLength"]]==PNG
        native=d/"factor-text.json"
        cli("import","--asset",text,"--out",native)
        js=json.loads(native.read_text());js.update(camera=CAM,light=LIGHT)
        color=render(d,"factor-from-text",js)
        assert color==read_png(d/"factor-reopened.png")
        print("textual glTF retained original MASK PNG, cutoff/factor, and exact 161 × 161 CPU frame")
    if opt.compact:
        compact=json.loads(shared.read_text())
        mesh=compact["objects"][0]["geometry"]
        assert mesh["kind"]=="mesh" and len(mesh["normals"])==len(mesh["positions"])==len(mesh["uv"])==4
        for key in ("positions","normals"):
            mesh[key]=base64.b64encode(b"".join(struct.pack("<fff",*p) for p in mesh[key])).decode()
        mesh["indices"]="u16le:"+base64.b64encode(b"".join(struct.pack("<H",i) for i in mesh["indices"])).decode()
        mesh["kind"]="mesh_compact"
        assert render(d,"factor-compact",compact)==read_png(d/"factor-native.png")
        exported=d/"factor-compact.glb"
        cli("export","--scene",d/"factor-compact.json","--out",exported)
        assert exported.read_bytes()==(d/"factor-roundtrip.glb").read_bytes()
        print("mesh_compact UV, cutoff, and original image retained; entire CPU frame and exported GLB match bit-for-bit")
    if opt.wave:
        project=Path(__file__).resolve().parents[1]
        merged=d/"human-plus-mask.json";bent=d/"human-plus-mask-bent.json"
        cli("import","--asset",d/"factor.glb","--scene",project/"examples/human.scene.json","--out",merged)
        cli("apply","--scene",merged,"--commands",project/"examples/human-nose.commands.json","--out",bent)
        baseline=bent.read_bytes()
        option=("--actor","adult_manikin","--bake-point-bend","nose","--scene",bent)
        stat=d/"human-mask-static.glb"
        cli("export",*option,"--out",stat)
        glb,body=unpack(stat)
        material=[m for m in glb["materials"] if m.get("alphaMode")=="MASK"]
        assert len(material)==1 and material[0]["alphaCutoff"]==.5
        slot=material[0]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        view=glb["bufferViews"][glb["images"][glb["textures"][slot]["source"]]["bufferView"]]
        assert body[view["byteOffset"]:view["byteOffset"]+view["byteLength"]]==PNG
        wave=d/"human-mask-wave.glb"
        result=cli("export-animation",*option,"--clip","wave","--fps","12","--out",wave)
        assert "point_bend_bake" in result
        anim,_=unpack(wave)
        assert len(anim["skins"])==len(anim["animations"])==len(anim["meshes"])==1
        assert len(anim["skins"][0]["joints"])==163 and not anim.get("images")
        assert bent.read_bytes()==baseline
        print("named nose static GLB retained mapped backdrop; Wave exported only its 163-joint actor with native bytes untouched")

if opt.proof_dir:
    d=opt.proof_dir.resolve();d.mkdir(parents=True,exist_ok=True);run(d)
else:
    with tempfile.TemporaryDirectory() as t:run(Path(t))
