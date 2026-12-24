#!/usr/bin/env python3
"""Independent CLI/pixel/wire gate for the narrow first static FLOAT RGB import."""
import argparse
import base64
import binascii
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import zlib

POSITIONS = [(-.75, -.625, -.1875), (.75, -.625, .125), (.75, .625, -.25),
             (-.75, .625, .25), (.0625, -.0625, .1875)]
RGB = [(.9375, .125, .125), (.125, .9375, .125), (.125, .125, .9375),
       (.9375, .9375, .125), (.21875, .125, .6875)]
NORMALS = [(0., 0., 1.)] * len(POSITIONS)
INDICES = [0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4]
CAMERA = {"eye":[0., .0625, 2.75], "target":[0., .0625, 0.], "fov_y_deg":40.}
LIGHT = {"direction":[-.25, .75, .75], "color":[1., 1., 1.], "intensity":2.}
DIM = (192, 128)
FROZEN = {
    "R115":"2d95a3e059f41db2ffdcc8e95253549594a658bb9450c23cc3fb91d496611dc5",
    "R116":"5bbb524a928c3488e744c603b149401ed20d10213a8cef74a35f6e2b35198a15",
}


def compact(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()


def glb(variant):
    accessors, views, body = [], [], bytearray()

    def add(rows, fmt, typ, role, bounds=None):
        data = b"".join(struct.pack("<" + fmt, *row) for row in rows)
        body.extend(b"\0" * (-len(body) % 4))
        v = len(views)
        views.append(dict(buffer=0, byteLength=len(data), byteOffset=len(body), target=role))
        body.extend(data)
        a = dict(bufferView=v, componentType=5126 if fmt.endswith("f") else 5123,
                 count=len(rows), type=typ)
        if bounds:
            a.update(min=bounds[0], max=bounds[1])
        accessors.append(a)
        return len(accessors) - 1

    p = add(POSITIONS, "3f", "VEC3", 34962,
            [list(map(min, zip(*POSITIONS))), list(map(max, zip(*POSITIONS)))])
    n = add(NORMALS, "3f", "VEC3", 34962)
    idx = add([(i,) for i in INDICES], "H", "SCALAR", 34963)
    attrs = dict(POSITION=p, NORMAL=n)
    if variant != "plain":
        rows = RGB if variant == "colored" else RGB[2:] + RGB[:2]
        attrs["COLOR_0"] = add(rows, "3f", "VEC3", 34962)
    body.extend(b"\0" * (-len(body) % 4))
    doc = dict(asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=[0])],
               nodes=[dict(mesh=0)], meshes=[dict(primitives=[
                   dict(attributes=attrs, material=0, indices=idx, mode=4)])],
               materials=[dict(pbrMetallicRoughness=dict(baseColorFactor=[.75, .625, .5, 1.],
                                                            roughnessFactor=.5, metallicFactor=.25))],
               buffers=[dict(byteLength=len(body))], bufferViews=views, accessors=accessors)
    wire = compact(doc)
    wire += b" " * (-len(wire) % 4)
    return (struct.pack("<4sIII4s", b"glTF", 2, 28+len(wire)+len(body), len(wire), b"JSON")
            + wire + struct.pack("<I4s", len(body), b"BIN\0") + body)

FLAG = "--preserve-vertex-colors"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_glb(data):
    a,b,c,n,kind = struct.unpack_from("<4sIII4s",data)
    assert (a,b,c,kind)==(b"glTF",2,len(data),b"JSON")
    m,chunk = struct.unpack_from("<I4s",data,20+n)
    assert chunk==b"BIN\0" and len(data)==28+n+m
    return json.loads(data[20:20+n]),data[28+n:]


def write_glb(d, body):
    t = compact(d); t+=b" "*(-len(t)%4)
    body = bytes(body)+b"\0"*(-len(body)%4)
    return (struct.pack("<4sIII4s",b"glTF",2,28+len(t)+len(body),len(t),b"JSON")+t+
            struct.pack("<I4s",len(body),b"BIN\0")+body)


def rgb_png(path):
    """The actual CPU PNG profile; decode its bounded 192×128 RGB8 plane."""
    data=path.read_bytes()
    assert data[:8]==b"\x89PNG\r\n\x1a\n" and len(data)<1<<20
    parts=[]
    at=8
    seen_header=False
    while at<len(data):
        length,kind=struct.unpack_from(">I4s",data,at)
        assert at+12+length<=len(data)
        chunk=data[at+8:at+8+length]
        crc=struct.unpack_from(">I",data,at+8+length)[0]
        assert binascii.crc32(kind+chunk)==crc
        at+=12+length
        if kind==b"IHDR":
            assert not seen_header and (len(chunk),struct.unpack(">II5B",chunk))==(13,(*DIM,8,2,0,0,0))
            seen_header=True
        elif kind==b"IDAT":
            assert seen_header
            parts.append(chunk)
        elif kind==b"IEND":
            assert not chunk and at==len(data)
            break
        else:
            assert kind[0]&32
    else:
        raise AssertionError("missing IEND")
    width,height=DIM
    row_size=3*width
    expected=(row_size+1)*height
    decoder=zlib.decompressobj()
    raw=decoder.decompress(b"".join(parts),expected+1)
    assert len(raw)==expected and decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail
    prior=bytearray(row_size)
    pixels=bytearray()
    for y in range(height):
        at=y*(row_size+1)
        mode=raw[at]
        row=bytearray(raw[at+1:at+1+row_size])
        assert mode<=4
        for i in range(row_size):
            a=row[i-3] if i>=3 else 0
            b=prior[i]
            c=prior[i-3] if i>=3 else 0
            if mode==1:
                prediction=a
            elif mode==2:
                prediction=b
            elif mode==3:
                prediction=(a+b)//2
            elif mode==4:
                p=a+b-c
                pa,pb,pc=abs(p-a),abs(p-b),abs(p-c)
                prediction=a if pa<=pb and pa<=pc else b if pb<=pc else c
            else:
                prediction=0
            row[i]=(row[i]+prediction)&255
        pixels.extend(row)
        prior=row
    return bytes(pixels)


def budget_fixture(sides, color):
    """Independent large regular triangle patches; every index/row is used."""
    d=dict(asset=dict(version="2.0"),scene=0,scenes=[dict(nodes=[])],
           nodes=[],meshes=[],materials=[dict(pbrMetallicRoughness=dict(
               baseColorFactor=[.75,.625,.5,1.],roughnessFactor=.5,metallicFactor=.25))],
           accessors=[],bufferViews=[])
    body=bytearray()

    def attr(data,count,shape,ct,target):
        body.extend(b"\0"*(-len(body)%4))
        v=len(d["bufferViews"])
        d["bufferViews"].append(dict(buffer=0,byteOffset=len(body),byteLength=len(data),target=target))
        body.extend(data)
        a=len(d["accessors"])
        d["accessors"].append(dict(bufferView=v,componentType=ct,count=count,type=shape))
        return a

    for side, rgb in zip(sides,color,strict=True):
        offset = len(d["meshes"])/8
        pos=bytearray()
        for y in range(side):
            for x in range(side):
                pos.extend(struct.pack("<3f",x/256,y/256,offset))
        n=side*side
        p=attr(pos,n,"VEC3",5126,34962)
        d["accessors"][p].update(min=[0.,0.,offset],max=[(side-1)/256,(side-1)/256,offset])
        normals=attr(struct.pack("<3f",0.,0.,1.)*n,n,"VEC3",5126,34962)
        attrs=dict(POSITION=p,NORMAL=normals)
        if rgb:
            attrs["COLOR_0"]=attr(struct.pack("<3f",.1875,.5,.75)*n,n,"VEC3",5126,34962)
        faces=bytearray()
        for y in range(side-1):
            for x in range(side-1):
                i=y*side+x
                faces.extend(struct.pack("<6H",i,i+1,i+side+1,i,i+side+1,i+side))
        ii=attr(faces,len(faces)//2,"SCALAR",5123,34963)
        part=len(d["meshes"])
        d["scenes"][0]["nodes"].append(part)
        d["nodes"].append(dict(mesh=part))
        d["meshes"].append(dict(primitives=[dict(attributes=attrs,indices=ii,material=0)]))
    body.extend(b"\0"*(-len(body)%4))
    d["buffers"]=[dict(byteLength=len(body))]
    return write_glb(d,body)


def access(d, b, slot):
    a=d["accessors"][slot];v=d["bufferViews"][a["bufferView"]]
    cols={"SCALAR":1,"VEC3":3}[a["type"]]
    width={5121:1,5123:2,5125:4,5126:4}[a["componentType"]]*cols
    step=v.get("byteStride",width)
    start=v.get("byteOffset",0)+a.get("byteOffset",0)
    assert (a["count"]-1)*step+width+a.get("byteOffset",0)<=v["byteLength"]
    return b"".join(b[i:i+width] for i in range(start,start+a["count"]*step,step))


def row_data(d,b):
    batches=[]
    for node in d["scenes"][d.get("scene",0)]["nodes"]:
        m=d["meshes"][d["nodes"][node]["mesh"]]
        for p in m["primitives"]:
            rows={}
            assert p.get("mode",4)==4
            for name,a in p["attributes"].items():
                assert d["accessors"][a]["componentType"]==5126 and not d["accessors"][a].get("normalized")
                rows[name]=access(d,b,a)
            idx=d["accessors"][p["indices"]]["componentType"]
            rows["INDICES"]=[x[0] for x in struct.iter_unpack({5121:"<B",5123:"<H",5125:"<I"}[idx],
                                                             access(d,b,p["indices"]))]
            rows["PBR"]=d["materials"][p["material"]]["pbrMetallicRoughness"]
            batches.append(rows)
    return batches


def run(binary, args, cwd=None, *, failure=None):
    run=subprocess.run([binary,*map(str,args)], cwd=cwd, timeout=60, capture_output=True)
    stream=run.stdout if not run.returncode else run.stderr
    if not stream:
        raise AssertionError((args,run.returncode,run.stderr))
    rec=json.loads(stream)
    if failure:
        assert run.returncode!=0 and rec["error"]["code"] in failure,(args,rec)
    else:
        assert run.returncode==0 and rec["ok"] is True,(args,rec)
    return rec


def source_raw(variant):
    d,b=read_glb(glb("colored" if variant=="precision" else variant))
    if variant!="precision":
        return d,b
    c=d["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"]
    at=d["bufferViews"][d["accessors"][c]["bufferView"]]["byteOffset"]
    b=bytearray(b)
    # Lossless wire including signed zero and tiny float values, no need to
    # infer their presence from 8-bit RGB pixels.
    struct.pack_into("<III",b,at,0x80000000,0x00000001,0x3f000001)
    return d,b


def geometry_native(path, source_rows):
    doc=json.loads(path.read_bytes())
    assert len(doc["objects"])==len(source_rows)
    for o,r in zip(doc["objects"],source_rows,strict=True):
        g=o["geometry"]
        assert o["position"]==[0.,0.,0.]
        assert g["kind"]=="mesh_compact_rgb"
        for key,source in (("positions","POSITION"),("normals","NORMAL"),("rgb_f32le","COLOR_0")):
            assert base64.b64decode(g[key],validate=True)==r[source],key
        pref,encoded=g["indices"].split(":")
        assert pref=="u16le" and list(x[0] for x in struct.iter_unpack("<H",base64.b64decode(encoded)))==r["INDICES"]
        m=o["material"]; p=r["PBR"]
        assert (m["base_color"],m["roughness"],m["metallic"])==(p["baseColorFactor"][:3],p["roughnessFactor"],p["metallicFactor"])
    return doc


def prove(candidate, frozen, output, bo):
    source_dir=output/"disposable source"
    relocated=output/"native projects without original assets"
    source_dir.mkdir();relocated.mkdir()
    report={"baseline":FROZEN["R116"],"candidate":sha(candidate.read_bytes()),"checks":{},"refusals":{}}
    retained={}
    for variant in ("colored","permuted","precision"):
        d,b=source_raw(variant)
        original=write_glb(d,b)
        asset=source_dir/(variant+".glb")
        asset.write_bytes(original)
        model=source_dir/(variant+".scene.json")
        raw=run(candidate,["import","--asset",asset,FLAG,"--out",model])
        assert raw["scope"]=="static_vertex_rgb" and raw["vertex_color_rows"]==5
        assert raw["import"]["vertices"]==5 and raw["import"]["triangles"]==4 and not raw["import"]["warnings"]
        assert model.stat().st_size<=2*1024*1024
        expected=row_data(d,b)
        model_doc=geometry_native(model,expected)
        assert asset.read_bytes()==original
        clobber=run(candidate,["import","--asset",asset,FLAG,"--out",model],failure={"output_conflict"})
        assert model_doc==json.loads(model.read_bytes())
        move=relocated/(variant+".scene.json")
        model.rename(move)
        # Native open calls are executed in the relocation directory; source
        # leaf is removed, only the real canonical self-contained project remains.
        asset.unlink()
        summary=run(candidate,["inspect","--scene",move.name],relocated)
        fixed=relocated/(variant+".fixed.scene.json")
        model_doc["camera"],model_doc["light"]=CAMERA,LIGHT
        fixed.write_bytes(compact(model_doc))
        for suffix in ("glb","gltf"):
            out=relocated/(variant+"-roundtrip."+suffix)
            run(candidate,["export","--scene",move.name,"--out",out],relocated)
            if suffix=="glb":
                ex,wire=read_glb(out.read_bytes())
            else:
                ex=json.loads(out.read_bytes())
                uri=ex["buffers"][0]["uri"]
                assert uri.startswith("data:application/gltf-buffer;base64,")
                wire=base64.b64decode(uri.split(",",1)[1],validate=True)
            assert row_data(ex,wire)==expected
        img=relocated/(variant+".png")
        run(candidate,["render","--scene",fixed.name,"--backend","cpu","--width",DIM[0],"--height",DIM[1],"--out",img],relocated)
        retained[variant]=sha(img.read_bytes())
        report["checks"][variant]={"native_sha256":sha(move.read_bytes()),"cpu_rgb_artifact_sha256":retained[variant],
            "exact_COLOR_0_static_RGB_bits":sha(expected[0]["COLOR_0"]),"counts_after_relocation":summary["geometry"],
            "output_conflict_code":clobber["error"]["code"],"glb_and_gltf_exact_roles":True}
    assert len(set(retained.values()))==3
    a,b=[rgb_png(relocated/(v+".png")) for v in ("colored","permuted")]
    changed=sum(x!=y for x,y in zip(struct.iter_unpack("BBB",a),struct.iter_unpack("BBB",b),strict=True))
    assert changed>256, changed
    report["fixed_frame_color_permutation_changed_pixels"]=changed

    # Real unflagged controls: uncolored and discarded-color versions retain
    # prior scene, render and warning strings. Compare stable receipt fields.
    for name in ("plain","colored"):
        asset=source_dir/("legacy-"+name+".glb")
        asset.write_bytes(glb(name))
        stats=[]
        outputs=[]
        renders=[]
        exports=[]
        for tag,exe in (("frozen",frozen),("candidate",candidate)):
            model=relocated/(f"legacy-{name}-{tag}.scene.json")
            rec=run(exe,["import","--asset",asset,"--out",model])
            outputs.append(sha(model.read_bytes()))
            stats.append(rec["import"])
            fixed=relocated/(f"legacy-{name}-{tag}.fixed.scene.json")
            plain=json.loads(model.read_bytes());plain["camera"],plain["light"]=CAMERA,LIGHT
            fixed.write_bytes(compact(plain))
            png=relocated/(f"legacy-{name}-{tag}.png")
            g=relocated/(f"legacy-{name}-{tag}.glb")
            run(exe,["render","--scene",fixed,"--backend","cpu","--width",DIM[0],"--height",DIM[1],"--out",png])
            run(exe,["export","--scene",fixed,"--out",g])
            renders.append(sha(rgb_png(png)))
            exports.append(sha(g.read_bytes()))
        assert outputs[0]==outputs[1] and stats[0]==stats[1] and renders[0]==renders[1] and exports[0]==exports[1]
        report["checks"]["legacy-"+name]={"native_sha256":outputs[0],"pixels_sha256":renders[0],
                                           "export_sha256":exports[0],"import_receipt":stats[0]}
        if name=="plain":
            r=run(candidate,["import","--asset",asset,FLAG,"--out",output/"reject-plain.json"],
                  failure={"unsupported_vertex_color"})
            assert not (output/"reject-plain.json").exists()
            report["refusals"]["opt_in_missing_color"]=r["error"]["code"]

    def refuse(label,args,out, codes):
        r=run(candidate,args,failure=codes)
        assert not out.exists()
        report["refusals"][label]=r["error"]

    d,b=source_raw("precision")
    a=d["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"]
    at=d["bufferViews"][d["accessors"][a]["bufferView"]]["byteOffset"]
    def modify_rgb(doc, wire, value):
        struct.pack_into("<I",wire,at,value)
    for tag,mod,code in [
        ("nan",lambda doc,wire:modify_rgb(doc,wire,0x7fc00000),"invalid_vertex_color"),
        ("out_of_range",lambda doc,wire:modify_rgb(doc,wire,0x3f800001),"invalid_vertex_color"),
        ("negative",lambda doc,wire:modify_rgb(doc,wire,0xbf000000),"invalid_vertex_color"),
        ("rgba",lambda doc,wire:doc["accessors"][a].__setitem__("type","VEC4"),"unsupported_vertex_color"),
        ("count",lambda doc,wire:doc["accessors"][a].__setitem__("count",4),"invalid_vertex_color"),
        ("extra_role",lambda doc,wire:doc["meshes"][0]["primitives"][0]["attributes"].__setitem__("COLOR_1",a),"unsupported_vertex_color"),
        ("blend",lambda doc,wire:doc["materials"][0].__setitem__("alphaMode","BLEND"),"unsupported_vertex_color"),
        ("double_sided",lambda doc,wire:doc["materials"][0].__setitem__("doubleSided",True),"unsupported_vertex_color"),
        ("extension",lambda doc,wire:doc["nodes"][0].__setitem__("extensions",{}),"unsupported_vertex_color"),
    ]:
        d,b=source_raw("precision");b=bytearray(b)
        mod(d,b)
        f=source_dir/(tag+".glb");f.write_bytes(write_glb(d,b))
        out=output/(tag+".json")
        refuse(tag,["import","--asset",f,FLAG,"--out",out],out,{code})

    for name,sides,colors,code in [
        ("aggregate_color_rows",[129,129],[True,True],"vertex_color_budget"),
        ("framed_native_json_capacity",[2,225],[True,False],"budget_exceeded"),
    ]:
        asset=source_dir/(name+".glb")
        asset.write_bytes(budget_fixture(sides,colors))
        dst=output/(name+".scene.json")
        refuse(name,["import","--asset",asset,FLAG,"--out",dst],dst,{code})

    model=relocated/"colored.scene.json"
    for fmt in ("obj","ply","stl","usda"):
        out=output/("discard."+fmt)
        refuse(fmt,["export","--scene",model,"--out",out],out,{"unsupported_vertex_color_backend"})
    for id,args,ext in [
        ("gpu",["render","--backend","gpu"],".png"),
        ("trace",["trace"],".png"),
        ("trace-progressive",["trace-progressive"],".png"),
        ("pack-indexed",["pack-indexed"],".rzim"),
    ]:
        dest=output/(id+ext)
        refuse(id,[*args,"--scene",model,"--out",dest],dest,{"unsupported_vertex_color_backend"})

    alias=source_dir/"alias.json"
    same_asset=source_dir/"legacy-colored.glb"
    alias.hardlink_to(same_asset)
    prior=alias.read_bytes()
    r=run(candidate,["import","--asset",same_asset,FLAG,"--out",alias],failure={"output_conflict"})
    assert prior==alias.read_bytes()==same_asset.read_bytes()
    report["refusals"]["hardlink_alias"]=r["error"]
    if bo:
        target=output/"bo-needs-sidedness.json"
        refuse("unaltered_baked_bo_material_contract",["import","--asset",bo,FLAG,"--out",target],
               target,{"unsupported_vertex_color"})
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine",type=Path,required=True)
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--bo",type=Path,help="optional exact offline Bo reference (expected refusal: doubleSided:true)")
    a=p.parse_args()
    base=a.baseline.resolve(strict=True)
    assert sha(base.read_bytes())==FROZEN["R116"]
    out=a.out.resolve();out.mkdir()
    report=prove(a.engine.resolve(strict=True),base,out,a.bo.resolve(strict=True) if a.bo else None)
    (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print("live exact R117 vertex RGB witnesses:",len(report["checks"]),
          "guards:",len(report["refusals"]), "PNG-permutation pixels:",report.get("fixed_frame_color_permutation_changed_pixels"))

if __name__=="__main__":
    main()
