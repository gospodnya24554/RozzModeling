#!/usr/bin/env python3
"""Actual GLB/glTF import parity and independently ordered native mesh/CPU/export wires."""
import argparse
import base64
import itertools
import json
from pathlib import Path
import struct
import tempfile
import zlib

import verify_static_vertex_colors as legacy

R138="c75df10f5163d442235137ac7f793381a362a37c1ceb9e2b4f6c439ed26c391d"
FORMAT={5121:"B",5123:"H",5125:"I",5126:"f"}
WIDTH={"SCALAR":1,"VEC2":2,"VEC3":3,"VEC4":4}
PLY=[(-.875,-.625,0.),(.875,-.625,0.),(.875,.625,0.),(-.875,.625,0.)]
UV=[(0.,0.),(1.,0.),(1.,1.),(0.,1.)]
NORMAL=(0.,0.,1.)
REGULAR=[0,1,2,0,2,3]
CAMERA=legacy.CAMERA
LIGHT=legacy.LIGHT
MAT={"baseColorFactor":[.75,.625,.5,1.],"roughnessFactor":.5,"metallicFactor":.25}
U8,U16,U32,F=5121,5123,5125,5126
BAKE="--bake-base-color-uv-transform"
LINEAR="--preserve-linear-base-color"


def png(normal=False):
    def chunk(name,body):
        return struct.pack(">I",len(body))+name+body+struct.pack(">I",zlib.crc32(name+body))
    top,bottom = ((138,124,254,116,139,248),(126,134,249,140,126,247)) if normal else (
        (180,36,64,32,140,96),(62,78,190,195,146,69))
    rows=b"\0"+bytes(top)+b"\0"+bytes(bottom)
    return (b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">II5B",2,2,8,2,0,0,0))
            +chunk(b"IDAT",zlib.compress(rows))+chunk(b"IEND",b""))


def pack(vals,components):
    vals=list(vals)
    return struct.pack("<"+components*len(vals),*vals)


def digest(blob):
    return legacy.sha(blob)


def fixture(points, ids, *, component=U16, mode=4, flat=False, uv=None, uv_unorm=False,
            scale=(1.,1.,1.), translation=(0.,0.,0.), tex=None, textual=False):
    """Emit the raw standard wire independently, with nonzero index accessor offsets."""
    views, accs, body=[],[],bytearray()
    def view(payload,target=None):
        body.extend(b"\0"*(-len(body)%4))
        v=dict(buffer=0,byteOffset=len(body),byteLength=len(payload))
        if target:
            v["target"]=target
        views.append(v)
        body.extend(payload)
        return len(views)-1
    def add(rows,columns,kind,role,normalized=False,offset=0):
        rows=list(rows)
        data=pack(itertools.chain.from_iterable(rows),FORMAT[kind])
        v=view(b"\xdb"*offset+data,role)
        a=dict(bufferView=v,count=len(rows),componentType=kind,type=columns)
        if normalized:
            a["normalized"]=True
        if offset:
            a["byteOffset"]=offset
        accs.append(a)
        return len(accs)-1
    p=add(points,"VEC3",F,34962)
    accs[p].update(min=list(map(min,zip(*points))),max=list(map(max,zip(*points))))
    attrs={"POSITION":p}
    if not flat:
        attrs["NORMAL"]=add([NORMAL]*len(points),"VEC3",F,34962)
    if uv is not None:
        attrs["TEXCOORD_0"]=add(uv,"VEC2",U16 if uv_unorm else F,34962,uv_unorm)
    primitive=dict(attributes=attrs,mode=mode,material=0)
    if ids is not None:
        off={U8:1,U16:2,U32:4}[component]
        primitive["indices"]=add(((x,) for x in ids),"SCALAR",component,34963,offset=off)
    node=dict(mesh=0,name="pinned-index-room")
    if scale!=(1.,1.,1.):
        node["scale"]=scale
    if translation!=(0.,0.,0.):
        node["translation"]=translation
    mat=dict(pbrMetallicRoughness=dict(MAT))
    doc=dict(asset=dict(version="2.0"),scene=0,scenes=[dict(nodes=[0])],nodes=[node],
             meshes=[dict(primitives=[primitive])],materials=[mat],
             bufferViews=views,accessors=accs)
    if tex:
        doc["images"]=[dict(bufferView=view(png(tex=="normal")),mimeType="image/png")]
        doc["textures"]=[dict(source=0,sampler=0)]
        ft=9729 if tex=="linear" else 9728
        doc["samplers"]=[dict(minFilter=ft,magFilter=ft,wrapS=10497,wrapT=10497)]
        if tex=="normal":
            attrs["TANGENT"]=add([(1.,0.,0.,1.)]*len(points),"VEC4",F,34962)
            mat["normalTexture"]=dict(index=0,scale=.5)
        else:
            binding=dict(index=0)
            mat["pbrMetallicRoughness"]["baseColorTexture"]=binding
            if tex=="bake":
                ext="KHR_texture_transform"
                doc["extensionsUsed"]=[ext]
                binding["extensions"]={ext:dict(offset=[.25,-.125],scale=[.5,1.125])}
    doc["buffers"]=[dict(byteLength=len(body))]
    if textual:
        doc["buffers"][0]["uri"]="data:application/gltf-buffer;base64,"+base64.b64encode(body).decode()
        return legacy.compact(doc)
    return doc,body


def rows_for(d, body, slot):
    a=d["accessors"][slot];v=d["bufferViews"][a["bufferView"]]
    code=FORMAT[a["componentType"]]
    width=WIDTH[a["type"]]*struct.calcsize(code)
    start=v.get("byteOffset",0)+a.get("byteOffset",0)
    step=v.get("byteStride",width)
    assert a.get("byteOffset",0)+(a["count"]-1)*step+width<=v["byteLength"]
    return b"".join(body[start+j*step:start+j*step+width] for j in range(a["count"]))


def decode(blob,textual):
    if textual:
        d=json.loads(blob); uri=d["buffers"][0]["uri"]
        assert uri.startswith("data:application/gltf-buffer;base64,")
        return d,base64.b64decode(uri.split(",",1)[1],validate=True)
    return legacy.read_glb(blob)


def source_oracle(blob,textual,tex):
    """Read actual source records; compare binary32 P/N/UV and exact topology independently."""
    d,body=decode(blob,textual)
    node=d["nodes"][0];p=d["meshes"][0]["primitives"][0];a=p["attributes"]
    pos=list(struct.iter_unpack("<3f",rows_for(d,body,a["POSITION"])))
    if "indices" in p:
        idxa=d["accessors"][p["indices"]]
        ids=[t[0] for t in struct.iter_unpack("<"+FORMAT[idxa["componentType"]],rows_for(d,body,p["indices"]))]
        kind=idxa["componentType"]
    else:
        ids=list(range(len(pos)));kind=None
    mode=p.get("mode",4)
    if mode==4:
        tris=list(zip(*[iter(ids)]*3,strict=True))
    else:
        slide=list(zip(ids,ids[1:],ids[2:]))
        if mode==5:
            tris=[(b,a,c) if k%2 else (a,b,c) for k,(a,b,c) in enumerate(slide)]
        else:
            tris=list(zip(itertools.repeat(ids[0],len(ids)-2),ids[1:],ids[2:]))
    scale=node.get("scale",(1.,1.,1.)); transl=node.get("translation",(0.,0.,0.))
    if scale[0]*scale[1]*scale[2]<0:
        tris=[(x,z,y) for x,y,z in tris]
    flat="NORMAL" not in a
    flattened=[i for tri in tris for i in tri]
    active=sorted(set(ids))
    ordered=flattened if flat else active
    rank={i:j for j,i in enumerate(ordered)}
    remapped=list(range(len(ordered))) if flat else [rank[i] for i in flattened]
    local=[tuple(p*s for p,s in zip(pos[i],scale,strict=True)) for i in ordered]
    world=[tuple(p+t for p,t in zip(row,transl,strict=True)) for row in local]
    # Hand fixtures have an audited authored +Z (or exactly planar CCW if flat).
    if flat:
        for i,j,k in tris:
            a0,b0,c0 = (tuple(x*s for x,s in zip(pos[q],scale,strict=True)) for q in (i,j,k))
            assert (b0[0]-a0[0])*(c0[1]-a0[1])-(b0[1]-a0[1])*(c0[0]-a0[0])>0,(i,j,k)
    normals=[NORMAL]*len(ordered)
    expected=dict(input_elements=len(ids),input_component=kind,mode=mode,triangle_count=len(tris),
        input_pos_rows=len(pos),unique_referenced_rows=len(active),native_p=pack(itertools.chain.from_iterable(local),"f"),
        p=pack(itertools.chain.from_iterable(world),"f"),n=pack(itertools.chain.from_iterable(normals),"f"),
        i=remapped,object_origin=list(transl),flat=flat)
    if "TEXCOORD_0" in a:
        uv_role=a["TEXCOORD_0"]; uraw=rows_for(d,body,uv_role)
        uvs=list(struct.iter_unpack("<2H" if d["accessors"][uv_role].get("normalized") else "<2f",uraw))
        if d["accessors"][uv_role].get("normalized"):
            uvs=[(u/65535,v/65535) for u,v in uvs]
        if tex=="bake":
            uvs=[(.25+u*.5,-.125+v*1.125) for u,v in uvs]
        expected["uv"]=pack((x for i in ordered for x in uvs[i]),"f")
    if tex:
        expected["image"]=png(tex=="normal")
    return expected


def dense(side=128):
    p=[((x-side//2)/64,(y-side//2)/64,((x*3+y*5)%7-3)/512)
       for y in range(side) for x in range(side)]
    coords=[(257*x,257*y) for y in range(side) for x in range(side)]
    i=[]
    for y in range(side-1):
        for x in range(side-1):
            k=y*side+x
            i.extend([k,k+1,k+side+1,k,k+side+1,k+side])
    return p,i,coords


def sparse():
    p=[(-.25,-.125,0.)]*70003
    dense8,i,_=dense(8)
    # A non-monotone source ordering, including U32-only indices.
    ids=[((j*193+65719)%70003) for j in range(len(dense8))]
    assert len(set(ids))==len(ids) and max(ids)>65535
    for j,(x,y,z) in zip(ids,dense8,strict=True):
        p[j]=(8*x,8*y,z)
    return p,[ids[j] for j in i]*197


def fixtures():
    p,i,uv=dense()
    yield "dense-u16-list",fixture(p,i,uv=uv,uv_unorm=True),False,None,()
    p,i=sparse()
    yield "sparse-u32-list",fixture(p,i,component=U32),False,None,()
    strip=[0,1,3,2]
    yield "authored-u8-strip-mirrored",fixture(PLY,strip,component=U8,mode=5,uv=UV,
                                             scale=(-1.25,.75,1.),translation=(.125,.0625,-.125)),False,None,()
    fan_points=[(0.,0.,0.),*PLY]
    yield "flat-u8-fan-closed",fixture(fan_points,[0,1,2,3,4,1],component=U8,mode=6,flat=True,
                                       translation=(-.125,0.,.0625)),False,None,()
    yield "implicit-list-flat",fixture([PLY[x] for x in REGULAR],None,flat=True),False,None,()
    yield "implicit-strip-authored",fixture([PLY[x] for x in strip],None,mode=5),False,None,()
    yield "implicit-fan-flat",fixture(fan_points,None,mode=6,flat=True),False,None,()
    yield "nearest-embedded-glb",fixture(PLY,REGULAR,uv=UV,tex="nearest"),False,"nearest",()
    yield "normal-tangent-embedded-glb",fixture(PLY,REGULAR,uv=UV,tex="normal"),False,"normal",()
    yield "linear-embedded-text-gltf",fixture(PLY,REGULAR,uv=UV,tex="linear",textual=True),True,"linear",(LINEAR,)
    yield "baked-transform-glb",fixture(PLY,REGULAR,uv=UV,tex="bake"),False,"bake",(BAKE,)
    yield "geometry-text-gltf",fixture(PLY,REGULAR,textual=True),True,None,()


def inspect_export(path,oracle):
    d,b=legacy.read_glb(path.read_bytes());p=d["meshes"][0]["primitives"][0]
    attrs=p["attributes"]
    for semantic,key in (("POSITION","p"),("NORMAL","n"),("TEXCOORD_0","uv")):
        if key in oracle:
            assert d["accessors"][attrs[semantic]]["componentType"]==F
            raw=rows_for(d,b,attrs[semantic])
            # Premultiplication/cancellation may choose either exact zero
            # sign in these analytic fixtures. Raw bytes still compare across ELFs.
            expected=oracle[key]
            if raw!=expected:
                assert list(struct.iter_unpack("<f",raw))==list(struct.iter_unpack("<f",expected)),semantic
        else:
            assert semantic not in attrs
    a=d["accessors"][p["indices"]]
    ordered=[t[0] for t in struct.iter_unpack("<"+FORMAT[a["componentType"]],rows_for(d,b,p["indices"]))]
    assert ordered==oracle["i"]
    pr=d["materials"][p["material"]]["pbrMetallicRoughness"]
    assert all(pr[k]==v for k,v in MAT.items())
    if "image" in oracle:
        im,=d["images"];view=d["bufferViews"][im["bufferView"]]
        at=view.get("byteOffset",0)
        assert b[at:at+view["byteLength"]]==oracle["image"]
    return {"glb":digest(path.read_bytes()),"p_n_i":[digest(rows_for(d,b,attrs[k])) for k in ("POSITION","NORMAL")]
            +[digest(rows_for(d,b,p["indices"]))],
            "uv":digest(rows_for(d,b,attrs["TEXCOORD_0"])) if "TEXCOORD_0" in attrs else None}


def accepted(exe, work, source_blob, oracle, name, suffix, flags, tag, *, allocator=None):
    orig=work/f"{tag}-{name}{suffix}";orig.write_bytes(source_blob)
    before=work/f"{tag}-{name}-before.scene.json"
    rec=legacy.run(exe,["import","--asset",orig,*flags,"--out",before])
    assert orig.read_bytes()==source_blob
    assert (rec["import"]["vertices"],rec["import"]["triangles"]) == (len(oracle["p"])//12,oracle["triangle_count"]),rec
    data=before.read_bytes();doc=json.loads(data);one,=doc["objects"]
    geo=one["geometry"]
    assert one["position"]==oracle["object_origin"]
    assert geo["indices"]==oracle["i"] and pack(itertools.chain.from_iterable(geo["positions"]),"f")==oracle["native_p"]
    if oracle["flat"]:
        assert not geo.get("normals")
    else:
        assert pack(itertools.chain.from_iterable(geo["normals"]),"f")==oracle["n"]
    if "uv" in oracle:
        assert pack(itertools.chain.from_iterable(geo["uv"]),"f")==oracle["uv"]
    if allocator:
        allocator(exe,orig,flags,oracle,tag,name,data)
    if LINEAR in flags:
        conflict=legacy.run(exe,["import","--asset",orig,*flags,"--out",before],failure={"output_conflict"})
        assert conflict["error"]["path"]==str(before)
    else:
        # Ordinary import has historically accepted an existing destination.
        repeat=legacy.run(exe,["import","--asset",orig,*flags,"--out",before])
        assert repeat["import"]==rec["import"]
    assert orig.read_bytes()==source_blob and before.read_bytes()==data
    orig.unlink()
    cold=work/"cold without original assets";cold.mkdir(exist_ok=True)
    end=cold/f"{tag}-{name}.scene.json";before.rename(end)
    export=cold/f"{tag}-{name}.glb"
    legacy.run(exe,["inspect","--scene",end])
    legacy.run(exe,["export","--scene",end,"--out",export])
    row=inspect_export(export,oracle)
    if name not in ("dense-u16-list","sparse-u32-list"):
        text=cold/f"{tag}-{name}.gltf"
        legacy.run(exe,["export","--scene",end,"--out",text])
        row["selfcontained_gltf"]=digest(text.read_bytes())
        text.unlink()
    frame=cold/f"{tag}-{name}.png"
    doc["camera"],doc["light"]=CAMERA,LIGHT
    fixed=cold/f"{tag}-{name}-fixed.scene.json";fixed.write_bytes(legacy.compact(doc))
    legacy.run(exe,["render","--scene",fixed,"--backend","cpu","--width",legacy.DIM[0],
                    "--height",legacy.DIM[1],"--out",frame])
    row.update(input=digest(source_blob),native=digest(data),png=digest(frame.read_bytes()),
               rgb8=digest(legacy.rgb_png(frame)),receipt=rec["import"])
    row.update({k:oracle[k] for k in ("input_elements","input_component","input_pos_rows",
                                    "unique_referenced_rows","mode","triangle_count","flat")})
    for file in (end,export,frame,fixed):
        file.unlink()
    return row


def refusals():
    def changed(name, mutate, *, c=U16, ids=REGULAR, mode=4, unused=False, code="invalid_glb", path="indices"):
        points=PLY+[(-.125,-.125,0.)] if unused else PLY
        d,b=fixture(points,ids,component=c,mode=mode)
        p=d["meshes"][0]["primitives"][0];a=d["accessors"][p["indices"]];v=d["bufferViews"][a["bufferView"]]
        at=v["byteOffset"]+a["byteOffset"]
        mutate(d,b,p,a,v,at)
        return name,legacy.write_glb(d,b),code,path
    def last(d,b,p,a,v,at,value):
        k=FORMAT[a["componentType"]];w=struct.calcsize(k)
        struct.pack_into("<"+k,b,at+w*(a["count"]-1),value)
    for c,m in [(U8,255),(U16,65535),(U32,4294967295)]:
        yield changed(f"reserved-max-{c}",lambda *args:last(*args,m),c=c)
        yield changed(f"outside-position-{c}",lambda *args:last(*args,4),c=c)
    yield changed("early-outside-before-late-reserved",lambda d,b,p,a,v,at:
                  (struct.pack_into("<H",b,at,4),last(d,b,p,a,v,at,65535)))
    yield changed("unused-nonfinite-position",lambda d,b,*_:struct.pack_into("<I",b,48,0x7fc00000),
                  unused=True,path="POSITION")
    yield changed("index-refusal-before-unused-nonfinite",lambda d,b,p,a,v,at:
                  (struct.pack_into("<I",b,48,0x7fc00000),last(d,b,p,a,v,at,65535)),unused=True)
    yield changed("list-invalid-count",lambda *args:None,ids=[0,1,2,3])
    yield changed("strip-invalid-count",lambda *args:None,ids=[0,1],mode=5)
    yield changed("fan-invalid-count",lambda *args:None,ids=[0,1],mode=6)
    yield changed("unknown-mode",lambda *args:None,mode=2,code="unsupported_glb",path="primitives.mode")
    yield changed("index-view-too-short",lambda d,b,p,a,v,at:v.update(byteLength=v["byteLength"]-1))
    yield changed("index-stride-illegal",lambda d,b,p,a,v,at:v.update(byteStride=4))
    yield changed("index-misaligned",lambda d,b,p,a,v,at:a.update(byteOffset=1))
    yield changed("index-wrong-target",lambda d,b,p,a,v,at:v.update(target=34962))
    yield changed("index-component-normalized",lambda d,b,p,a,v,at:a.update(normalized=True),code="unsupported_glb")
    yield changed("sparse-accessor-still-unsupported",lambda d,b,p,a,v,at:a.update(sparse=dict(count=1)),
                  code="unsupported_glb",path="accessors.sparse")
    yield changed("index-buffer-oob",lambda d,b,p,a,v,at:v.update(byteLength=len(b)),path="bufferViews")
    def append_bad(d,b,p,a,v,at):
        blob=bytes(b[at:at+2*a["count"]-2])+b"\xff\xff"
        b.extend(b"\0"*(-len(b)%4)); off=len(b);b.extend(blob)
        d["buffers"][0]["byteLength"]=len(b)
        d["bufferViews"].append(dict(buffer=0,byteOffset=off,byteLength=len(blob),target=34963))
        d["accessors"].append(dict(bufferView=len(d["bufferViews"])-1,componentType=U16,count=a["count"],type="SCALAR"))
        d["meshes"][0]["primitives"].append(dict(p,indices=len(d["accessors"])-1))
    yield changed("late-primitive-does-not-publish",append_bad)


def run(baseline,candidate,work,allocator=None):
    report=dict(baseline=digest(baseline.read_bytes()),candidate=digest(candidate.read_bytes()) if candidate else None,
                cases={},refusals={})
    for name,value,textual,tex,flags in fixtures():
        wire=value if textual else legacy.write_glb(*value)
        suffix=".gltf" if textual else ".glb"
        expected=source_oracle(wire,textual,tex)
        old=accepted(baseline,work,wire,expected,name,suffix,flags,"baseline",allocator=allocator if name in
                     ("dense-u16-list","sparse-u32-list") else None)
        if candidate:
            new=accepted(candidate,work,wire,expected,name,suffix,flags,"candidate",allocator=allocator if name in
                         ("dense-u16-list","sparse-u32-list") else None)
            assert old==new,(name,old,new)
        report["cases"][name]=old
    for name,blob,code,path in refusals():
        asset=work/(name+".glb");asset.write_bytes(blob)
        tried=work/(name+".scene.json")
        prev=None
        for exe in [baseline]+([candidate] if candidate else []):
            result=legacy.run(exe,["import","--asset",asset,"--out",tried],failure={code})
            assert result["error"]["path"]==path and asset.read_bytes()==blob and not tried.exists(),(name,result)
            if prev:
                assert result==prev,(name,result,prev)
            prev=result
        report["refusals"][name]=prev["error"]
    assert report["refusals"]["early-outside-before-late-reserved"]["message"]=="index is outside POSITION accessor"
    assert report["refusals"]["index-refusal-before-unused-nonfinite"]["message"]=="maximum component value is reserved in glTF"
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",type=Path,required=True)
    parser.add_argument("--candidate",type=Path)
    parser.add_argument("--candidate-sha256")
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    base=a.baseline.resolve(strict=True)
    assert digest(base.read_bytes())==R138
    cand=a.candidate.resolve(strict=True) if a.candidate else None
    if cand:
        assert digest(cand.read_bytes())==a.candidate_sha256!=R138
    with tempfile.TemporaryDirectory(prefix="rozz-glb-index-replay-") as tmp:
        report=run(base,cand,Path(tmp))
    with a.out.open("x",encoding="utf-8",newline="\n") as out:
        out.write(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print("actual GLB replay profiles",len(report["cases"]),"typed guards",len(report["refusals"]),"candidate",report["candidate"])


if __name__=="__main__":
    main()
