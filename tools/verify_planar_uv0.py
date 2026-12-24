#!/usr/bin/env python3
"""Independent real-CLI oracle for one deterministic automatically projected UV0 chart."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import zlib

OLD = "db2f1580038d21ed3c0490724304525eadd0339bdd8da894b2b667994017ab11"
CMD = "project-planar-uv0"
POINTS_2D = [(0.,0.),(4.,0.),(3.,2.),(.5,2.)]
UV_FWD = [(0.,0.),(1.,0.),(.75,.5),(.125,.5)]
UV_REVERSE = [(0.,.5),(1.,.5),(.75,0.),(.125,0.)]
UV_TIE = [(0.,1.),(0.,0.),(.5,.25),(.5,.875)]
INDICES = [0,1,2,0,2,3]
BACK = [0,2,1,0,3,2]
TINT = {"base_color":[.68,.64,.59],"roughness":.82,"metallic":0.0}
PAINT = {"base_color":[1.,1.,1.],"roughness":.86,"metallic":0.0}
KEEP = b"old destination bytes; never replaced\n"
LIMIT = 2*1024*1024


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data, separators=(",",":"), ensure_ascii=False))
    return path


def scene(points, indices=INDICES, normals=None, keep=True, *, origin=(.125,-.25,.5)):
    mesh={"kind":"mesh","positions":points,"indices":indices}
    if normals is not None:
        mesh["normals"]=normals
    objects=[{"id":"карта","position":origin,"geometry":mesh,"material":PAINT}]
    if keep:
        objects.append({"id":"untouched","position":[2.4,-.54,-1.7],
                        "geometry":{"kind":"box","size":[.61,.39,.33]},"material":TINT})
    return {"version":1,"camera":{"eye":[2.,2.,7.],"target":[0.,.1,0.],"fov_y_deg":49.},
            "light":{"direction":[.27,.55,.79],"color":[1.,.95,.89],"intensity":2.4},
            "objects":objects}


def project_inputs():
    q=POINTS_2D
    # Deliberately varying authored shading, including the sign of a component on a stored unit normal.
    normals=[[-0.,0.,1.],[0.,.6,.8],[.6,0.,.8],[0.,-.6,.8]]
    xy=[(u-2,v-1,.125) for u,v in q]
    tilted=[(u-2,v-1,.125+u*.125+v*.25) for u,v in q]
    tolerable=xy[:-1]+[(*xy[-1][:2],xy[-1][2]+2**-20)]
    return {
        "authored-xy":(scene(xy,normals=normals),UV_FWD,"z",False),
        "reversed-xy":(scene(xy,BACK),UV_REVERSE,"z",True),
        "yz":(scene([(.25,u-2,v-1) for u,v in q]),UV_FWD,"x",False),
        "zx":(scene([(v-1,.375,u-2) for u,v in q]),UV_FWD,"y",False),
        "tilted":(scene(tilted),UV_FWD,"z",False),
        "exact-axis-tie":(scene([(u-2,v-1,u) for u,v in q]),UV_TIE,"x",True),
        "within-plane-limit":(scene(tolerable),UV_FWD,"z",False),
    }


def call(exe, *args, good=True):
    done=subprocess.run([str(exe),*map(str,args)],check=False,capture_output=True,timeout=40)
    assert (done.returncode==0)==good,(args,done.returncode,done.stdout,done.stderr)
    assert not (done.stderr if good else done.stdout), (args,done.stdout,done.stderr)
    return json.loads(done.stdout if good else done.stderr)


def decode_glb(path):
    raw=path.read_bytes()
    signature,version,count=struct.unpack_from("<4sII",raw)
    assert (signature,version,count)==(b"glTF",2,len(raw))
    jlen,jkind=struct.unpack_from("<I4s",raw,12)
    assert jkind==b"JSON" and jlen%4==0
    h=20+jlen
    size,kind=struct.unpack_from("<I4s",raw,h)
    assert kind==b"BIN\0" and size%4==0 and h+8+size==len(raw)
    doc=json.loads(raw[20:h])
    payload=raw[h+8:]
    assert len(doc["buffers"])==1 and doc["buffers"][0]["byteLength"]==size

    def rows(index):
        a=doc["accessors"][index]
        view=doc["bufferViews"][a["bufferView"]]
        assert view["buffer"]==0 and "sparse" not in a and not a.get("normalized",False)
        count=a["count"]
        components={"SCALAR":1,"VEC2":2,"VEC3":3}[a["type"]]
        c=a["componentType"]
        fmt={5123:"H",5125:"I",5126:"f"}[c]
        width=struct.calcsize("<"+fmt*components)
        stride=view.get("byteStride",width)
        start=view.get("byteOffset",0)+a.get("byteOffset",0)
        end=view.get("byteOffset",0)+view["byteLength"]
        assert stride>=width and count>0 and start+(count-1)*stride+width<=end<=len(payload)
        items=[payload[start+i*stride:start+i*stride+width] for i in range(count)]
        return c,items,[struct.unpack("<"+fmt*components,b) for b in items]

    pieces=[]
    for mesh in doc["meshes"]:
        [p]=mesh["primitives"]
        attrs=p["attributes"]
        assert p["mode"]==4 and not (set(attrs)-{"POSITION","NORMAL","TEXCOORD_0"})
        cp,pb,ps=rows(attrs["POSITION"])
        cn,nb,ns=rows(attrs["NORMAL"])
        ci,ib,indices=rows(p["indices"])
        assert cp==cn==5126 and ci in (5123,5125) and len(pb)==len(nb)
        if "TEXCOORD_0" in attrs:
            ct,ub,uv=rows(attrs["TEXCOORD_0"])
            assert ct==5126 and len(ub)==len(pb)
        else:
            ub,uv=None,None
        pieces.append(dict(positions=ps,normals=ns,indices=[i[0] for i in indices],uv=uv,
                           pn_index_words=(b"".join(pb),b"".join(nb),b"".join(ib)),
                           uv_words=None if ub is None else b"".join(ub)))
    return doc,pieces


def words(rows):
    return b"".join(struct.pack("<"+"f"*len(row),*row) for row in rows)


def positive_orientation(p):
    u=p["uv"]
    assert u and all(0<=a<=1 for q in u for a in q)
    index=p["indices"]
    for i in range(0,len(index),3):
        a,b,c=(u[k] for k in index[i:i+3])
        assert (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])>0


def export(exe, source, out):
    call(exe,"export","--scene",source,"--out",out)
    return decode_glb(out)


def png_bytes():
    def chunk(tag, data):
        return struct.pack(">I",len(data))+tag+data+struct.pack(">I",zlib.crc32(tag+data))
    cells=[(247,24,46),(37,240,65),(32,76,250),(238,74,201),
           (235,186,35),(42,211,217),(46,31,231),(244,235,223)]
    scan=b"".join(b"\0"+b"".join(bytes(cells[y*4+i]) for i in range(4)) for y in range(2))
    return (b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",4,2,8,2,0,0,0))+
            chunk(b"sRGB",b"\0")+chunk(b"IDAT",zlib.compress(scan))+chunk(b"IEND",b""))


def manual_fixture(directory, edit, chart):
    native=write(directory/"native.json",edit)
    hand=copy.deepcopy(edit)
    hand["objects"][0]["geometry"]["uv"]=chart
    manual=write(directory/"manual.json",hand)
    return native,manual


def before_after(exe, room, edit, chart, label, apply):
    source,manual=manual_fixture(room,edit,chart)
    source_bytes=source.read_bytes()
    manual_bytes=manual.read_bytes()
    d0,a=export(exe,source,room/"before.glb")
    d1,b=export(exe,manual,room/"hand-authored.glb")
    assert len(a)==len(b) and d0["materials"]==d1["materials"]
    assert all(x["pn_index_words"]==y["pn_index_words"] for x,y in zip(a,b,strict=True))
    assert a[0]["uv"] is None and b[0]["uv_words"]==words(chart)
    assert all(x["uv_words"]==y["uv_words"] for x,y in zip(a[1:],b[1:],strict=True))
    assert a[0]["indices"]==edit["objects"][0]["geometry"]["indices"]
    positive_orientation(b[0])
    typed_normals=edit["objects"][0]["geometry"].get("normals")
    if typed_normals is not None:
        assert words(typed_normals)==a[0]["pn_index_words"][1]
    d=room/"new.json"
    call(exe,"render","--scene",source,"--backend","cpu","--width",137,"--height",83,"--out",room/"before.png")
    call(exe,"render","--scene",manual,"--backend","cpu","--width",137,"--height",83,"--out",room/"manual.png")
    assert (room/"before.png").read_bytes()==(room/"manual.png").read_bytes()
    if apply:
        name,axis,reflect=label
        report=call(exe,CMD,"--scene",source,"--object","карта","--out",d)
        assert report["ok"] and report["command"]==CMD and report["object"]=="карта"
        assert (report["axis"],report["reflected_v"],report["vertices"],report["triangles"])==(
            axis,reflect,len(chart),len(a[0]["indices"])//3),report
        # Native JSON uses shortest f32 spellings, unlike the independent
        # input's Python f64 decimal spellings (notably the near-plane case).
        # Compare actual persisted serializer values, then exact GLB words.
        canonical_manual=call(exe,"inspect","--scene",manual)["scene"]
        assert read(d)==canonical_manual, (name, read(d), canonical_manual)
        dg,g=export(exe,d,room/"actual.glb")
        assert dg==d1 and g==b
        assert (room/"actual.glb").read_bytes()==(room/"hand-authored.glb").read_bytes()
        repeat=room/"repeat.json"
        call(exe,CMD,"--object","карта","--out",repeat,"--scene",source)
        assert d.read_bytes()==repeat.read_bytes()
        before=d.read_bytes()
        for prior in (source, d):
            failure=call(exe,CMD,"--scene",source,"--object","карта","--out",prior,good=False)
            assert failure["error"]["code"]=="output_conflict",failure
        assert d.read_bytes()==before
        failure=call(exe,CMD,"--scene",d,"--object","карта","--out",room/"double-project.json",good=False)
        assert failure["error"]["code"]=="planar_uv_exists" and not (room/"double-project.json").exists(),failure
    assert (source.read_bytes(),manual.read_bytes())==(source_bytes,manual_bytes)
    return dict(preexisting_pni=[list(map(sha,p["pn_index_words"])) for p in a],
                uv_f32le_sha256=sha(words(chart)), native_input_sha256=sha(source_bytes),
                before_exact_png_sha256=sha((room/"before.png").read_bytes()),
                hand_authored_glb_sha256=sha((room/"hand-authored.glb").read_bytes()))


def type_cases(exe, work, do_apply):
    planar=project_inputs()["authored-xy"][0]
    box=copy.deepcopy(planar)
    box["objects"][0]["geometry"]={"kind":"box","size":[1.,.8,.7]}
    human=copy.deepcopy(planar)
    human["objects"][0]["geometry"]=read(Path(__file__).resolve().parents[1]/"examples/human.scene.json")["objects"][0]["geometry"]
    crease=copy.deepcopy(planar)
    crease["objects"][0]["geometry"]["positions"][-1]=(-1.5,1.,.35)
    near=copy.deepcopy(planar)
    near["objects"][0]["geometry"]["positions"][-1]=(-1.5,1.,.125+2**-17)
    mixed=copy.deepcopy(planar)
    mixed["objects"][0]["geometry"]["indices"]=[0,1,2,0,3,2]
    degenerate=scene([(0.,0.,0.),(1.,0.,0.),(2.,0.,0.)],[0,1,2],keep=False)
    collapse=scene([(-8192.,-8192.,0.),(8192.,-8192.,0.),(-8192.,8192.,0.),
                    (0.,0.,0.),(.0001,0.,0.),(0.,.0001,0.)],
                   [0,1,2,3,4,5],keep=False,origin=(0.,0.,0.))
    grid=[(x/64.,y/64.,0.) for y in range(65) for x in range(129)]
    gi=[]
    for y in range(64):
        for x in range(128):
            a=129*y+x
            gi.extend((a,a+1,a+130,a,a+130,a+129))
    too_many=scene(grid,gi,keep=False)
    fixtures=[
        ("box",box,"unsupported_planar_uv0",True),
        ("human",human,"unsupported_planar_uv0",True),
        ("creased",crease,"nonplanar_uv0",True),
        ("just-outside-tolerance",near,"nonplanar_uv0",True),
        ("mixed",mixed,"planar_uv_winding",True),
        ("degenerate",degenerate,"invalid_mesh",False),
        ("rounded-collapse",collapse,"invalid_planar_uv0",True),
        ("too-many-points",too_many,"planar_uv_budget",True),
        ("no-id",planar,"unknown_object",True),
    ]
    rows={}
    for key,sc,expected,old_accepts in fixtures:
        source=write(work/(key+".json"),sc)
        unchanged=sha(source.read_bytes())
        out=work/("would-"+key+".json")
        if old_accepts:
            glb=work/(key+".glb")
            export(exe,source,glb)
            stable={"ordinary_export_sha256":sha(glb.read_bytes())}
        else:
            result=call(exe,"export","--scene",source,"--out",work/"invalid.glb",good=False)
            assert result["error"]["code"]=="invalid_mesh" and not (work/"invalid.glb").exists(),result
            stable={"ordinary_refusal":result["error"]["code"]}
        if do_apply:
            result=call(exe,CMD,"--scene",source,"--object","not found" if key=="no-id" else "карта",
                        "--out",out,good=False)
            assert result["error"]["code"]==expected,result
        assert sha(source.read_bytes())==unchanged and not out.exists()
        rows[key]=dict(**stable,expected_planar_refusal=expected)
    return rows


def texture_chain(exe, work, candidate):
    fixture=project_inputs()["authored-xy"]
    source,manual=manual_fixture(work,fixture[0],fixture[1])
    fresh=work/"new-uv.json"
    material=work/"chart.png"
    material.write_bytes(png_bytes())
    common=(exe,"texture-base-color","--object","карта","--png",material)
    refusal=call(*common,"--scene",source,"--out",work/"without-uv.json",good=False)
    assert not (work/"without-uv.json").exists()
    old_painted=work/"manual-painted.json"
    call(*common,"--scene",manual,"--out",old_painted)
    old_out=work/"manual-painted.png"
    call(exe,"render","--scene",old_painted,"--backend","cpu","--width",137,"--height",83,"--out",old_out)
    old_glb=work/"manual-painted.glb"
    doc,before=export(exe,old_painted,old_glb)
    assert len(doc["textures"])==1 and doc["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"]==0
    assert before[0]["uv_words"]==words(UV_FWD)
    assert doc["images"][0]["mimeType"]=="image/png"
    if candidate:
        call(exe,CMD,"--scene",source,"--object","карта","--out",fresh)
        p=work/"auto-painted.json"
        call(*common,"--scene",fresh,"--out",p)
        n=work/"auto-painted.png"
        call(exe,"render","--scene",p,"--backend","cpu","--width",137,"--height",83,"--out",n)
        assert n.read_bytes()==old_out.read_bytes()
        assert p.read_bytes()==old_painted.read_bytes()
        export(exe,p,work/"auto-painted.glb")
        assert (work/"auto-painted.glb").read_bytes()==old_glb.read_bytes()
        r=call(exe,CMD,"--scene",p,"--object","карта","--out",work/"would-reproject.json",good=False)
        assert r["error"]["code"]=="unsupported_planar_uv0" and not (work/"would-reproject.json").exists(),r
    return dict(unprojected_texture_refusal=refusal["error"],expected_textured_png_sha256=sha(old_out.read_bytes()),
                expected_textured_glb_sha256=sha(old_glb.read_bytes()))


def guards(exe, room):
    sc=project_inputs()["authored-xy"][0]
    source=write(room/"existing source.json",sc)
    baseline=source.read_bytes()
    if hasattr(Path, "hardlink_to"):
        hard=room/"source-hardlink.json"
        hard.hardlink_to(source)
        targets=[hard]
    else:
        targets=[]
    longer=room/"preserved.json"
    longer.write_bytes(KEEP)
    missing=room/"must-not-publish.json"
    targets.extend([longer,source])
    for out in targets:
        prior=out.read_bytes()
        err=call(exe,CMD,"--scene",source,"--object","карта","--out",out,good=False)
        assert err["error"]["code"]=="output_conflict" and out.read_bytes()==prior,err
    for args in [
        ("--scene",source,"--scene",source,"--out",missing),
        ("--scene",source,"--unwrap","auto","--out",missing),
        ("--scene",source,"--object","карта","--out",room/"wrong-extension.png"),
    ]:
        err=call(exe,CMD,*args,good=False)
        assert err["error"]["code"]=="usage",err
    assert source.read_bytes()==baseline and not missing.exists()
    assert not list(room.rglob(".rozz-*.tmp"))
    return {"fresh_only":True,"unknown_and_duplicate_flags_typed":True,"unchanged_source":True}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","check"))
    parser.add_argument("engine",type=lambda s:Path(s).resolve())
    parser.add_argument("--frozen",type=Path)
    p=parser.parse_args()
    digest=sha(p.engine.read_bytes())
    do=p.mode=="check"
    if do:
        prior=read(p.frozen)
        assert prior["exact_elf_sha256"]==OLD
    else:
        assert digest==OLD
    with tempfile.TemporaryDirectory(prefix="rozz-planar-uv0-") as directory:
        work=Path(directory)
        projects={}
        for name,(sc,uv,axis,flip) in project_inputs().items():
            room=work/name
            room.mkdir()
            projects[name]=before_after(p.engine,room,sc,uv,(name,axis,flip),do)
        for part in ["type","textures","guards"]:
            (work/part).mkdir()
        typed=type_cases(p.engine,work/"type",do)
        textures=texture_chain(p.engine,work/"textures",do)
        result={"exact_elf_sha256":digest,"projects":projects,"ordinary_valid_and_typed_profiles":typed,"textures":textures}
        if do:
            for field in ("projects","ordinary_valid_and_typed_profiles","textures"):
                assert result[field]==prior[field],(field,result[field],prior[field])
            result["target_guards"]=guards(p.engine,work/"guards")
        else:
            out=work/"route-not-present.json"
            err=call(p.engine,CMD,"--scene",work/"authored-xy"/"native.json","--object","карта","--out",out,good=False)
            assert err["error"]["code"]=="usage" and not out.exists(),err
            result["actual_red"]=err
        print(json.dumps(result,indent=2,sort_keys=True,ensure_ascii=False))


if __name__=="__main__":
    main()
