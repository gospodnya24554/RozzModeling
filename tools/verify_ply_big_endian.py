#!/usr/bin/env python3
"""Real bounded binary_big_endian PLY, frozen red, independent LE/ASCII crosswalk."""
import argparse
import json
from pathlib import Path
import struct

from verify_compact_uv_import import digest, error, good, render, run, texture_png
from verify_external_skin_pose import bits, native_indices, native_rows
from verify_stock_top_textured import Glb


def f32(n):
    return struct.unpack("<f",struct.pack("<f",n))[0]


SMALL=struct.unpack("<f", b"\x01\x00\x00\x00")[0]
POINTS=[(-1.125,-.875,.125),(.875,-.6875,.25),(.75,.8125,.375),
        (-1.125,-.875,.125),(.75,.8125,.375),(-.875,.75,.5625)]
NORMALS=[(-0.,.6,.8),(.6,-0.,.8),(-.6,.0,.8),(0.,0.,1.),
         (0.,-.6,.8),(SMALL,0.,1.)]
ST=[(-0.,.75),(.875,-.25),(1.125,.6875),(.59375,1.),(-1.5,2.**-26),(SMALL,.8125)]
FACES=[(2,0,1),(3,4,5)]
ATTRS=("s","x","ny","z","t","nx","y","nz")
CAMERA={"eye":[.48,1.22,4.6],"target":[0.,.0,.22],"fov_y_deg":35.0}
LIGHT={"direction":[.27,.38,1.0],"color":[.92,1.,.88],"intensity":3.05}
BODY_SPLIT=b"end_header\n"
ENC={"be":"binary_big_endian","le":"binary_little_endian","ascii":"ascii"}


def ply(encoding, points=POINTS, normals=NORMALS, st=ST, faces=FACES,
        *, props=ATTRS, scalar_type="float", count_type="uchar", index_type="int",
        index_name="vertex_indices", eol="\n"):
    """Build independent PLY rows in declared property order; no engine output input."""
    values=[]
    for i,point in enumerate(points):
        row=dict(zip(("x","y","z"),point,strict=True))
        if normals is not None:
            row.update(zip(("nx","ny","nz"),normals[i],strict=True))
        if st is not None:
            row.update(zip(("s","t"),st[i],strict=True))
        values.append([row[prop] for prop in props])
    head=eol.join(("ply",f"format {ENC[encoding]} 1.0","comment Independent crease chart",
                   f"element vertex {len(points)}",*[f"property {scalar_type} {p}" for p in props],
                   f"element face {len(faces)}",f"property list {count_type} {index_type} {index_name}",
                   "end_header","")).encode("ascii")
    if encoding=="ascii":
        vertices=("".join(" ".join(f"{f32(x):.9g}" for x in r)+"\n" for r in values)).encode("ascii")
        triangles=("".join("3 "+" ".join(map(str,row))+"\n" for row in faces)).encode("ascii")
    else:
        endian="<" if encoding=="le" else ">"
        vertices=b"".join(struct.pack(endian+"f"*len(props),*r) for r in values)
        indices="I" if index_type in ("uint","uint32") else "i"
        triangles=b"".join(struct.pack(endian+"B"+indices*3,3,*row) for row in faces)
    return head+vertices+triangles


def import_ply(engine,source,out):
    return run(engine,"import","--asset",source,"--out",out)


def texture_frame(engine,native,png,tag,root):
    painted=root/f"{tag} painted.json"
    good(run(engine,"texture-base-color","--scene",native,"--object","import-ply",
             "--png",png,"--out",painted))
    doc=json.loads(painted.read_bytes())
    doc.update(camera=CAMERA,light=LIGHT)
    fixed=root/f"{tag} fixed.json"
    fixed.write_text(json.dumps(doc,separators=(",",":"),allow_nan=False),encoding="utf-8")
    shot=root/f"{tag} fixed.png"
    return render(engine,fixed,shot)["pixel_sha256"],shot.read_bytes()


def frozen(issued,room):
    be,le,ascii_ply=[room/name for name in ("independent big-endian.PlY","independent little-endian.ply",
                                           "independent ASCII.ply")]
    for path,encoding in ((be,"be"),(le,"le"),(ascii_ply,"ascii")):
        path.write_bytes(ply(encoding))
    raw=be.read_bytes()
    if_le=le.read_bytes().split(BODY_SPLIT,1)[1]
    if_be=raw.split(BODY_SPLIT,1)[1]
    assert len(if_le)==len(if_be)==len(POINTS)*8*4+len(FACES)*13
    assert if_le!=if_be
    for i in range(len(POINTS)*8):
        start=i*4
        assert if_be[start:start+4]==if_le[start:start+4][::-1]
    for i,face in enumerate(FACES):
        start=len(POINTS)*8*4+i*13
        assert if_le[start]==if_be[start]==3
        assert struct.unpack_from(">3i",if_be,start+1)==face
        assert struct.unpack_from("<3i",if_le,start+1)==face

    prior,absent=[room/name for name in ("prior.json","never.json")]
    sentinel=b"previous editable file unchanged on old profile refusal"
    prior.write_bytes(sentinel)
    start=set(room.iterdir())
    refused=[error(import_ply(issued,be,out),"unsupported_ply","ply.header") for out in (prior,absent)]
    assert be.read_bytes()==raw and prior.read_bytes()==sentinel and not absent.exists()
    assert set(room.iterdir())==start

    native_l,native_a=[room/name for name in ("frozen LE scene.json","frozen ASCII scene.json")]
    for source,out in ((le,native_l),(ascii_ply,native_a)):
        result=good(import_ply(issued,source,out))["import"]
        assert (result["objects"],result["vertices"],result["triangles"])==(1,6,2)
    assert native_l.read_bytes()==native_a.read_bytes()
    chart=room/"independent color chart.png"
    chart.write_bytes(texture_png("base"))
    after=room/"native frozen LE exports little endian.ply"
    glb=room/"native frozen LE exports ordinary.glb"
    for dest in (after,glb):
        good(run(issued,"export","--scene",native_l,"--out",dest))
    assert after.read_bytes().startswith(b"ply\nformat binary_little_endian 1.0\n")
    pixels,_=texture_frame(issued,native_l,chart,"frozen LE actual seam",room)
    return {"frozen_big_endian_refusals":refused,"no_writes":True,"vertices":6,"triangles":2,
            "source_BE_sha256":digest(raw),"source_LE_sha256":digest(le.read_bytes()),
            "independent_native_LE_ASCII_sha256":digest(native_l.read_bytes()),
            "frozen_LE_writer_sha256":digest(after.read_bytes()),
            "frozen_GLb_sha256":digest(glb.read_bytes()),"frozen_textured_CPU_pixels_sha256":pixels}


def exact_project(path, points=POINTS, normals=NORMALS, st=ST, faces=FACES):
    doc=json.loads(path.read_bytes())
    ob,=doc["objects"]
    geo=ob["geometry"]
    p=[[f32(f32(offset)+f32(value)) for offset,value in zip(ob["position"],row,strict=True)]
       for row in native_rows(geo["positions"],3)]
    assert [bits(row) for row in p]==[bits(row) for row in points]
    assert [bits(row) for row in native_rows(geo.get("normals",[]),3)]==[bits(row) for row in (normals or [])]
    uv=[(f32(u),f32(1.-f32(t))) for u,t in (st or [])]
    assert [bits(row) for row in native_rows(geo.get("uv",[]),2)]==[bits(row) for row in uv]
    assert native_indices(geo["indices"])==[i for face in faces for i in face]
    assert not doc.get("images") and not any(k.endswith("_texture") for k in ob)
    assert (ob["material"]["base_color"],ob["material"]["roughness"],ob["material"]["metallic"])==(
        [.8,.8,.8],.8,0.)
    return doc


def exact_glb(path, points=POINTS, normals=NORMALS, st=ST, faces=FACES):
    asset=Glb(path)
    prim,=asset.doc["meshes"][0]["primitives"]
    expected={"POSITION":(points,"VEC3")}
    if normals is not None:
        expected["NORMAL"]=(normals,"VEC3")
    if st is not None:
        expected["TEXCOORD_0"]=([(f32(u),f32(1.-f32(t))) for u,t in st],"VEC2")
    assert set(prim["attributes"])=={"POSITION","NORMAL"} | ({"TEXCOORD_0"} if st is not None else set())
    for name,(rows,shape) in expected.items():
        _,_,raw=asset.accessor(prim["attributes"][name],shape,(5126,),len(rows),34962)
        assert raw==b"".join(bits(row) for row in rows),name
    indices=[i for face in faces for i in face]
    _,fmt,raw=asset.accessor(prim["indices"],"SCALAR",(5123,5125),len(indices),34963)
    assert [i for (i,) in fmt.iter_unpack(raw)] == indices
    assert not asset.doc.get("images") and not asset.doc.get("animations") and not asset.doc.get("skins")


def exact_le_export(path):
    header,body=path.read_bytes().split(BODY_SPLIT,1)
    assert header.startswith(b"ply\nformat binary_little_endian 1.0\n")
    assert b"element vertex 6\n" in header and b"element face 2\n" in header
    expected=[(*p,*n,f32(u),f32(1.-f32(1.-f32(t)))) for p,n,(u,t) in zip(POINTS,NORMALS,ST,strict=True)]
    p_len=len(POINTS)*8*4
    assert len(body)==p_len+len(FACES)*13
    assert body[:p_len]==b"".join(bits(row) for row in expected)
    assert body[p_len:]==b"".join(struct.pack("<B3i",3,*f) for f in FACES)
    # PLY's already documented two separate f32 V flips need not invert
    # every source binary t word. 2^-26 reads as v=1 then writes t=0.
    assert struct.unpack_from("<f",body,4*32+28)[0]==0. and ST[4][1]!=0.


def strip(quads):
    points=[(x,-1.+r/64.,.125+(r%3)/32.) for r in range(quads+1) for x in (-.375,.5)]
    faces=[tuple(i+d for d in offsets) for i in range(0,quads*2,2)
           for offsets in ((0,1,3),(0,3,2))]
    return points,faces


def candidate(engine, issued, root):
    room=root/"actual candidate"
    room.mkdir()
    original=root/"independent big-endian.PlY"
    raw=original.read_bytes()
    baked=root/"frozen LE scene.json"
    native=room/"new big endian scene.json"
    result=good(import_ply(engine,original,native))["import"]
    legacy=good(import_ply(issued,root/"independent little-endian.ply",room/"frozen LE again.json"))["import"]
    assert result==legacy and (result["objects"],result["vertices"],result["triangles"])==(1,6,2)
    assert native.read_bytes()==baked.read_bytes()==(root/"frozen ASCII scene.json").read_bytes()
    doc=exact_project(native)
    g=doc["objects"][0]["geometry"]
    assert bits(native_rows(g["normals"],3)[0])[:4]==b"\x00\x00\x00\x80"
    assert bits(native_rows(g["normals"],3)[5])[:4]==b"\x01\x00\x00\x00"
    assert bits(native_rows(g["uv"],2)[0])[:4]==b"\x00\x00\x00\x80"
    assert bits(native_rows(g["uv"],2)[5])[:4]==b"\x01\x00\x00\x00"
    for label in ("little-endian","ASCII"):
        old=room/f"candidate old {label}.json"
        good(import_ply(engine,root/f"independent {label}.ply",old))
        assert old.read_bytes()==native.read_bytes()

    only=room/"native only after moving source aside"
    only.mkdir()
    moved=only/"private native project.json"
    native.rename(moved)
    parked=room/"source temporarily moved out.PlY"
    original.rename(parked)
    try:
        assert set(only.iterdir())=={moved} and not original.exists()
        wire=room/"actual ordinary GLB.glb"
        le=room/"actual old writer output little endian.ply"
        for dest in (wire,le):
            good(run(engine,"export","--scene",moved,"--out",dest))
        assert wire.read_bytes()==(root/"native frozen LE exports ordinary.glb").read_bytes()
        assert le.read_bytes()==(root/"native frozen LE exports little endian.ply").read_bytes()
        exact_glb(wire)
        exact_le_export(le)
        chart=root/"independent color chart.png"
        actual=texture_frame(engine,moved,chart,"actual BE native relocated",room)
        previous=texture_frame(issued,baked,chart,"frozen LE companion",room)
        assert actual==previous
    finally:
        parked.rename(original)
    assert original.read_bytes()==raw

    long_p,long_i=strip(130)
    assert len(long_p)==262 and len(long_i)==260 and max(max(f) for f in long_i)==261
    layouts={
        "bare and high u32 indices":(long_p,None,None,long_i,("z","x","y")),
        "only normals":(POINTS,NORMALS,None,FACES,("x","ny","z","nx","y","nz")),
        "only ST":(POINTS,None,ST,FACES,("s","x","z","t","y")),
    }
    optional={}
    for name,(p,n,uv,i,props) in layouts.items():
        be=room/f"{name}.ply"
        le=room/f"frozen {name}.ply"
        out=room/f"{name}.json"
        old=room/f"frozen {name}.json"
        fmt=dict(props=props,scalar_type="float32",count_type="uint8",index_type="uint32",
                 index_name="vertex_index",eol="\r\n")
        be.write_bytes(ply("be",p,n,uv,i,**fmt))
        le.write_bytes(ply("le",p,n,uv,i,**fmt))
        if p is long_p:
            assert be.read_bytes()[-13:]==struct.pack(">B3I",3,258,261,260)
        now=good(import_ply(engine,be,out))["import"]
        before=good(import_ply(issued,le,old))["import"]
        assert now==before and (now["vertices"],now["triangles"])==(len(p),len(i))
        assert out.read_bytes()==old.read_bytes()
        exact_project(out,p,n,uv,i)
        new_wire=room/f"{name}.glb"
        old_wire=room/f"frozen {name}.glb"
        good(run(engine,"export","--scene",out,"--out",new_wire))
        good(run(issued,"export","--scene",old,"--out",old_wire))
        assert new_wire.read_bytes()==old_wire.read_bytes()
        exact_glb(new_wire,p,n,uv,i)
        optional[name]={"vertices":len(p),"triangles":len(i),"maximum_index":max(max(f) for f in i)}

    appended=room/"append to existing with duplicate imported ID.json"
    original_native=baked.read_bytes()
    good(run(engine,"import","--scene",baked,"--asset",original,"--out",appended))
    added=json.loads(appended.read_bytes())
    assert [ob["id"] for ob in added["objects"]]==["import-ply","import-ply-2"]
    assert added["objects"][0]==doc["objects"][0]
    assert added["objects"][1]["geometry"]==doc["objects"][0]["geometry"]
    assert (added["camera"],added["light"])==(doc["camera"],doc["light"])
    assert baked.read_bytes()==original_native
    return {"whole_native_GLb_and_legacy_LE_writer_exact":True,"ASCII_and_LE_still_exact":True,
            "signed_zero_and_subnormal_N_U_exact":True,"texture_CPU_pixels_sha256":actual[0],
            "moved_native_only_reopen":True,"optional_roles_and_wide_index":optional,
            "append_keeps_prior_object_and_camera":True}


def candidate_refusals(engine, root):
    room=root/"typed endian refusals"
    room.mkdir()
    original=root/"independent big-endian.PlY"
    raw=original.read_bytes()
    head,body=raw.split(BODY_SPLIT,1)
    head+=BODY_SPLIT
    vlen=len(POINTS)*8*4
    le_body=(root/"independent little-endian.ply").read_bytes().split(BODY_SPLIT,1)[1]
    changed,prior,absent=[room/name for name in ("changed.ply","prior.json","never.json")]
    sentinel=b"protect previous native output"
    prior.write_bytes(sentinel)
    start=set(room.iterdir())

    def word(offset,bits):
        return head+body[:offset]+struct.pack(">I",bits)+body[offset+4:]

    def replace(src,a,b):
        assert src.count(a)==1,a
        return src.replace(a,b,1)

    n_last=(len(POINTS)-1)*8*4
    cases=[
        ("truncated vertex table",head+body[:vlen-1],"invalid_ply","ply.vertex"),
        ("truncated face table",head+body[:vlen+1],"invalid_ply","ply.face"),
        ("truncated last index",raw[:-1],"invalid_ply","ply.face"),
        ("trailing zero",raw+b"\0","invalid_ply","ply.body"),
        ("trailing ASCII whitespace is binary data",raw+b"\n","invalid_ply","ply.body"),
        ("only triangles, even on last row",head+body[:-13]+b"\x04"+body[-12:],
         "unsupported_ply","ply.face"),
        ("last signed negative index cannot wrap",word(len(body)-4,0xffffffff),"invalid_ply","ply.face"),
        ("last u32 index outside table",word(len(body)-4,len(POINTS)),"invalid_ply","ply.face"),
        ("word order is not guessed",head+le_body,"invalid_ply","ply.vertex.normal"),
        ("last nonfinite position",word(n_last+ATTRS.index("x")*4,0x7f800000),"invalid_ply","ply.vertex"),
        ("last nonfinite authored UV",word(n_last+ATTRS.index("t")*4,0x7fc00000),"invalid_ply","ply.vertex"),
        ("last invalid unit normal",word(n_last+ATTRS.index("nz")*4,0x3f000000),
         "invalid_ply","ply.vertex.normal"),
        ("unknown file version",replace(head,b"big_endian 1.0",b"big_endian 1.1")+body,
         "unsupported_ply","ply.header"),
        ("unknown extra vertex role",replace(head,b"element face 2\n",b"property float red\nelement face 2\n")+body,
         "unsupported_ply","ply.header.vertex"),
        ("unsupported 64-bit position",replace(head,b"property float x\n",b"property double x\n")+body,
         "unsupported_ply","ply.header.vertex"),
        ("duplicate property",replace(head,b"property float x\n",b"property float x\nproperty float x\n")+body,
         "invalid_ply","ply.header.vertex"),
        ("incomplete normal tuple",replace(head,b"property float nx\n",b"")+body,
         "invalid_ply","ply.header.vertex"),
        ("incomplete ST tuple",replace(head,b"property float s\n",b"")+body,
         "invalid_ply","ply.header.vertex"),
        ("unknown face texture indices",replace(head,BODY_SPLIT,b"property list uchar float texcoord\n"+BODY_SPLIT)+body,
         "unsupported_ply","ply.header"),
        ("unsupported list count type",replace(head,b"list uchar int",b"list uint int")+body,
         "unsupported_ply","ply.header"),
        ("unknown edge element",replace(head,BODY_SPLIT,b"element edge 1\n"+BODY_SPLIT)+body,
         "unsupported_ply","ply.header"),
        ("external texture comment cannot be dropped",replace(head,b"element vertex 6\n",
         b"comment TextureFile no-open.png\nelement vertex 6\n")+body,"unsupported_ply","ply.header"),
        ("too many authored triangle rows",replace(head,b"element face 2",b"element face 524289")+body,
         "import_limit","ply.header"),
    ]
    tested={}
    for label,bad,code,path in cases:
        assert bad!=raw,label
        changed.write_bytes(bad)
        for out in (prior,absent):
            tested[label]=error(import_ply(engine,changed,out),code,path)["code"]
        assert changed.read_bytes()==bad and original.read_bytes()==raw
        assert prior.read_bytes()==sentinel and not absent.exists() and set(room.iterdir())==start|{changed}

    changed.write_bytes(raw[:-1])
    existing=root/"frozen LE scene.json"
    initial=existing.read_bytes()
    for out in (prior,absent):
        error(run(engine,"import","--scene",existing,"--asset",changed,"--out",out),
              "invalid_ply","ply.face")
    assert existing.read_bytes()==initial and prior.read_bytes()==sentinel and not absent.exists()
    assert changed.read_bytes()==raw[:-1]

    # The canonical output conflict protects true source paths even with a
    # .json symbolic alias, before it could overwrite either name's bytes.
    for out in (original,existing):
        error(run(engine,"import","--scene",existing,"--asset",original,"--out",out),
              "output_conflict",str(out))
    alias=room/"symlink aliases source.json"
    alias.symlink_to(original)
    error(import_ply(engine,original,alias),"output_conflict",str(alias))
    assert alias.is_symlink() and alias.read_bytes()==raw and original.read_bytes()==raw
    assert prior.read_bytes()==sentinel and existing.read_bytes()==initial and not absent.exists()
    return {"typed_refusals":tested,"late_appended_asset_preserves_original_and_prior":True,
            "direct_and_symbolic_source_alias_refused":True}


def write_cap_strip(path,vertex_total):
    quads=131071
    assert vertex_total in (262144,262145)
    header=("ply\nformat binary_big_endian 1.0\n"
            f"element vertex {vertex_total}\nproperty float x\nproperty float y\n"
            f"property float z\nelement face {2*quads}\n"
            "property list uchar int vertex_indices\nend_header\n").encode("ascii")
    with path.open("wb") as stream:
        stream.write(header)
        for r in range(quads+1):
            for x in (-.375,.5):
                stream.write(struct.pack(">3f",x,-1.+r/64.,.125+(r%3)/32.))
        if vertex_total==262145:
            stream.write(struct.pack(">3f",-.375,-1.125,.125))
        for i in range(0,quads*2,2):
            stream.write(struct.pack(">B3iB3i",3,i,i+1,i+3,3,i,i+3,i+2))
    assert path.stat().st_size==len(header)+12*vertex_total+2*quads*13 < 16*1024*1024


def candidate_caps(engine,root):
    room=root/"real bounded binary PLY caps"
    room.mkdir()
    original=root/"independent big-endian.PlY"
    head,raw=original.read_bytes().split(BODY_SPLIT,1)
    prior,absent=room/"prior.json",room/"never.json"
    sentinel=b"previous native remains exact"
    prior.write_bytes(sentinel)
    header_align=16*1024-len(head+BODY_SPLIT)-len(b"comment \n")
    assert header_align>0
    before=room/"header ends at exact 16KiB.ply"
    beyond=room/"header ends one byte too late.ply"
    for extra,path in ((0,before),(1,beyond)):
        padding=b"comment "+b"x"*(header_align+extra)+b"\n"
        header=head+padding+BODY_SPLIT
        assert len(header)==16*1024+extra
        path.write_bytes(header+raw)
    bounded=room/"exact 16KiB header native.json"
    good(import_ply(engine,before,bounded))
    assert bounded.read_bytes()==(root/"frozen LE scene.json").read_bytes()

    input_cap=room/"greater than 16MiB source cap.ply"
    with input_cap.open("wb") as stream:
        stream.write(head+BODY_SPLIT+raw)
        stream.truncate(16*1024*1024+1)
    cases=[("header over",beyond,"import_limit","ply.header"),
           ("file over",input_cap,"input_too_large",str(input_cap))]
    for total,code,error_path in ((262144,"budget_exceeded","$"),
                                  (262145,"import_limit","ply.header")):
        source=room/f"{total} declared actual vertices.ply"
        write_cap_strip(source,total)
        cases.append((f"actual strip {total}",source,code,error_path))
    result={}
    for label,source,code,path in cases:
        before_hash=digest(source.read_bytes())
        start=set(room.iterdir())
        for out in (prior,absent):
            result[label]=error(import_ply(engine,source,out),code,path)["code"]
            assert not absent.exists() and prior.read_bytes()==sentinel
            assert digest(source.read_bytes())==before_hash and set(room.iterdir())==start
    return {"exact_16KiB_header_reopens_identically":True,"edge_refusals":result}


def main():
    if not __debug__:
        raise SystemExit("run this oracle without python -O")
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--check-caps",action="store_true",help="exercise actual header/source/vertex limits")
    args.add_argument("--engine",type=Path,help="candidate; omit for frozen red only")
    args.add_argument("--issued",type=Path,required=True,help="frozen R120")
    args.add_argument("--work",type=Path,required=True,help="new directory for generated witnesses")
    opts=args.parse_args()
    opts.work.mkdir()
    room=opts.work.resolve()
    data=frozen(opts.issued.resolve(),room)
    if opts.engine is not None:
        data["candidate"]=candidate(opts.engine.resolve(),opts.issued.resolve(),room)
        data["refusals"]=candidate_refusals(opts.engine.resolve(),room)
        if opts.check_caps:
            data["caps"]=candidate_caps(opts.engine.resolve(),room)
    print(json.dumps(data,sort_keys=True))


if __name__=="__main__":
    main()
