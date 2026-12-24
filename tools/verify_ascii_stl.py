#!/usr/bin/env python3
"""Real ASCII STL frozen red and independently authored binary/native controls."""
import argparse
import json
from pathlib import Path
import struct
import math

from verify_compact_uv_import import digest, error, good, render, run
from verify_external_skin_pose import bits, native_indices, native_rows
from verify_stock_top_textured import Glb


POINTS=[(-1.,-.75,.125),(.875,-.75,.125),(-1.,1.,.125),(-1.,-.75,1.375)]
FACES=[(0,2,1),(0,1,3),(0,3,2),(1,2,3)]
NORMALS=[(-0.,0.,-1.),(0.,-9.,-0.),(0.,0.,0.),(0.,0.,-1.)]
MATERIAL={"base_color":[.67,.69,.71],"roughness":.8,"metallic":0.}
CAMERA={"eye":[2.,-3.1,4.4],"target":[-.33,-.1,.52],"fov_y_deg":35.}
LIGHT={"direction":[.31,-.42,1.],"color":[.91,1.,.88],"intensity":3.35}
RECOMPUTED="Missing or inconsistent STL facet normals were recomputed from winding."
ATTRIBUTE="Nonzero STL facet attributes were ignored; no color or material was imported."


def f32(n):
    return struct.unpack("<f",struct.pack("<f",n))[0]


def ascii_mesh(points=POINTS,faces=FACES,normals=NORMALS,*,name="asymmetric alpha tetra",
               end_name=None,eol="\n",leading="",suffix="\n"):
    """Build lines from the independently authored triangle soup."""
    if end_name is None:
        end_name=name
    rows=[f"solid {name}".rstrip()]
    vec=lambda v:" ".join(f"{f32(x):.9g}" for x in v)
    for face,n in zip(faces,normals,strict=True):
        rows.extend(("  facet normal "+vec(n),"    outer loop"))
        rows.extend("      vertex "+vec(points[i]) for i in face)
        rows.extend(("    endloop","  endfacet"))
    rows.append(f"endsolid {end_name}".rstrip())
    return (leading+eol.join(rows)+suffix).encode("ascii")


def binary_mesh(points=POINTS,faces=FACES,normals=NORMALS,*,name=b"not a text format",
                attr=None):
    """Independently author the STL wire: 80-byte header then 50 bytes per facet."""
    assert len(name)<=80
    header=name.ljust(80,b"\0")+struct.pack("<I",len(faces))
    if attr is None:
        attr=[0]*len(faces)
    return header+b"".join(struct.pack("<12fH",*n,*(v for i in face for v in points[i]),a)
                           for face,n,a in zip(faces,normals,attr,strict=True))


def import_stl(engine,path,output):
    return run(engine,"import","--asset",path,"--out",output)


def fixed_frame(engine,scene,root,tag):
    config=json.loads(scene.read_bytes())
    config.update(camera=CAMERA,light=LIGHT)
    fixed=root/f"{tag} fixed.json"
    fixed.write_text(json.dumps(config,separators=(",",":"),allow_nan=False),encoding="ascii")
    path=root/f"{tag} fixed.png"
    return render(engine,fixed,path)["pixel_sha256"],path.read_bytes()


def frozen(issued,room):
    ascii_in=room/"independent closed tetra ASCII.StL"
    binary_in=room/"independent matching binary.stl"
    misleading=room/"binary begins with solid word.stl"
    ascii_in.write_bytes(ascii_mesh())
    binary_in.write_bytes(binary_mesh())
    misleading.write_bytes(binary_mesh(name=b"solid deliberately binary"))
    raw=ascii_in.read_bytes()
    assert misleading.read_bytes().startswith(b"solid ") and misleading.read_bytes()[80:]==binary_in.read_bytes()[80:]
    assert struct.unpack_from("<I",binary_in.read_bytes(),80)==(4,)
    assert 84+50*4==len(binary_in.read_bytes())
    prior,absent=[room/name for name in ("prior.json","never.json")]
    sentinel=b"previous editable file unchanged on old profile refusal"
    prior.write_bytes(sentinel)
    start=set(room.iterdir())
    refused=[error(import_stl(issued,ascii_in,out),"invalid_stl","facet_count") for out in (prior,absent)]
    assert raw==ascii_in.read_bytes() and prior.read_bytes()==sentinel and not absent.exists()
    assert start==set(room.iterdir())
    controls=[]
    for src,tag in ((binary_in,"old manual binary"),(misleading,"old solid-prefixed binary")):
        dest=room/f"{tag}.json"
        rr=good(import_stl(issued,src,dest))["import"]
        assert (rr["objects"],rr["vertices"],rr["triangles"])==(1,12,4)
        assert rr["warnings"]==[RECOMPUTED]
        controls.append(dest)
    assert controls[0].read_bytes()==controls[1].read_bytes()
    native=controls[0]
    for out in (room/"legacy writer binary.stl",room/"frozen explicit geometry.glb"):
        good(run(issued,"export","--scene",native,"--out",out))
    writer=room/"legacy writer binary.stl"
    assert writer.read_bytes().startswith(b"RozzModeling binary STL") and writer.stat().st_size==284
    p,_=fixed_frame(issued,native,room,"old independent tetra")
    return {"frozen_ascii_refusal":refused,"no_writes":True,"vertices":12,"triangles":4,
            "source_ascii_sha256":digest(raw),"independent_binary_native_sha256":digest(native.read_bytes()),
            "old_solid_prefixed_binary_same_native":True,"old_binary_writer_sha256":digest(writer.read_bytes()),
            "old_independent_glb_sha256":digest((room/"frozen explicit geometry.glb").read_bytes()),
            "old_independent_cpu_pixel_sha256":p}


def facet_direction(points,face):
    a,b,c=[points[i] for i in face]
    x,y,z=[w-v for w,v in zip(b,a,strict=True)]
    u,v,w=[w-v for w,v in zip(c,a,strict=True)]
    cross=(y*w-z*v,z*u-x*w,x*v-y*u)
    length=math.hypot(*cross)
    return tuple(x/length for x in cross)


def project_exact(path, *, points=POINTS, faces=FACES, normals=None):
    value=json.loads(path.read_bytes())
    ob,=value["objects"]
    geo=ob["geometry"]
    p=[points[i] for face in faces for i in face]
    assert ob["id"]=="import-stl" and ob["position"]==[0.,0.,0.]
    assert not value.get("images") and not any(k.endswith("_texture") for k in ob)
    assert bits([*ob["material"]["base_color"],ob["material"]["roughness"],ob["material"]["metallic"]]) == (
        bits([*MATERIAL["base_color"],MATERIAL["roughness"],MATERIAL["metallic"]]))
    assert [bits(row) for row in native_rows(geo["positions"],3)]==[bits(row) for row in p]
    assert native_indices(geo["indices"])==list(range(len(p))) and not geo.get("uv")
    n=native_rows(geo["normals"],3)
    assert len(n)==len(p)
    for i,face in enumerate(faces):
        assert bits(n[3*i])==bits(n[3*i+1])==bits(n[3*i+2])
        assert math.dist(n[3*i],facet_direction(points,face))<1e-6
    if normals is not None:
        assert [bits(row) for row in n]==[bits(row) for row in normals]
    return value,n


def glb_exact(path, points, faces, stored_normals):
    g=Glb(path)
    prim,=g.doc["meshes"][0]["primitives"]
    p=[points[i] for face in faces for i in face]
    assert set(prim["attributes"])=={"POSITION","NORMAL"}
    for label,expected in (("POSITION",p),("NORMAL",stored_normals)):
        _,_,raw=g.accessor(prim["attributes"][label],"VEC3",(5126,),len(p),34962)
        assert raw==b"".join(bits(row) for row in expected),label
    _,fmt,raw=g.accessor(prim["indices"],"SCALAR",(5123,5125),len(p),34963)
    assert list(fmt.iter_unpack(raw))==[(n,) for n in range(len(p))]
    assert not g.doc.get("images") and not g.doc.get("skins") and not g.doc.get("animations")


def writer_exact(path):
    raw=path.read_bytes()
    assert len(raw)==84+50*len(FACES) and struct.unpack_from("<I",raw,80)==(len(FACES),)
    assert raw.startswith(b"RozzModeling binary STL")
    for i,face in enumerate(FACES):
        *f,attrs=struct.unpack_from("<12fH",raw,84+i*50)
        assert bits(f[3:])==b"".join(bits(POINTS[i]) for i in face)
        assert attrs==0 and math.dist(f[:3],facet_direction(POINTS,face))<1e-6


def candidate(engine,issued,root):
    room=root/"actual candidate"
    room.mkdir()
    original=root/"independent closed tetra ASCII.StL"
    raw=original.read_bytes()
    baked=root/"old manual binary.json"
    native=room/"new ASCII derived native.json"
    success=good(import_stl(engine,original,native))["import"]
    legacy=good(import_stl(issued,root/"independent matching binary.stl",room/"frozen explicit scene.json"))["import"]
    assert success==legacy and success["warnings"]==[RECOMPUTED]
    assert native.read_bytes()==baked.read_bytes()==(root/"old solid-prefixed binary.json").read_bytes()
    value,stored_normals=project_exact(native)
    assert bits(stored_normals[0])==bits([-0.,0.,-1.])
    assert bits(stored_normals[3])==bits([0.,-1.,-0.])
    assert math.dist(stored_normals[6],[-1.,0.,0.])<1e-6
    assert math.dist(stored_normals[9],[0.,0.,-1.])>.25

    for source in (root/"independent matching binary.stl",root/"binary begins with solid word.stl"):
        actual=room/(source.stem+".json")
        assert good(import_stl(engine,source,actual))["import"]==legacy and actual.read_bytes()==baked.read_bytes()

    only=room/"native only after moving source aside"
    only.mkdir()
    saved=only/"reopened native.json"
    native.rename(saved)
    parked=room/"source temporarily moved.StL"
    original.rename(parked)
    try:
        assert set(only.iterdir())=={saved} and not original.exists()
        wire=room/"actual after reopen.glb"
        stl=room/"still old binary output.STL"
        good(run(engine,"export","--scene",saved,"--out",wire))
        good(run(engine,"export","--scene",saved,"--out",stl))
        assert wire.read_bytes()==(root/"frozen explicit geometry.glb").read_bytes()
        assert stl.read_bytes()==(root/"legacy writer binary.stl").read_bytes()
        glb_exact(wire,POINTS,FACES,stored_normals)
        writer_exact(stl)
        rgb=fixed_frame(engine,saved,room,"new ASCII imported tetra")
        old=fixed_frame(issued,baked,room,"pinned binary tetra")
        assert rgb==old
    finally:
        parked.rename(original)
    assert original.read_bytes()==raw

    for names in (("", ""),("real external writer style",""),("","end marker named")):
        path=room/(names[0]+" "+names[1]+" named ASCII.stl")
        out=path.with_suffix(".json")
        path.write_bytes(ascii_mesh(name=names[0],end_name=names[1],eol="\r\n",
                                    leading=" \t\r\n",suffix="\r\n\t\r\n"))
        good(import_stl(engine,path,out))
        assert out.read_bytes()==baked.read_bytes()

    # Float32 direct parse discriminates a float64 intermediary. Also keep
    # a signed position zero in native geometry (the renderer's historical
    # zero-origin addition may canonicalize its world sign on re-export).
    midpoint="0.50000002980232238769531250000000000001"
    words=struct.unpack("<f",struct.pack("<I",0x3f000001))[0]
    precise_p=[(-1.,-.75,.125),(words,-.75,.125),(-1.,1.,.125),(-0.,-.75,1.375)]
    old_p=[precise_p[0],(.5,-.75,.125),precise_p[2],precise_p[3]]
    data=ascii_mesh(points=old_p)
    literal=b"vertex 0.5 -0.75 0.125"
    assert data.count(literal)==3
    data=data.replace(literal,f"vertex {midpoint} -7.5E-1 +1.25e-1".encode())
    exact_source=room/"edge f32 signed precision.STL"
    exact_source.write_bytes(data)
    exact_be=room/"precision old binary.stl"
    exact_be.write_bytes(binary_mesh(points=precise_p))
    exact_native=room/"precision exact native.json"
    exact_old=room/"precision exact old native.json"
    good(import_stl(engine,exact_source,exact_native))
    good(import_stl(issued,exact_be,exact_old))
    assert exact_native.read_bytes()==exact_old.read_bytes()
    project_exact(exact_native,points=precise_p)
    assert words!=.5

    # Legacy facet byte-count semantics and misleading prefix still apply.
    tagged=room/"uppercase SOLID opaque binary header.stl"
    tagged.write_bytes(binary_mesh(name=b"SOLID arbitrary binary header",attr=[0,0,0,0x8001]))
    tagged_out,tagged_old=room/"tagged new.json",room/"tagged old.json"
    rr=good(import_stl(engine,tagged,tagged_out))["import"]
    old_rr=good(import_stl(issued,tagged,tagged_old))["import"]
    assert rr==old_rr and rr["warnings"]==[RECOMPUTED,ATTRIBUTE]
    assert tagged_out.read_bytes()==tagged_old.read_bytes()==baked.read_bytes()

    added=room/"append to existing with duplicate imported ID.json"
    before=baked.read_bytes()
    good(run(engine,"import","--scene",baked,"--asset",original,"--out",added))
    obj=json.loads(added.read_bytes())
    assert [x["id"] for x in obj["objects"]]==["import-stl","import-stl-2"]
    assert obj["objects"][0]==value["objects"][0] and obj["objects"][1]["geometry"]==value["objects"][0]["geometry"]
    assert (obj["camera"],obj["light"])==(value["camera"],value["light"]) and baked.read_bytes()==before
    return {"exact_native_GLb_and_legacy_binary_writer":True,"optional_label_CRLF_and_tabs":True,
            "direct_f32_midpoint_word":"3f000001","signed_zeros_and_binary_facet_attributes":True,
            "kept_authored_normal_and_old_fallback":True,"moved_native_only_reopen":True,
            "append_keeps_prior_object_and_camera":True,"actual_CPU_pixel_sha256":rgb[0]}


def candidate_refusals(engine,root):
    room=root/"typed ASCII and binary refusals"
    room.mkdir()
    original=root/"independent closed tetra ASCII.StL"
    raw=original.read_bytes()
    bib=(root/"binary begins with solid word.stl").read_bytes()
    changed,prior,absent=[room/name for name in ("changed.stl","prior.json","never.json")]
    sentinel=b"previous native remains exact"
    prior.write_bytes(sentinel)
    start=set(room.iterdir())
    end_marker=b"endsolid asymmetric alpha tetra"
    start_marker=b"solid asymmetric alpha tetra"
    norm=b"facet normal -0 0 -1"
    one_vertex=b"      vertex 0.875 -0.75 0.125"
    assert raw.count(one_vertex)==3
    ni=len(raw)
    assert ni>400

    def first(old,new):
        assert old in raw,old
        return raw.replace(old,new,1)

    def cut(b,last_count,content):
        assert b.count(last_count)==1,last_count
        return b.replace(last_count,content,1)

    bad_binary_normal=bib[:84]+struct.pack("<I",0x7fc00000)+bib[88:]
    bad_binary_p=bib[:84+3*50+12]+struct.pack("<I",0x7f800000)+bib[84+3*50+16:]
    assert len(bad_binary_normal)==len(bad_binary_p)==len(bib)
    repeated_points=list(POINTS)
    repeated_points[3]=(-1.,-.75,.125)
    tiny=[(0.,0.,0.),(.00000005,0.,0.),(0.,.00000005,0.)]
    cases=[
        ("incomplete closing marker",raw[:raw.index(end_marker)],"invalid_stl","ascii.solid"),
        ("mismatched nonempty names",first(end_marker,b"endsolid another scene"),"invalid_stl","ascii.solid"),
        ("multiple blocks not silently dropped",raw+raw,"invalid_stl","ascii.solid"),
        ("extra valid-looking trailing vertex",raw+b"vertex 1 1 1\n","invalid_stl","ascii.solid"),
        ("comment is not a facet",first(b"  "+norm,b";skip me\n  "+norm),"invalid_stl","ascii.normal"),
        ("empty ASCII is not drawable",b"solid X\nendsolid X\n","empty_import","objects"),
        ("missing outer loop",first(b"    outer loop\n",b""),"invalid_stl","ascii.facets"),
        ("missing endloop",first(b"    endloop\n",b""),"invalid_stl","ascii.facets"),
        ("missing endfacet",first(b"  endfacet\n",b""),"invalid_stl","ascii.facets"),
        ("missing one vertex",first(one_vertex+b"\n",b""),"invalid_stl","ascii.vertex"),
        ("fourth vertex unsupported",first(one_vertex,one_vertex+b"\n"+one_vertex),"invalid_stl","ascii.facets"),
        ("trailing vertex fields",first(one_vertex,one_vertex+b" 0.5"),"invalid_stl","ascii.vertex"),
        ("trailing normal field",first(norm,norm+b" 1.0"),"invalid_stl","ascii.normal"),
        ("no ASCII facet attributes",first(one_vertex,one_vertex+b"\n      attribute 120"),"invalid_stl","ascii.facets"),
        ("unsupported attribute disguised as map",first(one_vertex,one_vertex+b"\n      texture reference.png"),
         "invalid_stl","ascii.facets"),
        ("invalid decimal exponent",first(one_vertex,one_vertex.replace(b"0.875",b"8.75d-1")),
         "invalid_stl","ascii.vertex"),
        ("nonfinite normal",first(norm,b"facet normal -0 nan -1"),"invalid_stl","ascii.normal"),
        ("overflow position exponent",first(one_vertex,one_vertex.replace(b"0.875",b"1e99")),
         "invalid_stl","ascii.vertex"),
        ("position above the legacy edit range",first(one_vertex,one_vertex.replace(b"0.875",b"8192.5")),
         "invalid_stl","facets[0].positions"),
        ("computed f32 degeneracy",ascii_mesh(points=repeated_points),"invalid_stl","facets[1]"),
        ("face below old area guard",ascii_mesh(points=tiny,faces=[(0,1,2)],normals=[(0.,0.,1.)]),
         "invalid_stl","facets[0]"),
        ("embedded bare carriage return",first(norm,norm+b"\r "),"invalid_stl","ascii.line"),
        ("NUL in positive-looking source",raw+b"\0","invalid_stl","facet_count"),
        ("Unicode is not ASCII",raw+b"\xc3\xa9","invalid_stl","facet_count"),
        ("solid prefix without complete word",first(start_marker,b"solidNotTheKeyword tetra"),"invalid_stl","facet_count"),
        ("late truncated binary with solid header",bib[:-1],"invalid_stl","facet_count"),
        ("extraneous byte on solid-prefixed binary",bib+b"\n","invalid_stl","facet_count"),
        ("exact framed solid binary with invalid normal",bad_binary_normal,"invalid_stl","facets[0].normal"),
        ("exact framed solid binary with nonfinite corner",bad_binary_p,"invalid_stl","facets[3].positions"),
        ("too long ASCII line",first(b"  "+norm,b" "*(513-len(norm))+norm),"import_limit","ascii.line"),
        ("too long ASCII label",first(start_marker,b"solid "+b"x"*129),"import_limit","ascii.solid"),
        ("too long ASCII number",first(one_vertex,one_vertex.replace(b"0.875",b"0."+b"0"*95)),
         "import_limit","ascii.vertex"),
    ]
    tested={}
    for label,bad,code,path in cases:
        assert bad!=raw,label
        changed.write_bytes(bad)
        for out in (prior,absent):
            tested[label]=error(import_stl(engine,changed,out),code,path)["code"]
        assert changed.read_bytes()==bad and original.read_bytes()==raw
        assert prior.read_bytes()==sentinel and not absent.exists() and set(room.iterdir())==start|{changed}

    # Third input geometry fails after several valid textual facets, while
    # appending to a real existing project. No partial scene can be installed.
    before=root/"old manual binary.json"
    initial=before.read_bytes()
    complete_last=b"      vertex -1 -0.75 1.375\n    endloop\n  endfacet\n"+end_marker
    late=cut(raw,complete_last,
               b"      vertex 0.875 -0.75 0.125\n    endloop\n  endfacet\n"+end_marker)
    changed.write_bytes(late)
    for out in (prior,absent):
        error(run(engine,"import","--scene",before,"--asset",changed,"--out",out),
              "invalid_stl","facets[3]")
    assert changed.read_bytes()==late and before.read_bytes()==initial
    assert prior.read_bytes()==sentinel and not absent.exists() and set(room.iterdir())==start|{changed}
    alias=room/"symlink aliases source.json"
    alias.symlink_to(original)
    error(import_stl(engine,original,alias),"output_conflict",str(alias))
    assert alias.is_symlink() and alias.read_bytes()==raw and original.read_bytes()==raw
    return {"typed_refusals":tested,"late_appended_facet_preserves_old_project":True,
            "source_alias_preserved":True}


def write_cap_strip(path,count):
    assert count in (87381,87382)
    # Finite connected strip, with a different dyadic row for every quad.
    # STL has no indices: three corners per facet hit the count first.
    with path.open("wb") as stream:
        stream.write(b"solid connected strip\n")
        for i in range(count):
            r=i//2
            y0,y1=r/32.,(r+1)/32.
            points=((-0.375,y0,.125),(.5,y0,.125),(.5,y1,.125),(-.375,y1,.125))
            face=(0,1,2) if i%2==0 else (0,2,3)
            stream.write(b"facet normal 0 0 1\nouter loop\n")
            for row in face:
                stream.write(("vertex %g %g %g\n" % points[row]).encode("ascii"))
            stream.write(b"endloop\nendfacet\n")
        stream.write(b"endsolid connected strip\n")
    assert path.stat().st_size<16*1024*1024


def candidate_caps(engine,root):
    room=root/"real ASCII STL geometry and file caps"
    room.mkdir()
    native=root/"old manual binary.json"
    raw=(root/"independent closed tetra ASCII.StL").read_bytes()
    norm=b"  facet normal -0 0 -1"
    first_label=b"solid asymmetric alpha tetra"
    first_number=b"vertex -1 -0.75 0.125"
    assert len(norm)<512 and raw.count(norm)==1
    test_bytes={
        "actual 512 byte line":raw.replace(norm,b" "*(512-len(norm))+norm,1),
        "actual 128 byte label":raw.replace(first_label,b"solid "+b"x"*128,1)
                                   .replace(b"endsolid asymmetric alpha tetra",b"endsolid",1),
        "actual 96 byte f32 token":raw.replace(first_number,
            b"vertex -1."+(b"0"*93)+b" -0.75 0.125",1),
    }
    for label,data in test_bytes.items():
        assert data!=raw
        source,output=room/f"{label}.stl",room/f"{label}.json"
        source.write_bytes(data)
        good(import_stl(engine,source,output))
        assert output.read_bytes()==native.read_bytes()

    beyond=room/"file one byte above 16MiB.stl"
    with beyond.open("wb") as stream:
        stream.write(raw)
        stream.truncate(16*1024*1024+1)
    prior,absent=room/"prior.json",room/"never.json"
    sentinel=b"previous output remains exact"
    prior.write_bytes(sentinel)
    cases=[("file over",beyond,"input_too_large",str(beyond))]
    for count,code,error_path in ((87381,"budget_exceeded","$"),
                                 (87382,"import_limit","facets")):
        source=room/f"{count} geometric triangles.stl"
        write_cap_strip(source,count)
        cases.append((f"{count} triangles ({3*count} actual corners)",source,code,error_path))
    result={}
    for label,source,code,path in cases:
        before_hash=digest(source.read_bytes())
        initial=set(room.iterdir())
        for out in (prior,absent):
            result[label]=error(import_stl(engine,source,out),code,path)["code"]
            assert not absent.exists() and prior.read_bytes()==sentinel
            assert digest(source.read_bytes())==before_hash and set(room.iterdir())==initial
    return {"line_label_and_number_limits_exact":True,"edge_refusals":result}


def main():
    if not __debug__:
        raise SystemExit("run this oracle without python -O")
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--check-caps",action="store_true",help="exercise actual ASCII STL geometry/text limits")
    args.add_argument("--engine",type=Path,help="candidate; omit for frozen red only")
    args.add_argument("--issued",type=Path,required=True,help="frozen R122")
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
