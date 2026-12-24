#!/usr/bin/env python3
"""Real indexed USDA faceVarying st, frozen red and a hand-expanded seam oracle."""
import argparse
import json
from pathlib import Path
import struct

from verify_compact_uv_import import digest, error, good, run, texture_png
from verify_external_skin_pose import bits,native_indices,native_rows
from verify_stock_top_textured import Glb
from verify_usda_facevarying import (
    CENTER_A,CENTER_B,NORMALS,POINTS,SOURCE_I,STAGE,ST_THREE_A,ST_THREE_B,
    ST_TWO,T_ROUNDS_TO_SAME_V,T_ZERO,U_NEG_ZERO,U_POS_ZERO,f32,import_asset,
    exact_model,mesh,texture_frame,
)

WARNING="USDA indexed faceVarying st was expanded into vertex UVs and seam points."
ST_TABLE=[ST_THREE_B,CENTER_B,U_NEG_ZERO,CENTER_A,ST_TWO,ST_THREE_A,
          T_ZERO,U_POS_ZERO,CENTER_B,T_ROUNDS_TO_SAME_V,(-.8125,1.375)]
# Table IDs 1 and 8 have exactly equal values but deliberately define a seam
# at source point 0; table ID 4 is used by two distinct original points.
SELECTORS=(4,3,2, 4,1,4, 6,8,0, 7,1,9)
ORDER=(0,1,2,3,4,0,0,3,1,4)
INDEX=(2,0,1, 3,5,2, 4,6,7, 8,5,9)
GOLD_ST=[CENTER_A,U_NEG_ZERO,ST_TWO,ST_TWO,T_ZERO,CENTER_B,CENTER_B,
         ST_THREE_B,U_POS_ZERO,T_ROUNDS_TO_SAME_V]


def indexed_mesh(no, points, normals, topology, table, selector, *, mode="faceVarying"):
    template=mesh(no,points,normals,topology,table,mode)
    needle="        int[] faceVertexCounts"
    assert template.count(needle)==1
    return template.replace(needle,f"        int[] primvars:st:indices = {list(selector)}\n"+needle,1)


def indexed(path, *, table=ST_TABLE, selector=SELECTORS, mixed=False):
    first=indexed_mesh(0,POINTS,NORMALS,SOURCE_I,table,selector)
    if mixed:
        first+=mesh(1,[(1.4,-.6,.25),(2.2,-.6,.25),(1.8,.46,.25)],[(0.,0.,1.)]*3,
                    [0,1,2],None,"vertex")
    path.write_text(STAGE % first,encoding="ascii")


def expanded(path, *, st=GOLD_ST, mixed=False):
    first=mesh(0,[POINTS[i] for i in ORDER],[NORMALS[i] for i in ORDER],INDEX,st,"vertex")
    if mixed:
        first+=mesh(1,[(1.4,-.6,.25),(2.2,-.6,.25),(1.8,.46,.25)],[(0.,0.,1.)]*3,
                    [0,1,2],None,"vertex")
    path.write_text(STAGE % first,encoding="ascii")


def frozen(issued,room):
    source=room/"independent indexed seam.UsDa"
    indexed(source)
    raw=source.read_bytes()
    occupied,absent=room/"prior.scene.json",room/"never.scene.json"
    sentinel=b"previous valid user output unchanged"
    occupied.write_bytes(sentinel)
    initial=set(room.iterdir())
    refused=[error(import_asset(issued,source,out),"unsupported_usda","usda.mesh.faceVertexCounts")
             for out in (occupied,absent)]
    assert source.read_bytes()==raw and occupied.read_bytes()==sentinel and not absent.exists()
    assert set(room.iterdir())==initial

    png=room/"nonuniform test chart.png"
    png.write_bytes(texture_png("base"))
    hashes={}
    for tag,st in (("expanded indexed seam",GOLD_ST),("collapsed seam",[GOLD_ST[i] for i in ORDER]),
                   ("wrong V sense",[(s,f32(1.-f32(t))) for s,t in GOLD_ST])):
        asset,native=room/f"{tag}.usda",room/f"{tag}.scene.json"
        expanded(asset,st=st)
        receipt=good(import_asset(issued,asset,native))["import"]
        assert (receipt["objects"],receipt["vertices"],receipt["triangles"])==(1,10,4)
        hashes[tag],_=texture_frame(issued,native,png,tag,room)
    assert len(set(hashes.values()))==len(hashes),hashes

    plain=room/"literal unindexed equivalent.usda"
    plain_model=room/"literal unindexed equivalent.scene.json"
    plain.write_text(STAGE % mesh(0,POINTS,NORMALS,SOURCE_I,[ST_TABLE[i] for i in SELECTORS],"faceVarying"),
                     encoding="ascii")
    receipt=good(import_asset(issued,plain,plain_model))["import"]
    # Numeric UV and CPU visible samples agree, but R117's unindexed form
    # cannot express the sharing topology of distinct equal-valued indices.
    assert receipt["vertices"]==9 and receipt["triangles"]==4
    plain_pixels,_=texture_frame(issued,plain_model,png,"legacy unindexed numeric equivalent",room)
    assert plain_pixels==hashes["expanded indexed seam"]
    return {"frozen_indexed_refusal":refused,"no_writes":True,"authored_indexed_sha256":digest(raw),
            "indexed_baked_vertices":10,"legacy_unindexed_vertices":9,"triangles":4,
            "reference_cpu_pixel_sha256":hashes,"independent_corner_index_aliases":list(INDEX)}


def exact_glb(path):
    g=Glb(path)
    prim,=g.doc["meshes"][0]["primitives"]
    assert set(prim["attributes"])=={"POSITION","NORMAL","TEXCOORD_0"}
    expected = {"POSITION":([POINTS[i] for i in ORDER],"VEC3"),
                "NORMAL":([NORMALS[i] for i in ORDER],"VEC3"),
                "TEXCOORD_0":([(f32(s),f32(1.-f32(t))) for s,t in GOLD_ST],"VEC2")}
    for label,(rows,shape) in expected.items():
        _,_,raw=g.accessor(prim["attributes"][label],shape,(5126,),len(rows),34962)
        assert raw==b"".join(bits(row) for row in rows),label
    _,fmt,raw=g.accessor(prim["indices"],"SCALAR",(5123,5125),len(INDEX),34963)
    assert [i for (i,) in fmt.iter_unpack(raw)] == list(INDEX)


def candidate(engine,issued,root):
    room=root/"actual candidate"
    room.mkdir()
    original=root/"independent indexed seam.UsDa"
    raw=original.read_bytes()
    baked=root/"expanded indexed seam.scene.json"
    native=room/"new indexed corner result.scene.json"
    result=good(import_asset(engine,original,native))["import"]
    independent=good(import_asset(issued,root/"expanded indexed seam.usda",room/"frozen explicit vertex.scene.json"))["import"]
    assert (result["objects"],result["vertices"],result["triangles"]) == (1,10,4)
    assert result["warnings"] == [WARNING,"USDA has no scene materials; imported meshes use the default material."]
    assert {k:v for k,v in result.items() if k != "warnings"} == {k:v for k,v in independent.items() if k != "warnings"}
    assert native.read_bytes() == baked.read_bytes() == (room/"frozen explicit vertex.scene.json").read_bytes()
    doc=exact_model(native,ORDER,INDEX,GOLD_ST)
    obj=doc["objects"][0]["geometry"]
    coords=native_rows(obj["uv"],2)
    assert bits(coords[5]) == bits(coords[6])
    assert bits(native_rows(obj["positions"],3)[5]) == bits(native_rows(obj["positions"],3)[6])
    assert INDEX[4] == INDEX[10] == 5 and INDEX[7] == 6 and INDEX[0] != INDEX[3]
    assert SELECTORS[0] == SELECTORS[3] and SOURCE_I[0] != SOURCE_I[3]
    for label in ("expanded indexed seam","literal unindexed equivalent"):
        match=room/f"candidate old {label}.scene.json"
        good(import_asset(engine,root/f"{label}.usda",match))
        assert match.read_bytes()==(root/f"{label}.scene.json").read_bytes()

    permuted=room/"table rows reversed and selectors readdressed.usda"
    transformed=room/"permuted table same editable geometry.scene.json"
    indexed(permuted,table=ST_TABLE[::-1],selector=[len(ST_TABLE)-1-i for i in SELECTORS])
    good(import_asset(engine,permuted,transformed))
    assert transformed.read_bytes()==native.read_bytes()

    portable=room/"native only"
    portable.mkdir()
    moved=portable/"only editable scene.scene.json"
    native.rename(moved)
    parked=room/"source temporarily moved aside.UsDa"
    original.rename(parked)
    try:
        assert set(portable.iterdir())=={moved} and not original.exists()
        wire=room/"actual ordinary GLB.glb"
        old_wire=room/"frozen ordinary GLB.glb"
        uv_out=room/"actual ordinary USDA.usda"
        old_uv_out=room/"frozen ordinary USDA.usda"
        for runner,src,glb_out,usd_out in ((engine,moved,wire,uv_out),(issued,baked,old_wire,old_uv_out)):
            good(run(runner,"export","--scene",src,"--out",glb_out))
            good(run(runner,"export","--scene",src,"--out",usd_out))
        assert wire.read_bytes()==old_wire.read_bytes() and uv_out.read_bytes()==old_uv_out.read_bytes()
        assert "primvars:st:indices" not in uv_out.read_text()
        assert 'interpolation = "vertex"' in uv_out.read_text()
        exact_glb(wire)
        chart=root/"nonuniform test chart.png"
        actual_rgb,actual_png=texture_frame(engine,moved,chart,"actual indexed seam after reopen",room)
        old_rgb,old_png=texture_frame(issued,baked,chart,"frozen manually baked seam",room)
        assert (actual_rgb,actual_png)==(old_rgb,old_png)
    finally:
        parked.rename(original)
    assert original.read_bytes()==raw

    mixed,old_mixed=room/"indexed and bare siblings.usda",room/"expanded and bare siblings.usda"
    indexed(mixed,mixed=True)
    expanded(old_mixed,mixed=True)
    mixed_new,mixed_old=room/"mixed indexed native.scene.json",room/"mixed explicit old.scene.json"
    rr=good(import_asset(engine,mixed,mixed_new))["import"]
    good(import_asset(issued,old_mixed,mixed_old))
    assert mixed_new.read_bytes()==mixed_old.read_bytes()
    assert (rr["objects"],rr["vertices"],rr["triangles"])==(2,13,5)
    appended=room/"new assets appended without changing original.scene.json"
    good(run(engine,"import","--scene",baked,"--asset",mixed,"--out",appended))
    built=json.loads(appended.read_bytes())
    assert (built["camera"],built["light"])==(doc["camera"],doc["light"])
    assert [ob["id"] for ob in built["objects"]]==["import-Mesh_0","import-Mesh_0-2","import-Mesh_1"]
    assert built["objects"][0]==doc["objects"][0]
    assert built["objects"][1]["geometry"]==doc["objects"][0]["geometry"]
    return {"distinct_equal_row_aliases_retained":True,"shared_table_row_does_not_weld_points":True,
            "reordered_table_semantics_exact":True,"whole_native_GLb_USDA_exact":True,
            "old_unindexed_and_vertex_exact":True,"mixed_append_existing_camera_unchanged":True,
            "textured_CPU_pixels_sha256":actual_rgb}


def candidate_refusals(engine,root):
    room=root/"typed indexed refusals"
    room.mkdir()
    original=root/"independent indexed seam.UsDa"
    raw=original.read_text(encoding="ascii")
    changed,prior,absent=(room/name for name in ("changed.usda","prior.scene.json","never.scene.json"))
    sentinel=b"protect previous native output"
    prior.write_bytes(sentinel)

    def form(table=ST_TABLE,selectors=SELECTORS,mode="faceVarying",points=POINTS,normals=NORMALS):
        return STAGE % indexed_mesh(0,points,normals,SOURCE_I,table,selectors,mode=mode)

    cases=[
        ("negative selector",form(selectors=(*SELECTORS[:-1],-1)),"invalid_usda","usda.mesh.primvars:st:indices"),
        ("out of range equal to table size",form(selectors=(*SELECTORS[:-1],len(ST_TABLE))),"invalid_usda","usda.mesh.primvars:st:indices"),
        ("large but representable selector",form(selectors=(*SELECTORS[:-1],4294967295)),"invalid_usda","usda.mesh.primvars:st:indices"),
        ("noninteger selector",form(selectors=(*SELECTORS[:-1],1.5)),"invalid_usda","usda.mesh.primvars:st:indices"),
        ("selector outside integer representation",form(selectors=(*SELECTORS[:-1],4294967296)),"invalid_usda","usda.mesh.primvars:st:indices"),
        ("one selector too few",form(selectors=SELECTORS[:-1]),"invalid_usda","usda.mesh.primvars:st:indices"),
        ("one selector too many",form(selectors=(*SELECTORS,1)),"invalid_usda","usda.mesh.primvars:st:indices"),
        ("explicit empty selectors",form(selectors=()),"invalid_usda","usda.mesh.primvars:st:indices"),
        ("empty st value table",form(table=[]),"invalid_usda","usda.mesh.primvars:st"),
        ("nonfinite unused table row",form(table=[*ST_TABLE[:-1],(float("nan"),0.)]),"invalid_usda","usda.mesh.primvars:st"),
        ("nonfinite visible table row",form(table=[*ST_TABLE[:1],(0.,float("inf")),*ST_TABLE[2:]]),"invalid_usda","usda.mesh.primvars:st"),
        ("unsupported indexed vertex",form(table=ST_TABLE[:len(POINTS)],selectors=tuple(range(len(POINTS))),mode="vertex"),
         "unsupported_usda","usda.mesh.faceVertexCounts"),
        ("unsupported indexed varying",form(table=ST_TABLE[:len(POINTS)],selectors=tuple(range(len(POINTS))),mode="varying"),
         "unsupported_usda","usda.mesh.primvars:st"),
        ("unsupported indexed metadata element size",raw.replace('interpolation = "faceVarying"',
             'interpolation = "faceVarying"\n            elementSize = 2'),"unsupported_usda","usda.mesh.primvars:st"),
        ("unsupported unauthored row metadata",raw.replace('interpolation = "faceVarying"',
             'interpolation = "faceVarying"\n            unauthoredValuesIndex = 0'),"unsupported_usda","usda.mesh.primvars:st"),
        ("unsupported time sampled selector",raw.replace("primvars:st:indices =", "primvars:st:indices.timeSamples ="),
         "unsupported_usda","usda.mesh.faceVertexCounts"),
        ("indexed st does not drop unreferenced points",form(points=[*POINTS,(2.,2.,.25)],normals=[*NORMALS,(0.,0.,1.)]),
         "invalid_usda","usda.mesh.faceVertexIndices"),
    ]
    tested={}
    start=set(room.iterdir())
    for label,bad,code,path in cases:
        assert bad != raw,label
        changed.write_text(bad,encoding="ascii")
        for out in (prior,absent):
            tested[label]=error(import_asset(engine,changed,out),code,path)["code"]
        assert changed.read_text(encoding="ascii")==bad and original.read_text(encoding="ascii")==raw
        assert prior.read_bytes()==sentinel and not absent.exists() and set(room.iterdir())==start|{changed}

    # A finite decimal strictly above the f32 midpoint next to 0.5. After
    # decoding it as float32 the V reflection is 0x3efffffe; deferring the
    # one round until after the subtraction would produce 0x3effffff.
    half=room/"precise referenced table row.usda"
    token="0.50000002980232238769531250000000000001"
    text=raw.replace(repr(CENTER_A),f"({CENTER_A[0]}, {token})")
    assert text.count(token)==1
    half.write_text(text,encoding="ascii")
    cooked=room/"exact source before V reflection.scene.json"
    good(import_asset(engine,half,cooked))
    got=json.loads(cooked.read_bytes())["objects"][0]["geometry"]["uv"][0][1]
    assert struct.unpack("<I",bits([got]))[0]==0x3EFFFFFE

    # Valid first mesh and existing native project cannot be installed in
    # parts if the second indexed mesh has a bad final selector.
    head=indexed_mesh(0,POINTS,NORMALS,SOURCE_I,ST_TABLE,SELECTORS)
    tail=indexed_mesh(1,POINTS,NORMALS,SOURCE_I,ST_TABLE,(*SELECTORS[:-1],-1))
    changed.write_text(STAGE % (head+tail),encoding="ascii")
    existing=root/"expanded indexed seam.scene.json"
    initial=existing.read_bytes()
    error(run(engine,"import","--scene",existing,"--asset",changed,"--out",prior),
          "invalid_usda","usda.mesh.primvars:st:indices")
    assert existing.read_bytes()==initial and prior.read_bytes()==sentinel and not absent.exists()
    return {"typed_refusals":tested,"late_second_mesh_preserves_original_and_prior":True,
            "authored_f32_then_single_V_word":"3efffffe"}


def aggregate_alias_asset(path, target):
    # A physically connected strip of 43,691 quads / 87,382 triangles using
    # a real tiny indexed st table, preceded by our 10-vertex indexed seam.
    # Until specific reuses in the last few faces, the 17-slot cycle cannot
    # repeat on the same point: consecutive uses are closer than 17 corners.
    quads=43691
    points=[(x,r/32.,.125) for r in range(quads+1) for x in (0.,.5)]
    normals=[(0.,0.,1.)]*len(points)
    topology=[i+j for i in range(0,quads*2,2) for j in (0,1,3,0,3,2)]
    table=[(float(i),.25) for i in range(17)]
    selectors=[i%len(table) for i in range(len(topology))]
    first={}
    alternatives=[]
    for i,(point,row) in enumerate(zip(topology,selectors,strict=True)):
        if point not in first:
            first[point]=row
        else:
            assert first[point] != row
            alternatives.append((i,first[point]))
    need=len(topology)-(target-10)
    assert need in (11,12)
    for i,row in alternatives[-need:]:
        selectors[i]=row
    assert len(set(zip(topology,selectors,strict=True)))+10==target
    main=indexed_mesh(0,POINTS,NORMALS,SOURCE_I,ST_TABLE,SELECTORS)
    stress=indexed_mesh(1,points,normals,topology,table,selectors)
    path.write_text(STAGE % (main+stress),encoding="ascii")
    assert path.stat().st_size < 16*1024*1024


def candidate_caps(engine,root):
    room=root/"real source and expanded geometry caps"
    room.mkdir()
    absent,prior=room/"never.scene.json",room/"prior.scene.json"
    prior.write_bytes(b"old stable native")
    sentinel=prior.read_bytes()
    at_table=room/"262144 authored finite table rows.usda"
    over_table=room/"262145 authored finite table rows.usda"
    # All extra rows are unused but finite. In-budget rows must not create
    # geometry or alter shape; an oversized table fails independently.
    large=ST_TABLE+[(.25,-.75)]*(262144-len(ST_TABLE))
    indexed(at_table,table=large)
    indexed(over_table,table=[*large,(.25,-.75)])
    at_output=room/"table at bound native.scene.json"
    good(import_asset(engine,at_table,at_output))
    assert at_output.read_bytes()==(root/"expanded indexed seam.scene.json").read_bytes()
    cases=[("table one over",over_table,"import_limit","usda.mesh.primvars:st")]
    for total,code,path in ((262144,"budget_exceeded","$"),
                            (262145,"import_limit","usda.mesh.primvars:st")):
        source=room/f"{total} aggregate vertices.usda"
        aggregate_alias_asset(source,total)
        cases.append((f"actual aggregate {total}",source,code,path))
    for selectors,code in ((3*524288,"invalid_usda"),(3*524288+1,"import_limit")):
        source=room/f"{selectors} selectors.usda"
        # Tiny reference topology deliberately isolates the full selector
        # array cap from triangle and table budgets.
        literal=STAGE % indexed_mesh(0,POINTS,NORMALS,SOURCE_I,ST_TABLE,[0])
        source.write_text(literal.replace("primvars:st:indices = [0]",
                           "primvars:st:indices = ["+",".join(["0"]*selectors)+"]",1),encoding="ascii")
        assert source.stat().st_size<16*1024*1024
        cases.append((f"actual selector count {selectors}",source,code,"usda.mesh.primvars:st:indices"))
    found={}
    for label,source,code,path in cases:
        before=source.read_bytes()
        for out in (absent,prior):
            found[label]=error(import_asset(engine,source,out),code,path)["code"]
            assert not absent.exists() and prior.read_bytes()==sentinel and source.read_bytes()==before
    return {"table_at_262144_same_native":True,"edge_refusals":found}


def main():
    if not __debug__:
        raise SystemExit("run this oracle without python -O")
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--engine",type=Path,help="candidate; omit for frozen red only")
    args.add_argument("--check-caps",action="store_true",help="emit actual table, selector and aggregate geometry caps")
    args.add_argument("--issued",type=Path,required=True,help="frozen R118")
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
