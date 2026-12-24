#!/usr/bin/env python3
"""Real USDA faceVarying normals; frozen refusal and independent hard edges."""
import argparse
import json
from pathlib import Path
import struct

from verify_compact_uv_import import digest, error, good, render, run, texture_png
from verify_external_skin_pose import bits, native_indices, native_rows
from verify_stock_top_textured import Glb
from verify_usda_facevarying import CAMERA, LIGHT, STAGE, f32, import_asset, mesh, texture_frame

# Fold two panels across the x-axis of this shared-center triangle fan:
# z = .25 below Y=0, z = .25 - (.75 * y) above it. A and B face
# those two real planes. The fourth triangle intentionally authors B at
# the central corner instead of the flat geometric normal.
POINTS = [(.125, 0., .25), (-1., -.9375, .25), (1.125, 0., .25),
          (.875, 1., -.5), (-1., 0., .25)]
A, AS, B = (0., 0., 1.), (-0., 0., 1.), (-0., .6, .8)
SOURCE_I = (2, 0, 1, 3, 0, 2, 4, 0, 3, 1, 0, 4)
CORNER_N = [A, A, A, B, B, B, B, B, B, AS, B, A]
ST_TABLE = [(.0625, .65625), (.59375, .8125), (-0., .75), (-.375, .1),
            (.8125, 1.1875), (.75, -.125), (1.125, 0.), (+0., .75),
            (.59375, .8125), (1.125, 2.**-25), (-.8125, 1.375)]
SELECTORS = (4, 3, 2, 4, 1, 4, 6, 8, 0, 2, 1, 9)
INDEXED_ORDER = (0, 1, 2, 3, 4, 0, 2, 0, 3, 1, 4)
INDEXED_I = (2, 0, 1, 3, 5, 6, 4, 7, 8, 9, 5, 10)
INDEXED_N = [A, A, A, B, B, B, B, B, B, AS, A]
INDEXED_ST = [ST_TABLE[i] for i in (3, 2, 4, 4, 6, 1, 4, 8, 0, 2, 9)]
NORMAL_ORDER = (0, 1, 2, 3, 4, 0, 2, 1, 4)
NORMAL_I = (2, 0, 1, 3, 5, 6, 4, 5, 3, 7, 5, 8)
NORMAL_N = [A, A, A, B, B, B, B, AS, A]
UV_VERTEX = [ST_TABLE[i] for i in (3, 2, 4, 4, 6)]
UNINDEXED_ORDER = (0, 1, 2, 3, 4, 0, 2, 3, 1, 4)
UNINDEXED_I = (2, 0, 1, 3, 5, 6, 4, 5, 7, 8, 5, 9)
UNINDEXED_N = [A, A, A, B, B, B, B, B, AS, A]
UNINDEXED_ST = [ST_TABLE[i] for i in (3, 2, 4, 4, 6, 1, 4, 0, 2, 9)]
SMOOTH = [A, A, A, B, B]


def authored(no=0, *, mode="indexed", points=POINTS, topology=SOURCE_I,
             normals=CORNER_N, normal_mode="faceVarying",
             table=ST_TABLE, selectors=SELECTORS):
    st = [table[i] for i in selectors] if mode == "unindexed" else {
        "indexed": table, "vertex": UV_VERTEX, "none": None}[mode]
    uv_mode = "faceVarying" if mode in ("indexed", "unindexed") else "vertex"
    body = mesh(no, points, normals, topology, st, uv_mode)
    old = '            interpolation = "vertex"'
    assert old in body.split("primvars:st")[0]
    body = body.replace(old, f'            interpolation = "{normal_mode}"', 1)
    if mode == "indexed":
        counts = "        int[] faceVertexCounts"
        body = body.replace(counts, f"        int[] primvars:st:indices = {list(selectors)}\n" + counts, 1)
    return body


def expanded(no=0, *, order=INDEXED_ORDER, triangles=INDEXED_I,
             normals=INDEXED_N, st=INDEXED_ST):
    return mesh(no, [POINTS[i] for i in order], normals, triangles, st, "vertex")


def stage(path, body):
    path.write_text(STAGE % body, encoding="ascii")


def plain_frame(engine, native, tag, root):
    doc=json.loads(native.read_bytes())
    doc.update(camera=CAMERA, light=LIGHT)
    fixed=root/f"{tag} fixed.scene.json"
    fixed.write_text(json.dumps(doc,separators=(",",":"),allow_nan=False),encoding="utf-8")
    shot=root/f"{tag} fixed.png"
    return render(engine,fixed,shot)["pixel_sha256"],shot.read_bytes()


def frozen(issued, root):
    source=root/"shared points corner-authored normals.UsDa"
    stage(source, authored())
    raw=source.read_bytes()
    prior,absent=root/"prior.scene.json",root/"never.scene.json"
    sentinel=b"previous editable file unchanged on old profile refusal"
    prior.write_bytes(sentinel)
    start=set(root.iterdir())
    refused=[error(import_asset(issued,source,out),"invalid_usda","usda.mesh.normals")
             for out in (prior,absent)]
    assert source.read_bytes()==raw and prior.read_bytes()==sentinel and not absent.exists()
    assert set(root.iterdir())==start
    # Valid one-triangle face-varying input of the same length as the point
    # array still hit the old explicit "vertex" check, not a row limit.
    equal=root/"equal-length face-corner normals.usda"
    stage(equal,authored(mode="none",points=POINTS[:3],topology=SOURCE_I[:3],
                         normals=[A,AS,B]))
    same_count=error(import_asset(issued,equal,absent),"unsupported_usda","usda.mesh.normals")
    assert not absent.exists()
    rgba=root/"independent color chart.png"
    rgba.write_bytes(texture_png("base"))
    hashes={}
    for tag,normals in (("expanded hard-edge seam",INDEXED_N),
                        ("collapsed authored normals",[SMOOTH[i] for i in INDEXED_ORDER])):
        asset,native=root/f"{tag}.usda",root/f"{tag}.scene.json"
        stage(asset,expanded(normals=normals))
        receipt=good(import_asset(issued,asset,native))["import"]
        assert (receipt["vertices"],receipt["triangles"])==(11,4)
        hashes[tag],_=texture_frame(issued,native,rgba,tag,root)
    assert len(set(hashes.values()))==2,hashes
    wire=root/"independent hard-edge control.glb"
    good(run(issued,"export","--scene",root/"expanded hard-edge seam.scene.json","--out",wire))
    return {"authored_source_sha256":digest(raw), "authored_vertices":5, "corners":12,
            "baked_vertices":11, "triangles":4, "frozen_corner_normals_refusal":refused,
            "frozen_equal_length_refusal":same_count, "frozen_no_writes":True,
            "actual_textured_CPU_hard_edge_counterfactuals":hashes,
            "independent_index_aliases":list(INDEXED_I), "independent_GLb_sha256":digest(wire.read_bytes())}


NORMAL_WARNING = "USDA faceVarying normals were expanded into vertex normals and seam points."
MATERIAL_WARNING = "USDA has no scene materials; imported meshes use the default material."
UV_WARNINGS = {
    "indexed": "USDA indexed faceVarying st was expanded into vertex UVs and seam points.",
    "unindexed": "USDA faceVarying st was expanded into vertex UVs and seam points.",
}
FIXTURES = {
    "indexed": (INDEXED_ORDER, INDEXED_I, INDEXED_N, INDEXED_ST),
    "unindexed": (UNINDEXED_ORDER, UNINDEXED_I, UNINDEXED_N, UNINDEXED_ST),
    "vertex": (NORMAL_ORDER, NORMAL_I, NORMAL_N, [UV_VERTEX[i] for i in NORMAL_ORDER]),
    "none": (NORMAL_ORDER, NORMAL_I, NORMAL_N, None),
}


def exact_project(path, case):
    order, triangles, normals, st = case
    project=json.loads(path.read_bytes())
    ob,=project["objects"]
    geo=ob["geometry"]
    assert not project.get("images") and not any(k.endswith("_texture") for k in ob)
    assert (ob["material"]["base_color"],ob["material"]["roughness"],ob["material"]["metallic"])==(
        [.8,.8,.8],.8,0.)
    native_p=native_rows(geo["positions"],3)
    world=[tuple(f32(f32(offset)+f32(value)) for offset,value in zip(ob["position"],row,strict=True))
           for row in native_p]
    expected_uv=[(f32(u),f32(1.-f32(v))) for u,v in st] if st is not None else []
    assert [bits(row) for row in world] == [bits(POINTS[i]) for i in order]
    assert [bits(row) for row in native_rows(geo["normals"],3)] == [bits(n) for n in normals]
    assert [bits(row) for row in native_rows(geo.get("uv",[]),2)] == [bits(uv) for uv in expected_uv]
    assert native_indices(geo["indices"]) == list(triangles)
    return project


def exact_glb(path, case):
    order, triangles, normals, st=case
    asset=Glb(path)
    prim,=asset.doc["meshes"][0]["primitives"]
    want={"POSITION":([POINTS[i] for i in order],"VEC3"),
          "NORMAL":(normals,"VEC3")}
    if st is not None:
        want["TEXCOORD_0"]=([(f32(u),f32(1.-f32(v))) for u,v in st],"VEC2")
    assert set(prim["attributes"])==set(want)
    for name,(expected,shape) in want.items():
        _,_,raw=asset.accessor(prim["attributes"][name],shape,(5126,),len(expected),34962)
        assert raw==b"".join(bits(row) for row in expected),name
    _,fmt,raw=asset.accessor(prim["indices"],"SCALAR",(5123,5125),len(triangles),34963)
    assert [i for (i,) in fmt.iter_unpack(raw)] == list(triangles)
    assert not asset.doc.get("images") and not asset.doc.get("animations") and not asset.doc.get("skins")


def candidate(engine, issued, root):
    room=root/"actual candidate"
    room.mkdir()
    portable=room/"native only after moving source aside"
    portable.mkdir()
    original=root/"shared points corner-authored normals.UsDa"
    raw=original.read_bytes()
    chart=root/"independent color chart.png"
    summaries={}
    for mode,case in FIXTURES.items():
        order,triangles,normals,st=case
        source=original if mode=="indexed" else room/f"{mode} corner normals.usda"
        if source != original:
            stage(source,authored(mode=mode))
        source_data=source.read_bytes()
        baked=room/f"{mode} manually expanded.usda"
        baked_native=room/f"{mode} manual frozen.scene.json"
        stage(baked,expanded(order=order,triangles=triangles,normals=normals,st=st))
        old=good(import_asset(issued,baked,baked_native))["import"]
        editable=room/f"{mode} actual.scene.json"
        result=good(import_asset(engine,source,editable))["import"]
        assert (result["objects"],result["vertices"],result["triangles"]) == (1,len(order),4)
        assert result["warnings"] == [NORMAL_WARNING] + ([UV_WARNINGS[mode]] if mode in UV_WARNINGS else []) + [
            MATERIAL_WARNING]
        assert {k:v for k,v in result.items() if k != "warnings"} == {k:v for k,v in old.items() if k != "warnings"}
        assert editable.read_bytes()==baked_native.read_bytes()
        exact_project(editable,case)
        moved=portable/editable.name
        editable.rename(moved)
        parked=room/f"{mode} source moved aside.UsDa"
        source.rename(parked)
        try:
            assert not source.exists() and moved.is_file() and all(p.name.endswith(".scene.json") for p in portable.iterdir())
            binary=room/f"{mode} actual old-style GLB.glb"
            old_binary=room/f"{mode} frozen fallback.glb"
            textual=room/f"{mode} actual old-style USDA.usda"
            old_textual=room/f"{mode} frozen fallback.usda"
            for runner,path,glb_out,usd_out in ((engine,moved,binary,textual),(issued,baked_native,old_binary,old_textual)):
                good(run(runner,"export","--scene",path,"--out",glb_out))
                good(run(runner,"export","--scene",path,"--out",usd_out))
            assert binary.read_bytes()==old_binary.read_bytes()
            assert textual.read_bytes()==old_textual.read_bytes()
            assert 'interpolation = "faceVarying"' not in textual.read_text()
            assert "primvars:st:indices" not in textual.read_text()
            exact_glb(binary,case)
            if st is None:
                actual_png=plain_frame(engine,moved,mode+" authored normals",room)
                old_png=plain_frame(issued,baked_native,mode+" manually baked",room)
            else:
                actual_png=texture_frame(engine,moved,chart,mode+" authored normals",room)
                old_png=texture_frame(issued,baked_native,chart,mode+" manually baked",room)
            assert actual_png==old_png
        finally:
            parked.rename(source)
        assert source.read_bytes()==source_data
        old_project=room/f"{mode} same old vertex-input reimport.scene.json"
        good(import_asset(engine,baked,old_project))
        assert old_project.read_bytes()==baked_native.read_bytes()
        summaries[mode]={"exact_native_GLb_USDA":True,"vertices":len(order),"triangles":4,
                         "CPU_pixel_sha256":actual_png[0]}
    assert original.read_bytes()==raw
    assert summaries["indexed"]["CPU_pixel_sha256"]==summaries["unindexed"]["CPU_pixel_sha256"]
    assert INDEXED_I[4]==INDEXED_I[10] and INDEXED_I[4]!=INDEXED_I[7]
    assert bits(INDEXED_ST[5])==bits(INDEXED_ST[7]) and bits(INDEXED_N[5])==bits(INDEXED_N[7])
    assert bits(INDEXED_N[1])!=bits(INDEXED_N[9]) and INDEXED_N[1]==INDEXED_N[9]
    assert bits(INDEXED_ST[2])==bits(INDEXED_ST[6]) and bits(INDEXED_N[2])!=bits(INDEXED_N[6])

    # The normals are authored vectors, not regenerated or constrained to
    # positive alignment with the geometric face. A valid opposite source
    # vector must not be averaged with A or replaced with computed B.
    opposite=room/"opposite authored normal on one side.usda"
    opposite_rows=list(CORNER_N)
    opposite_rows[5]=(0.,0.,-1.)
    stage(opposite,authored(normals=opposite_rows))
    opposite_native=room/"opposite is preserved.scene.json"
    good(import_asset(engine,opposite,opposite_native))
    gold=list(INDEXED_N)
    gold[6]=(0.,0.,-1.)
    opposite_case=(INDEXED_ORDER,INDEXED_I,gold,INDEXED_ST)
    exact_project(opposite_native,opposite_case)
    opposite_binary=room/"opposite baked.glb"
    good(run(engine,"export","--scene",opposite_native,"--out",opposite_binary))
    exact_glb(opposite_binary,opposite_case)

    # Above the midpoint for exact f32 n.y=0x3f19999b. Parsing via f64 or
    # needlessly renormalizing after accepting a unit row can lose this bit.
    precise=room/"precise authored normal words.usda"
    precise_rows=list(CORNER_N)
    marker=(0.375,.6,.8)
    precise_rows[8]=marker
    source=authored(normals=precise_rows)
    token="0.60000005364418029785156250000000000001"
    assert source.count(str(marker))==1
    stage(precise,source.replace(str(marker),f"(-0.0, {token}, 0.8)",1))
    precise_native=room/"precise normal stored without re-normalization.scene.json"
    good(import_asset(engine,precise,precise_native))
    value=struct.unpack("<f",struct.pack("<I",0x3f19999b))[0]
    gold=list(INDEXED_N)
    gold[8]=(-0.,value,.8)
    precise_case=(INDEXED_ORDER,INDEXED_I,gold,INDEXED_ST)
    exact_project(precise_native,precise_case)
    precise_binary=room/"precise normal baked.glb"
    good(run(engine,"export","--scene",precise_native,"--out",precise_binary))
    exact_glb(precise_binary,precise_case)

    # R119 indexed st with *vertex* normals must still retain its old
    # alias/material/warning output, even in a stage next to the new route.
    old_mesh=authored(1,normals=SMOOTH,normal_mode="vertex")
    mixed=room/"new corner shading and old indexed st.usda"
    stage(mixed,authored()+old_mesh)
    reference=room/"independent mixed stage.usda"
    stage(reference,expanded()+old_mesh)
    old_mixed=room/"frozen explicit mixed stage.scene.json"
    got_mixed=room/"candidate mixed stage.scene.json"
    good(import_asset(issued,reference,old_mixed))
    good(import_asset(engine,mixed,got_mixed))
    assert old_mixed.read_bytes()==got_mixed.read_bytes()
    return {"UV_profiles":summaries,"signed_zero_and_equal_UV_table_aliases_retained":True,
            "opposite_normal_GLb_exact":True,"direct_f32_normal_word":"3f19999b",
            "legacy_vertex_and_mixed_exact":True,"native_relocated_without_source":True}


def candidate_refusals(engine, root):
    room=root/"typed corner shading refusals"
    room.mkdir()
    original=root/"shared points corner-authored normals.UsDa"
    raw=original.read_text(encoding="ascii")
    path_normal="usda.mesh.normals"
    path_uv="usda.mesh.primvars:st"
    path_sel="usda.mesh.primvars:st:indices"
    changed, prior, absent=(room/name for name in ("changed.usda","prior.scene.json","never.scene.json"))
    sentinel=b"protect previous native output"
    prior.write_bytes(sentinel)
    start=set(room.iterdir())

    def form(**kwargs):
        return STAGE % authored(**kwargs)

    def wrong_normal(n):
        return form(normals=[*CORNER_N[:-1],n])

    expected=[
        ("too few normals",form(normals=CORNER_N[:-1]),"invalid_usda",path_normal),
        ("too many normals",form(normals=[*CORNER_N,A]),"invalid_usda",path_normal),
        ("empty normals",form(normals=[]),"invalid_usda",path_normal),
        ("late zero normal",wrong_normal((0.,0.,0.)),"invalid_usda",path_normal),
        ("late nonunit normal",wrong_normal((0.,0.,.999)),"invalid_usda",path_normal),
        ("late nonfinite normal",raw.replace(str(A)+"] (", "(0.0, nan, 1.0)] (",1),
         "invalid_usda",path_normal),
        ("late f32 overflow",raw.replace(str(A)+"] (", "(0.0, 1e99, 1.0)] (",1),
         "invalid_usda",path_normal),
        ("malformed last tuple",raw.replace(str(A)+"] (", "(0.0, 1.0)] (",1),
         "invalid_usda",path_normal),
        ("bad normal storage type",raw.replace("normal3f[] normals","normal3d[] normals",1),
         "unsupported_usda",path_normal),
        ("primvars normals not silently substituted",raw.replace("normal3f[] normals","normal3f[] primvars:normals",1),
         "unsupported_usda",path_normal),
        ("normal time samples unsupported",raw.replace("normal3f[] normals","normal3f[] normals.timeSamples",1),
         "unsupported_usda",path_normal),
        ("extra normal metadata",raw.replace('interpolation = "faceVarying"',
         'interpolation = "faceVarying"\n            elementSize = 1',1),
         "unsupported_usda",path_normal),
        ("indexed built-in normals not admitted",raw.replace("        texCoord2f",
         "        int[] normals:indices = [0,1,2]\n        texCoord2f",1),
         "unsupported_usda","usda.mesh.faceVertexCounts"),
        ("unused point",form(points=[*POINTS,(0.,0.,.4375)]),"invalid_usda","usda.mesh.faceVertexIndices"),
        ("too few indexed UV selectors",form(selectors=SELECTORS[:-1]),"invalid_usda",path_sel),
        ("too many indexed UV selectors",form(selectors=(*SELECTORS,0)),"invalid_usda",path_sel),
        ("last selector outside table",form(selectors=(*SELECTORS[:-1],len(ST_TABLE))),"invalid_usda",path_sel),
        ("last negative selector",form(selectors=(*SELECTORS[:-1],-1)),"invalid_usda",path_sel),
        ("unused nonfinite UV table row",raw.replace(str(ST_TABLE[-1]),"(-.8125, inf)",1),
         "invalid_usda",path_uv),
        ("too few unindexed UV rows",form(mode="unindexed",selectors=SELECTORS[:-1]),"invalid_usda",path_uv),
        ("too many unindexed UV rows",form(mode="unindexed",selectors=(*SELECTORS,0)),"invalid_usda",path_uv),
    ]
    for interpolation in ("constant","uniform","varying"):
        expected.append((interpolation+" normal interpolation not folded",
                         form(mode="none",points=POINTS[:3],topology=SOURCE_I[:3],
                              normals=CORNER_N[:3],normal_mode=interpolation),
                         "unsupported_usda",path_normal))
    found={}
    for label,bad,code,path in expected:
        assert bad != raw,label
        changed.write_text(bad,encoding="ascii")
        for out in (prior,absent):
            found[label]=error(import_asset(engine,changed,out),code,path)["code"]
        assert changed.read_text(encoding="ascii")==bad and original.read_text(encoding="ascii")==raw
        assert prior.read_bytes()==sentinel and not absent.exists() and set(room.iterdir())==start|{changed}

    # The second mesh fails only at its last authored normal, after creating
    # a real new first-mesh payload. Existing editable input and prior output
    # must both remain intact on the true import command.
    stage(changed,authored()+authored(1,normals=[*CORNER_N[:-1],(0.,0.,0.)]))
    before=changed.read_bytes()
    existing=root/"expanded hard-edge seam.scene.json"
    initial=existing.read_bytes()
    for out in (prior,absent):
        error(run(engine,"import","--scene",existing,"--asset",changed,"--out",out),
              "invalid_usda",path_normal)
    assert changed.read_bytes()==before and existing.read_bytes()==initial
    assert prior.read_bytes()==sentinel and not absent.exists() and set(room.iterdir())==start|{changed}

    # This is the exact same count-balanced source which also refused on
    # frozen R119. Its point order is not corner order.
    equal=root/"equal-length face-corner normals.usda"
    equal_native=room/"was unsupported now exact.scene.json"
    good(import_asset(engine,equal,equal_native))
    equal_case=((0,1,2),SOURCE_I[:3],[AS,B,A],None)
    exact_project(equal_native,equal_case)
    return {"typed_refusals":found,"late_second_mesh_preserves_original_and_prior":True,
            "equal_point_corner_count_uses_authored_interpolation":True}


def aggregate_alias_asset(path,target):
    # A real connected strip of 43,691 quads / 87,382 triangles with 17 short
    # finite unit normals. Consecutive uses of any point are less than 17
    # corners apart, so a cycling normal yields a different variant until
    # the explicit reuses below. No UVs participate in this bound.
    quads=43691
    points=[(x,r/32.,.125) for r in range(quads+1) for x in (0.,.5)]
    topology=[i+j for i in range(0,quads*2,2) for j in (0,1,3,0,3,2)]
    palette=[(s*.6,t*.8,0.) for s in (-1,1) for t in (-1,1)]
    palette += [(0.,s*.6,t*.8) for s in (-1,1) for t in (-1,1)]
    palette += [(s*.8,0.,t*.6) for s in (-1,1) for t in (-1,1)]
    palette += [(1.,0.,0.),(-1.,0.,0.),(0.,1.,0.),(0.,-1.,0.),(0.,0.,1.)]
    assert len(palette)==17 and len(set(palette))==17
    slots=[i%17 for i in range(len(topology))]
    first={}
    alternatives=[]
    for i,(point,slot) in enumerate(zip(topology,slots,strict=True)):
        if point not in first:
            first[point]=slot
        else:
            assert first[point]!=slot
            alternatives.append((i,first[point]))
    need=len(topology)-(target-11)
    assert need in (12,13)
    for i,slot in alternatives[-need:]:
        slots[i]=slot
    assert len(set(zip(topology,slots,strict=True)))+11==target
    main=authored()
    strip=authored(1,mode="none",points=points,topology=topology,normals=[palette[i] for i in slots])
    stage(path,main+strip)
    assert path.stat().st_size < 16*1024*1024


def candidate_caps(engine,root):
    room=root/"real two-mesh corner-normal caps"
    room.mkdir()
    absent,prior=room/"never.scene.json",room/"prior.scene.json"
    prior.write_bytes(b"old stable native")
    sentinel=prior.read_bytes()
    result={}
    for total,code,path in ((262144,"budget_exceeded","$"),
                            (262145,"import_limit","usda.mesh.normals")):
        source=room/f"{total} aggregate vertices.usda"
        aggregate_alias_asset(source,total)
        raw=source.read_bytes()
        initial=set(room.iterdir())
        for out in (absent,prior):
            result[str(total)]=error(import_asset(engine,source,out),code,path)["code"]
            assert not absent.exists() and prior.read_bytes()==sentinel and source.read_bytes()==raw
            assert set(room.iterdir())==initial
    return {"triangle_strip_quads":43691, "aggregate_vertices_with_first_mesh":result}


def main():
    if not __debug__:
        raise SystemExit("run this oracle without python -O")
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--check-caps",action="store_true",help="exercise actual aggregate normal-alias caps")
    args.add_argument("--engine",type=Path,help="candidate; omit for frozen red only")
    args.add_argument("--issued",type=Path,required=True,help="frozen R119")
    args.add_argument("--work",type=Path,required=True,help="new directory for generated witnesses")
    opts=args.parse_args()
    opts.work.mkdir()
    data=frozen(opts.issued.resolve(),opts.work.resolve())
    if opts.engine is not None:
        data["candidate"]=candidate(opts.engine.resolve(),opts.issued.resolve(),opts.work.resolve())
        data["refusals"]=candidate_refusals(opts.engine.resolve(),opts.work.resolve())
        if opts.check_caps:
            data["caps"]=candidate_caps(opts.engine.resolve(),opts.work.resolve())
    print(json.dumps(data,sort_keys=True))


if __name__=="__main__":
    main()
