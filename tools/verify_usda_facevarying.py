#!/usr/bin/env python3
"""Real USDA face-corner UV seam, frozen red and an independent vertex-UV model."""
import argparse
import json
from pathlib import Path
import struct

from verify_compact_uv_import import digest, error, good, render, run, texture_png
from verify_external_skin_pose import bits, native_indices, native_rows
from verify_stock_top_textured import Glb

# Four right-handed triangles around a shared original point 0; point order
# is deliberately different from first face-corner appearance order.
POINTS = [(-.125,.125,.25),(-1.125,-.875,.125),(1.25,-.75,.1875),
          (1.125,1.,.3125),(-1.,.8125,.375)]
NORMALS = [(0.,.6,.8),(.6,0.,.8),(.0,-.6,.8),(-.6,.0,.8),(.6,.8,0.)]
SOURCE_I = (2,0,1, 3,0,2, 4,0,3, 1,0,4)
CENTER_A = (-.375,.1)
CENTER_B = (.59375,.8125)
U_NEG_ZERO = (-0.,.75)
U_POS_ZERO = (+0.,.75)
T_ZERO = (1.125,0.)
T_ROUNDS_TO_SAME_V = (1.125,2.**-25)
ST_TWO = (.8125,1.1875)
ST_THREE_A = (.75,-.125)
ST_THREE_B = (.0625,.65625)
CORNERS = [ST_TWO,CENTER_A,U_NEG_ZERO, ST_THREE_A,CENTER_B,ST_TWO,
           T_ZERO,CENTER_B,ST_THREE_B, U_POS_ZERO,CENTER_A,T_ROUNDS_TO_SAME_V]
# Hand-authored gold: 0 doubles first, followed by 3, 1 and 4. In particular
# the *second* use of 0B shares row 5 and 2 keeps its original row both times.
GOLD_POINT_ORDER = (0,1,2,3,4,0,3,1,4)
GOLD_I = (2,0,1, 3,5,2, 4,5,6, 7,0,8)
GOLD_ST = [CENTER_A,U_NEG_ZERO,ST_TWO,ST_THREE_A,T_ZERO,
           CENTER_B,ST_THREE_B,U_POS_ZERO,T_ROUNDS_TO_SAME_V]
COLLAPSED_ST = [GOLD_ST[i] for i in GOLD_POINT_ORDER]
CAMERA = {"eye":[.48,1.22,4.6],"target":[0.,.0,.22],"fov_y_deg":35.0}
LIGHT = {"direction":[.27,.38,1.0],"color":[.92,1.,.88],"intensity":3.05}
STAGE = '''#usda 1.0
(
    defaultPrim = "RozzModeling"
    upAxis = "Y"
    metersPerUnit = 1
)
def Xform "RozzModeling"
{
%s
}
'''


def f32(n):
    return struct.unpack("<f",struct.pack("<f",n))[0]


def baked_uv(st=GOLD_ST):
    return [(f32(s),f32(1.-f32(t))) for s,t in st]


def tuples(rows):
    return "[" + ", ".join("(" + ", ".join(repr(x) for x in row) + ")" for row in rows) + "]"


def mesh(no, points, normals, triangles, st, interpolation):
    st_lines=(
        f'''        texCoord2f[] primvars:st = {tuples(st)} (
            interpolation = "{interpolation}"
        )
''' if st is not None else ""
    )
    return f'''    def Mesh "Mesh_{no}"
    {{
        uniform token subdivisionScheme = "none"
        uniform token orientation = "rightHanded"
        point3f[] points = {tuples(points)}
        normal3f[] normals = {tuples(normals)} (
            interpolation = "vertex"
        )
{st_lines}        int[] faceVertexCounts = {[3]*(len(triangles)//3)}
        int[] faceVertexIndices = {list(triangles)}
    }}
'''


def fixture(path, *, corner=True, st=None, mixed=False):
    if corner:
        first=mesh(0,POINTS,NORMALS,SOURCE_I,CORNERS if st is None else st,"faceVarying")
    else:
        first=mesh(0,[POINTS[i] for i in GOLD_POINT_ORDER],[NORMALS[i] for i in GOLD_POINT_ORDER],GOLD_I,
                   GOLD_ST if st is None else st,"vertex")
    if mixed:
        first+=mesh(1,[(1.4,-.6,.25),(2.2,-.6,.25),(1.8,.46,.25)],[(0.,0.,1.)]*3,
                    [0,1,2],None,"vertex")
    path.write_text(STAGE % first,encoding="ascii")


def import_asset(engine, source, out):
    return run(engine,"import","--asset",source,"--out",out)


def texture_frame(engine, native, png, tag, root):
    painted=root/f"{tag} painted.scene.json"
    good(run(engine,"texture-base-color","--scene",native,"--object","import-Mesh_0",
             "--png",png,"--out",painted))
    doc=json.loads(painted.read_bytes())
    doc.update(camera=CAMERA,light=LIGHT)
    fixed=root/f"{tag} fixed.scene.json"
    fixed.write_text(json.dumps(doc,separators=(",", ":"),allow_nan=False),encoding="utf-8")
    shot=root/f"{tag} fixed.png"
    return render(engine,fixed,shot)["pixel_sha256"],shot.read_bytes()


def frozen(issued, root):
    source=root/"shared points corner-authored seam.UsDa"
    fixture(source)
    raw=source.read_bytes()
    prior,absent=root/"prior.scene.json",root/"never.scene.json"
    sentinel=b"previous editable file unchanged on old profile refusal"
    prior.write_bytes(sentinel)
    start=set(root.iterdir())
    refused=[error(import_asset(issued,source,out),"invalid_usda","usda.mesh.primvars:st")
             for out in (prior,absent)]
    assert source.read_bytes() == raw and prior.read_bytes() == sentinel and not absent.exists()
    assert set(root.iterdir()) == start
    triangle=root/"equal length corner rows.usda"
    triangle.write_text(STAGE % mesh(0,POINTS[:3],NORMALS[:3],SOURCE_I[:3],CORNERS[:3],"faceVarying"),
                        encoding="ascii")
    same_count=error(import_asset(issued,triangle,absent),"unsupported_usda","usda.mesh.primvars:st")
    assert not absent.exists()
    rgba=root/"independent color chart.png"
    rgba.write_bytes(texture_png("base"))
    hashes={}
    for tag,st in (("expanded seam",GOLD_ST),("collapsed texture seam",COLLAPSED_ST),
                   ("wrong V sense",[(s,f32(1.-f32(t))) for s,t in GOLD_ST])):
        asset,native=root/f"{tag}.usda",root/f"{tag}.scene.json"
        fixture(asset,corner=False,st=st)
        receipt=good(import_asset(issued,asset,native))["import"]
        assert (receipt["vertices"],receipt["triangles"]) == (9,4)
        hashes[tag],_=texture_frame(issued,native,rgba,tag,root)
    assert len(set(hashes.values())) == len(hashes), hashes
    assert baked_uv()[4] == baked_uv()[8] and baked_uv()[4][1] == 1.
    assert GOLD_ST[4] != GOLD_ST[8]
    return {"authored_source_sha256":digest(raw), "authored_vertices":5,"corners":12,
            "baked_vertices":9,"triangles":4,"frozen_seam_refusal":refused,
            "frozen_equal_length_refusal":same_count,"frozen_no_writes":True,
            "actual_CPU_seam_counterfactuals":hashes,"independent_index_aliases":list(GOLD_I)}


def exact_model(native, order=GOLD_POINT_ORDER, triangles=GOLD_I, st=GOLD_ST):
    doc=json.loads(native.read_bytes())
    ob=doc["objects"][0]
    assert not doc.get("images") and not any(k.endswith("_texture") for k in ob)
    mesh_data=ob["geometry"]
    world=[tuple(f32(f32(offset)+f32(value)) for offset,value in zip(ob["position"],row,strict=True))
           for row in native_rows(mesh_data["positions"],3)]
    p=[POINTS[i] for i in order]
    n=[NORMALS[i] for i in order]
    uv=baked_uv(st)
    assert [bits(row) for row in world] == [bits(row) for row in p], world
    assert [bits(row) for row in native_rows(mesh_data["normals"],3)] == [bits(row) for row in n]
    assert [bits(row) for row in native_rows(mesh_data["uv"],2)] == [bits(row) for row in uv]
    assert native_indices(mesh_data["indices"]) == list(triangles)
    return doc


def exact_glb(path):
    asset=Glb(path)
    model=asset.doc
    prim,=model["meshes"][0]["primitives"]
    assert set(prim["attributes"]) == {"POSITION","NORMAL","TEXCOORD_0"}
    for field,want,shape in (("POSITION",[POINTS[i] for i in GOLD_POINT_ORDER],"VEC3"),
                             ("NORMAL",[NORMALS[i] for i in GOLD_POINT_ORDER],"VEC3"),
                             ("TEXCOORD_0",baked_uv(),"VEC2")):
        _,_,raw=asset.accessor(prim["attributes"][field],shape,(5126,),len(want),34962)
        assert raw == b"".join(bits(row) for row in want),field
    _,fmt,raw=asset.accessor(prim["indices"],"SCALAR",(5123,5125),len(GOLD_I),34963)
    assert [i for (i,) in fmt.iter_unpack(raw)] == list(GOLD_I)
    assert not model.get("images") and not model.get("animations") and not model.get("skins")


def candidate(engine, issued, root):
    room=root/"actual candidate"
    room.mkdir()
    original=root/"shared points corner-authored seam.UsDa"
    raw=original.read_bytes()
    baked=root/"expanded seam.scene.json"
    native=room/"new face corner import.scene.json"
    result=good(import_asset(engine,original,native))["import"]
    independent=good(import_asset(issued,root/"expanded seam.usda",room/"frozen explicit vertex.scene.json"))["import"]
    assert (result["objects"],result["vertices"],result["triangles"]) == (1,9,4)
    assert result["warnings"] == ["USDA faceVarying st was expanded into vertex UVs and seam points.",
                                  "USDA has no scene materials; imported meshes use the default material."]
    assert {k:v for k,v in result.items() if k != "warnings"} == {k:v for k,v in independent.items() if k != "warnings"}
    assert native.read_bytes() == baked.read_bytes() == (room/"frozen explicit vertex.scene.json").read_bytes()
    doc=exact_model(native)
    assert native_rows(doc["objects"][0]["geometry"]["uv"],2)[4] == native_rows(doc["objects"][0]["geometry"]["uv"],2)[8]
    ordinary=room/"candidate ordinary vertex control.scene.json"
    good(import_asset(engine,root/"expanded seam.usda",ordinary))
    assert ordinary.read_bytes() == baked.read_bytes()

    only=room/"private native project"
    only.mkdir()
    moved=only/"only editable scene.scene.json"
    native.rename(moved)
    parked=room/"original geometry temporarily removed.UsDa"
    original.rename(parked)
    try:
        assert set(only.iterdir()) == {moved} and not original.exists()
        glb=room/"reopened native ordinary export.glb"
        glb_old=room/"frozen expanded native export.glb"
        usda=room/"reopened vertex-only output.usda"
        usda_old=room/"frozen explicit vertex export.usda"
        for runner,src,glb_out,usd_out in ((engine,moved,glb,usda),(issued,baked,glb_old,usda_old)):
            good(run(runner,"export","--scene",src,"--out",glb_out))
            good(run(runner,"export","--scene",src,"--out",usd_out))
        assert glb.read_bytes() == glb_old.read_bytes() and usda.read_bytes() == usda_old.read_bytes()
        exact_glb(glb)
        assert 'interpolation = "faceVarying"' not in usda.read_text()
        assert 'interpolation = "vertex"' in usda.read_text()
        actual_pixels,actual_png=texture_frame(engine,moved,root/"independent color chart.png","candidate sealed seam",room)
        previous_pixels,previous_png=texture_frame(issued,baked,root/"independent color chart.png","frozen authored seam",room)
        assert (actual_pixels,actual_png) == (previous_pixels,previous_png)
    finally:
        parked.rename(original)
    assert original.read_bytes() == raw

    mixed,legacy_mixed=room/"corner seam plus untextured mesh.usda",room/"expanded with untextured mesh.usda"
    fixture(mixed,mixed=True)
    fixture(legacy_mixed,corner=False,mixed=True)
    mixed_new,mixed_old=room/"mixed converted.scene.json",room/"mixed frozen.scene.json"
    receipt=good(import_asset(engine,mixed,mixed_new))["import"]
    good(import_asset(issued,legacy_mixed,mixed_old))
    assert mixed_new.read_bytes() == mixed_old.read_bytes()
    assert (receipt["objects"],receipt["vertices"],receipt["triangles"]) == (2,12,5)
    assert result["warnings"] == receipt["warnings"]
    combined=room/"mixed appended while existing camera held.scene.json"
    good(run(engine,"import","--scene",baked,"--asset",mixed,"--out",combined))
    saved=json.loads(combined.read_bytes())
    assert (saved["camera"],saved["light"]) == (doc["camera"],doc["light"])
    assert [ob["id"] for ob in saved["objects"]] == ["import-Mesh_0","import-Mesh_0-2","import-Mesh_1"]
    assert saved["objects"][0] == doc["objects"][0]
    assert saved["objects"][1]["geometry"] == doc["objects"][0]["geometry"]

    # Coincident original indices with identical P/N/ST remain distinct.
    coincident=room/"coincident but separately authored point.usda"
    copied=list(POINTS)+[POINTS[0]]
    n_plus=list(NORMALS)+[NORMALS[0]]
    index=list(SOURCE_I)
    index[4]=5
    values=list(CORNERS)
    values[4]=CENTER_A
    coincident.write_text(STAGE % mesh(0,copied,n_plus,index,values,"faceVarying"),encoding="ascii")
    separate=room/"two original coincident aliases.scene.json"
    good(import_asset(engine,coincident,separate))
    order=(0,1,2,3,4,0,0,3,1,4)
    expanded=list(GOLD_ST[:5])+[CENTER_A,CENTER_B,ST_THREE_B,U_POS_ZERO,T_ROUNDS_TO_SAME_V]
    exact_model(separate,order,(2,0,1,3,5,2,4,6,7,8,0,9),expanded)
    return {"exact_native_GLb_USDA":True,"textured_RGB_pixels_sha256":actual_pixels,
            "no_weld_of_separately_authored_coincident_points":True,
            "old_vertex_native_unchanged":True,"mixed_append_old_camera_held":True}


def candidate_refusals(engine, root):
    room=root/"refusals"
    room.mkdir()
    original=root/"shared points corner-authored seam.UsDa"
    raw=original.read_text(encoding="ascii")
    triangle=(root/"equal length corner rows.usda").read_text(encoding="ascii")
    occupied,absent,changed=room/"old.scene.json",room/"never.scene.json",room/"changed.usda"
    sentinel=b"protect this actual old output"
    occupied.write_bytes(sentinel)
    old_field=f"primvars:st = {tuples(CORNERS)}"
    def replace_once(text,before,after):
        assert text.count(before)==1,before
        return text.replace(before,after,1)
    # A finite decimal strictly above the f32 midpoint next to 0.5;
    # decimal -> Python f64 -> f32 would incorrectly round it to 0.5.
    round_asset=room/"single f32 parse and V reflection.usda"
    token="0.50000002980232238769531250000000000001"
    halfway=raw.replace(repr(CENTER_A),f"({CENTER_A[0]}, {token})")
    assert halfway.count(token)==2
    round_asset.write_text(halfway,encoding="ascii")
    cooked=room/"roundoff preserved.scene.json"
    good(import_asset(engine,round_asset,cooked))
    got=json.loads(cooked.read_bytes())["objects"][0]["geometry"]["uv"][0][1]
    assert struct.unpack("<I",bits([got]))[0] == 0x3EFFFFFE

    cases=[
        ("one corner too few",replace_once(raw,old_field,f"primvars:st = {tuples(CORNERS[:-1])}"),
         "invalid_usda","usda.mesh.primvars:st"),
        ("one corner too many",replace_once(raw,old_field,f"primvars:st = {tuples(CORNERS+[CENTER_B])}"),
         "invalid_usda","usda.mesh.primvars:st"),
        ("late nonfinite UV",replace_once(raw,repr(T_ROUNDS_TO_SAME_V),"(1.125, nan)"),
         "invalid_usda","usda.mesh.primvars:st"),
        ("trailing UV comma",replace_once(raw,repr(T_ROUNDS_TO_SAME_V)+"]",repr(T_ROUNDS_TO_SAME_V)+",]"),
         "invalid_usda","usda.mesh.primvars:st"),
        ("indexed vertex st remains unsupported",replace_once(
            replace_once(triangle,'"faceVarying"','"vertex"'),"        int[] faceVertexCounts",
            "        int[] primvars:st:indices = [0,1,2]\n        int[] faceVertexCounts"),
         "unsupported_usda","usda.mesh.faceVertexCounts"),
        ("unsupported varying interpolation",replace_once(triangle,'"faceVarying"','"varying"'),
         "unsupported_usda","usda.mesh.primvars:st"),
        ("faceVarying normals cannot reuse vertex row count",replace_once(
            raw,'interpolation = "vertex"','interpolation = "faceVarying"'),
         "invalid_usda","usda.mesh.normals"),
        ("metadata beyond interpolation",replace_once(raw,'interpolation = "faceVarying"',
            'interpolation = "faceVarying"\n            elementSize = 2'),
         "unsupported_usda","usda.mesh.primvars:st"),
        ("corner index outside point array",replace_once(raw,f"faceVertexIndices = {list(SOURCE_I)}",
            f"faceVertexIndices = {[*SOURCE_I[:-1], 17]}"),
         "invalid_usda","usda.mesh.faceVertexIndices"),
        ("same source point twice in one face",replace_once(raw,f"faceVertexIndices = {list(SOURCE_I)}",
            f"faceVertexIndices = {[*SOURCE_I[:-1], 0]}"),
         "invalid_usda","usda.mesh.faceVertexIndices"),
        ("quad count remains unsupported",replace_once(raw,"faceVertexCounts = [3, 3, 3, 3]",
            "faceVertexCounts = [3, 3, 3, 4]"),
         "unsupported_usda","usda.mesh.faceVertexCounts"),
        ("left handedness remains unsupported",replace_once(raw,'"rightHanded"','"leftHanded"'),
         "unsupported_usda","usda.mesh"),
        ("material binding not discarded",replace_once(raw,"        int[] faceVertexIndices",
            "        rel material:binding = </never-open>\n        int[] faceVertexIndices"),
         "unsupported_usda","usda.mesh.faceVertexIndices"),
        ("unreferenced original point not dropped",STAGE % mesh(
            0,POINTS+[(2.,2.,.25)],NORMALS+[(0.,0.,1.)],SOURCE_I,CORNERS,"faceVarying"),
         "invalid_usda","usda.mesh.faceVertexIndices"),
    ]
    tested={}
    start=set(room.iterdir())
    for label,content,code,path in cases:
        assert content != raw
        changed.write_text(content,encoding="ascii")
        for out in (absent,occupied):
            tested[label]=error(import_asset(engine,changed,out),code,path)["code"]
        assert changed.read_text(encoding="ascii") == content
        assert original.read_text(encoding="ascii") == raw
        assert not absent.exists() and occupied.read_bytes() == sentinel and set(room.iterdir()) == start|{changed}

    # The failure occurs after an entire valid first mesh. Source and
    # existing stage cannot be partially changed even when appending.
    prefix=mesh(0,POINTS,NORMALS,SOURCE_I,CORNERS,"faceVarying")
    tail=mesh(1,POINTS,NORMALS,SOURCE_I,CORNERS[:-1],"faceVarying")
    changed.write_text(STAGE % (prefix+tail),encoding="ascii")
    base=root/"expanded seam.scene.json"
    base_bytes=base.read_bytes()
    error(run(engine,"import","--scene",base,"--asset",changed,"--out",occupied),
          "invalid_usda","usda.mesh.primvars:st")
    assert base.read_bytes() == base_bytes and occupied.read_bytes() == sentinel
    return {"typed_refusals":tested,"late_second_mesh_preserves_existing_project":True,
            "authored_f32_then_single_V_word":"3efffffe"}


def alias_cap_fixture(path, distinct):
    # 43,691 real connected quads, authored as 87,382 triangles. Each use
    # has distinct UVs until the last face; repeated rows for two of that
    # face's existing points land exactly on MAX_VERTICES, one fewer reuse
    # is exactly one alias over. All authored points are referenced.
    quads=43691
    points=[(x,r/32.,.125) for r in range(quads+1) for x in (0.,.5)]
    normals=[(0.,0.,1.)]*len(points)
    indices=[i+j for i in range(0,quads*2,2) for j in (0,1,3,0,3,2)]
    st=[(float(i),0.) for i in range(len(indices))]
    missing=len(indices)-distinct
    assert missing in (1,2)
    for k in range(missing):
        corner=len(indices)-3+k
        previous=indices.index(indices[corner])
        assert previous < len(indices)-3
        st[corner]=st[previous]
    assert len(set(zip(indices,st,strict=True)))==distinct
    text=STAGE % mesh(0,points,normals,indices,st,"faceVarying")
    path.write_text(text,encoding="ascii")
    assert path.stat().st_size < 16*1024*1024


def candidate_alias_caps(engine,root):
    room=root/"actual geometric alias caps"
    room.mkdir()
    absent,prior=room/"never.scene.json",room/"prior.scene.json"
    prior.write_bytes(b"old output")
    results={}
    for distinct,code,path in ((262144,"budget_exceeded","$"),
                               (262145,"import_limit","usda.mesh.primvars:st")):
        source=room/f"{distinct} actual aliases.usda"
        alias_cap_fixture(source,distinct)
        raw=source.read_bytes()
        for out in (absent,prior):
            results[str(distinct)]=error(import_asset(engine,source,out),code,path)["code"]
            assert not absent.exists() and prior.read_bytes()==b"old output" and source.read_bytes()==raw
    return results


def main():
    if not __debug__:
        raise SystemExit("run this oracle without python -O")
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--engine",type=Path,help="candidate; omit for frozen red only")
    args.add_argument("--check-alias-caps",action="store_true",help="also build real cap-size geometric fixtures")
    args.add_argument("--issued",type=Path,required=True,help="frozen R116")
    args.add_argument("--work",type=Path,required=True,help="new directory for generated witnesses")
    opts=args.parse_args()
    opts.work.mkdir()
    root=opts.work.resolve()
    result=frozen(opts.issued.resolve(),root)
    if opts.engine is not None:
        result["candidate"]=candidate(opts.engine.resolve(),opts.issued.resolve(),root)
        result["refusals"]=candidate_refusals(opts.engine.resolve(),root)
        if opts.check_alias_caps:
            result["expanded_alias_cap"]=candidate_alias_caps(opts.engine.resolve(),root)
    print(json.dumps(result,sort_keys=True))


if __name__ == "__main__":
    main()
