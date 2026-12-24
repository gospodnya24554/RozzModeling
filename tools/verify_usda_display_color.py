#!/usr/bin/env python3
"""Real USDA displayColor red; exact linear FLOAT RGB without a fake texture."""
import argparse
import base64
import json
from pathlib import Path
import struct

from verify_compact_uv_import import digest, error, good, render, run
from verify_external_skin_pose import bits, native_indices, native_rows
from verify_stock_top_textured import Glb
from verify_usda_facevarying import STAGE, f32, import_asset, mesh, tuples
from verify_usda_corner_normals import (
    POINTS, SOURCE_I, SMOOTH, NORMAL_ORDER, NORMAL_I, NORMAL_N, authored as folded_authored,
)

MIN_SUBNORMAL=struct.unpack("<f",b"\x01\0\0\0")[0]
RGB=[(-0.,.1796875,.9130859375),(.8720703125,MIN_SUBNORMAL,.1767578125),(.1953125,.8828125,.099609375),
     (1.,.4501953125,.6708984375),(.3212890625,.775390625,.2255859375)]
MATERIAL={"base_color":[1.,1.,1.],"roughness":.8,"metallic":0.}
CAMERA={"eye":[.48,1.22,4.6],"target":[0.,.0,.22],"fov_y_deg":35.0}
LIGHT={"direction":[.27,.38,1.0],"color":[.92,1.,.88],"intensity":3.05}


def f32le(rows):
    return base64.b64encode(b"".join(bits(row) for row in rows)).decode("ascii")


def display_color(body, rgb=RGB, *, mode="vertex"):
    counts="        int[] faceVertexCounts"
    assert body.count(counts)==1
    return body.replace(counts, f'''        color3f[] primvars:displayColor = {tuples(rgb)} (
            interpolation = "{mode}"
        )
'''+counts,1)


def ordinary(*,points=POINTS,normals=SMOOTH,indices=SOURCE_I):
    return mesh(0,points,normals,indices,None,"vertex")


def authored_stage(*,points=POINTS,normals=SMOOTH,indices=SOURCE_I,rgb=RGB,mode="vertex"):
    return (STAGE % display_color(ordinary(points=points,normals=normals,indices=indices),rgb,mode=mode)).encode("ascii")


def explicit_native(value, rgb, *, points=POINTS, normals=SMOOTH, indices=SOURCE_I,
                    material=MATERIAL):
    value["objects"][0]["material"]=material
    value["objects"][0]["geometry"]={
        "kind":"mesh_compact_rgb",
        "positions":f32le(points),
        "normals":f32le(normals),
        "indices":"u16le:"+base64.b64encode(struct.pack("<"+"H"*len(indices),*indices)).decode("ascii"),
        "rgb_f32le":f32le(rgb),
    }
    value.update(camera=CAMERA,light=LIGHT)
    return value


def frozen(issued,room):
    asset=room/"independent vertex displayColor.UsDa"
    asset.write_bytes(authored_stage())
    raw=asset.read_bytes()
    plain=room/"independent no-displayColor.usda"
    plain.write_text(STAGE % ordinary(),encoding="ascii")
    prior,absent=[room/name for name in ("prior.json","never.json")]
    sentinel=b"previous editable file unchanged on old profile refusal"
    prior.write_bytes(sentinel)
    start=set(room.iterdir())
    refused=[error(import_asset(issued,asset,out),"unsupported_usda","usda.mesh") for out in (prior,absent)]
    assert asset.read_bytes()==raw and prior.read_bytes()==sentinel and not absent.exists()
    assert start==set(room.iterdir())

    geom=room/"frozen explicit geometry.scene.json"
    rr=good(import_asset(issued,plain,geom))["import"]
    assert (rr["objects"],rr["vertices"],rr["triangles"])==(1,5,4)
    independent=room/"independent native linear vertex RGB.json"
    colors={
        "independent native linear vertex RGB":RGB,
        "color row permutation": RGB[2:]+RGB[:2],
        "8-bit proxy is not exact RGB": [[round(255*c)/255. for c in row] for row in RGB],
        "double diffuse tint":RGB,
    }
    images={}
    for tag,rows in colors.items():
        doc=explicit_native(json.loads(geom.read_bytes()),rows,
                            material=MATERIAL if tag!="double diffuse tint" else dict(MATERIAL,base_color=[.8]*3))
        path=room/f"{tag}.json"
        path.write_text(json.dumps(doc,separators=(",",":"),allow_nan=False),encoding="ascii")
        images[tag]=render(issued,path,room/f"{tag}.png")["pixel_sha256"]
    assert len(set(images.values()))==len(images),images
    wire=room/"old independent native FLOAT RGB.glb"
    good(run(issued,"export","--scene",independent,"--out",wire))
    g=Glb(wire)
    prim,=g.doc["meshes"][0]["primitives"]
    _,_,payload=g.accessor(prim["attributes"]["COLOR_0"],"VEC3",(5126,),len(RGB),34962)
    assert payload==b"".join(bits(r) for r in RGB)
    return {"frozen_display_color_refusal":refused,"no_writes":True,"vertices":5,"triangles":4,
            "source_displayColor_sha256":digest(raw),"frozen_independent_native_GLb_sha256":digest(wire.read_bytes()),
            "actual_native_CPU_counterfactuals":images}


COLOR_WARNING="USDA vertex displayColor was preserved as linear RGB with a neutral white base color."
DEFAULT_WARNING="USDA meshes without a material binding or displayColor use the default material."
LOOKS_WARNING="USDA UsdPreviewSurface scalar materials were flattened into native OPAQUE factors."
N_WARNING="USDA faceVarying normals were expanded into vertex normals and seam points."


def exact_native(path, *, points=POINTS,normals=SMOOTH,indices=SOURCE_I,rgb=RGB,slot=0):
    doc=json.loads(path.read_bytes())
    ob=doc["objects"][slot]
    geo=ob["geometry"]
    p=[[f32(f32(offset)+f32(value)) for offset,value in zip(ob["position"],row,strict=True)]
       for row in native_rows(geo["positions"],3)]
    assert [bits(row) for row in p]==[bits(row) for row in points]
    assert [bits(row) for row in native_rows(geo["normals"],3)]==[bits(row) for row in normals]
    assert native_indices(geo["indices"])==list(indices)
    assert geo["kind"]=="mesh_compact_rgb" and set(geo)=={"kind","positions","normals","indices","rgb_f32le"}
    assert base64.b64decode(geo["rgb_f32le"],validate=True)==b"".join(bits(row) for row in rgb)
    assert bits([*ob["material"]["base_color"],ob["material"]["roughness"],ob["material"]["metallic"]])==(
        bits([1.,1.,1.,.8,0.]))
    assert not doc.get("images") and not any(k.endswith("_texture") for k in ob)
    return doc


def exact_wire(path, *, points=POINTS,normals=SMOOTH,indices=SOURCE_I,rgb=RGB,slot=0):
    a=Glb(path)
    prim,=a.doc["meshes"][slot]["primitives"]
    assert set(prim["attributes"])=={"POSITION","NORMAL","COLOR_0"} and prim.get("mode",4)==4
    for name,want in (("POSITION",points),("NORMAL",normals),("COLOR_0",rgb)):
        acc=prim["attributes"][name]
        assert not a.doc["accessors"][acc].get("normalized")
        _,_,raw=a.accessor(acc,"VEC3",(5126,),len(want),34962)
        assert raw==b"".join(bits(row) for row in want),name
    _,fmt,raw=a.accessor(prim["indices"],"SCALAR",(5123,5125),len(indices),34963)
    assert [ix for (ix,) in fmt.iter_unpack(raw)]==list(indices)
    assert not a.doc.get("images") and not a.doc.get("textures")
    mat=a.doc["materials"][prim["material"]]
    assert mat.get("alphaMode","OPAQUE")=="OPAQUE" and "alphaCutoff" not in mat
    pbr=mat["pbrMetallicRoughness"]
    assert bits([*pbr["baseColorFactor"],pbr["roughnessFactor"],pbr["metallicFactor"]])==bits([1.,1.,1.,1.,.8,0.])


def candidate(engine,issued,root):
    room=root/"actual candidate"
    room.mkdir()
    original=root/"independent vertex displayColor.UsDa"
    raw=original.read_bytes()
    plain=root/"frozen explicit geometry.scene.json"
    native=room/"new exact linear displayColor.json"
    report=good(import_asset(engine,original,native))["import"]
    assert (report["objects"],report["vertices"],report["triangles"])==(1,5,4)
    assert report["warnings"]==[COLOR_WARNING]
    actual=exact_native(native)
    legacy=room/"new old plain import.json"
    old=good(import_asset(issued,root/"independent no-displayColor.usda",room/"frozen plain again.json"))["import"]
    assert good(import_asset(engine,root/"independent no-displayColor.usda",legacy))["import"]==old
    assert plain.read_bytes()==legacy.read_bytes() and {k:v for k,v in report.items() if k!="warnings"}=={
        k:v for k,v in old.items() if k!="warnings"}
    doc=json.loads(plain.read_bytes())
    assert (actual["camera"],actual["light"])==(doc["camera"],doc["light"])

    only=room/"native-only"
    only.mkdir()
    moved=only/"portable imported color.json"
    native.rename(moved)
    parked=room/"source temporarily moved aside.UsDa"
    original.rename(parked)
    try:
        assert set(only.iterdir())=={moved} and not original.exists()
        wire=room/"actual preserved vertex color.glb"
        good(run(engine,"export","--scene",moved,"--out",wire))
        assert wire.read_bytes()==(root/"old independent native FLOAT RGB.glb").read_bytes()
        exact_wire(wire)
        reopen_glb=room/"explicit GLB color reimport.json"
        good(run(engine,"import","--asset",wire,"--preserve-vertex-colors","--out",reopen_glb))
        exact_native(reopen_glb)
        fixed=room/"actual with fixed camera.json"
        actual.update(camera=CAMERA,light=LIGHT)
        fixed.write_text(json.dumps(actual,separators=(",",":"),allow_nan=False),encoding="ascii")
        shot=room/"actual preserved RGB.png"
        got=render(engine,fixed,shot)["pixel_sha256"]
        gold=root/"independent native linear vertex RGB.png"
        assert shot.read_bytes()==gold.read_bytes()
        for bad in ("color row permutation","8-bit proxy is not exact RGB","double diffuse tint"):
            assert shot.read_bytes()!=(root/f"{bad}.png").read_bytes()

        # The old USD writer can't carry per-vertex RGB. Its existing
        # protective refusal survives; do not make a color-dropping USDA.
        prior,absent=[room/name for name in ("prior.usda","never.usda")]
        sentinel=b"keep old export"
        prior.write_bytes(sentinel)
        for out in (prior,absent):
            error(run(engine,"export","--scene",moved,"--out",out),
                  "unsupported_vertex_color_backend","--out")
        assert prior.read_bytes()==sentinel and not absent.exists()
    finally:
        parked.rename(original)
    assert original.read_bytes()==raw

    # A true hard-normal seam increases the count, but an added normal
    # row inherits its original point's RGB without looking at UVs or
    # copying a neighboring projected/quantized value.
    corners=room/"checked normal aliases and vertex color.usda"
    corners.write_text(STAGE % display_color(folded_authored(mode="none")),encoding="ascii")
    split=room/"new baked corner normal aliases.json"
    receipt=good(import_asset(engine,corners,split))["import"]
    assert (receipt["vertices"],receipt["triangles"])==(9,4)
    assert receipt["warnings"]==[N_WARNING,COLOR_WARNING]
    shaped=[POINTS[i] for i in NORMAL_ORDER]
    expected_rgb=[RGB[i] for i in NORMAL_ORDER]
    expected=dict(points=shaped,normals=NORMAL_N,indices=NORMAL_I,rgb=expected_rgb)
    exact_native(split,**expected)
    hard_glb=room/"hard normal seam preserving original color.glb"
    good(run(engine,"export","--scene",split,"--out",hard_glb))
    exact_wire(hard_glb,**expected)
    baseline=room/"independent corner-baked native.json"
    baseline.write_text(json.dumps(explicit_native(json.loads(plain.read_bytes()),expected_rgb,points=shaped,
                                                   normals=NORMAL_N,indices=NORMAL_I),
                                   separators=(",",":"),allow_nan=False),encoding="ascii")
    hard_control=room/"frozen corner authored linear RGB.glb"
    good(run(issued,"export","--scene",baseline,"--out",hard_control))
    assert hard_glb.read_bytes()==hard_control.read_bytes()

    # Float32 direct parsing, signed zeros and world-space rebasing are
    # independent: this fixture is moved to X~10000 before import.
    fancy=room/"precise authored RGB and far world origin.usda"
    far=[(f32(x+10000.),y,z) for x,y,z in POINTS]
    marker=repr(RGB[0]).encode("ascii")
    raw_rgb=authored_stage(points=far)
    midway="0.50000002980232238769531250000000000001"
    assert raw_rgb.count(marker)==1
    fancy.write_bytes(raw_rgb.replace(marker,f"(-0.0, {midway}, {RGB[0][2]})".encode(),1))
    far_native=room/"precise rebased mesh color.json"
    good(import_asset(engine,fancy,far_native))
    rgb_hi=list(RGB)
    rgb_hi[0]=(-0.,struct.unpack("<f",struct.pack("<I",0x3f000001))[0],RGB[0][2])
    far_model=exact_native(far_native,points=far,rgb=rgb_hi)
    assert far_model["objects"][0]["position"][0] > 1700.
    far_wire=room/"rebased color with exact world-position.glb"
    good(run(engine,"export","--scene",far_native,"--out",far_wire))
    exact_wire(far_wire,points=far,rgb=rgb_hi)

    # A UV-bearing mesh and Looks material can still coexist elsewhere.
    # No fake default/neutral changes are allowed for non-colored siblings.
    from verify_usda_preview_material import preview,geometry,WARM,INSTANCES
    looks='    def Scope "Looks"\n    {\n'+preview("Copper",WARM)+'    }\n'
    secondary=geometry(1,"Copper",INSTANCES[1][1:])
    bare=geometry(2,None,INSTANCES[2][1:])
    combined,control=[room/name for name in ("mixed RGB and old UV material.usda","independent old mixed stage.usda")]
    combined.write_text(STAGE % (looks+display_color(ordinary())+secondary+bare),encoding="ascii")
    control.write_text(STAGE % (looks+ordinary()+secondary+bare),encoding="ascii")
    mixed,mixed_old=[room/name for name in ("mixed disjoint surfaces.json","frozen explicit independent surfaces.json")]
    rr=good(import_asset(engine,combined,mixed))["import"]
    good(import_asset(issued,control,mixed_old))
    assert rr["warnings"]==[LOOKS_WARNING,COLOR_WARNING,DEFAULT_WARNING]
    current=exact_native(mixed)
    previous=json.loads(mixed_old.read_bytes())
    assert current["objects"][1:]==previous["objects"][1:]
    assert (current["camera"],current["light"])==(previous["camera"],previous["light"])

    out=room/"append to existing with duplicate imported ID.json"
    original_project=plain.read_bytes()
    good(run(engine,"import","--scene",plain,"--asset",original,"--out",out))
    added=exact_native(out,slot=1)
    assert added["objects"][0]==doc["objects"][0] and plain.read_bytes()==original_project
    assert [x["id"] for x in added["objects"]]==["import-Mesh_0","import-Mesh_0-2"]
    assert (added["camera"],added["light"])==(doc["camera"],doc["light"])
    return {"whole_GLb_exact_and_opt_in_GLb_reopen":True,
            "actual_CPU_pixel_sha256":got,"separate_corner_normal_aliases":{"points":5,"result_rows":9},
            "direct_f32_midpoint_word":"3f000001","far_world_position_and_RGB_exact":True,
            "same_old_geometry_profile_and_disjoint_UV_material_siblings":True,
            "legacy_USDA_writer_still_refuses_authored_RGB":True,"moved_native_only_reopen":True}


def candidate_refusals(engine,root):
    room=root/"typed displayColor refusals"
    room.mkdir()
    original=root/"independent vertex displayColor.UsDa"
    raw=original.read_bytes()
    clean=root/"frozen explicit geometry.scene.json"
    changed,prior,absent=[room/name for name in ("changed.usda","prior.json","never.json")]
    sentinel=b"keep previous editable project"
    prior.write_bytes(sentinel)
    start=set(room.iterdir())
    col_path="usda.mesh.primvars:displayColor"
    counts=b"        int[] faceVertexCounts"
    rt=repr(RGB[-1]).encode("ascii")
    assert raw.count(rt)==1

    def edit(old,new):
        assert old in raw,old
        return raw.replace(old,new,1)

    def form(rgb=RGB,mode="vertex"):
        return authored_stage(rgb=rgb,mode=mode)

    from verify_usda_preview_material import preview,WARM
    material='    def Scope "Looks"\n    {\n'+preview("Copper",WARM)+'    }\n'
    bind=display_color(ordinary()).replace('def Mesh "Mesh_0"',
              'def Mesh "Mesh_0" (prepend apiSchemas = ["MaterialBindingAPI"])',1)
    bind=bind.replace("    }\n","        rel material:binding = </RozzModeling/Looks/Copper>\n    }\n",1)
    same_mesh_material=(STAGE % (material+bind)).encode("ascii")
    conflict_uv_vertex=mesh(0,POINTS,SMOOTH,SOURCE_I,[(.5,.25)]*5,"vertex")
    conflict_uv_literal=folded_authored(mode="unindexed")
    conflict_uv_indexed=folded_authored(mode="indexed")

    def color_before_uv(mesh_body):
        rgb_and_counts=display_color(ordinary()).split("        color3f[] ",1)[1]
        color_decl="        color3f[] "+rgb_and_counts.split("        int[] faceVertexCounts",1)[0]
        return mesh_body.replace("        texCoord2f[] primvars:st",color_decl+"        texCoord2f[] primvars:st",1)

    cases=[
        ("too few RGB rows",form(RGB[:-1]),"invalid_usda",col_path),
        ("too many RGB rows",form([*RGB,RGB[-1]]),"invalid_usda",col_path),
        ("empty RGB rows",form([]),"invalid_usda",col_path),
        ("wrong RGB scalar type",edit(b"color3f[] primvars:displayColor",b"color4f[] primvars:displayColor"),
         "unsupported_usda","usda.mesh"),
        ("different color primvar not reinterpreted",edit(b"primvars:displayColor",b"primvars:otherColor"),
         "unsupported_usda","usda.mesh"),
        ("normal source is still mandatory",edit(b"normal3f[] normals",b"normal3f[] spare"),
         "unsupported_usda","usda.mesh.normals"),
        ("wrong RGB row arity",edit(rt,b"(0.25, 0.5)"),"invalid_usda",col_path),
        ("RGB component below zero",edit(rt,b"(-0.125, 0.5, 0.25)"),"invalid_vertex_color",col_path),
        ("RGB component above one",edit(rt,b"(0.125, 1.125, 0.25)"),"invalid_vertex_color",col_path),
        ("finite overflow refused",edit(rt,b"(0.125, 1e99, 0.25)"),"invalid_usda",col_path),
        ("runtime nonfinite refused",edit(rt,b"(0.125, NaN, 0.25)"),"invalid_usda",col_path),
        ("explicit displayOpacity blocked",edit(counts,b"        float[] primvars:displayOpacity = [1,1,1,1,1]\n"+counts),
         "unsupported_vertex_color",col_path),
        ("indexed RGB not resolved",edit(counts,b"        int[] primvars:displayColor:indices = [0,1,2,3,4]\n"+counts),
         "unsupported_vertex_color",col_path),
        ("alternate authored color space refused",edit(rt+b"] (",rt+b'] (colorSpace = "srgb_rec709_scene"\n'),
         "unsupported_usda",col_path),
        ("duplicate color array refused",edit(counts,b'        color3f[] primvars:displayColor = [(1,1,1)]\n'+counts),
         "unsupported_usda","usda.mesh"),
        ("missing explicit interpolation",edit(rt+b'] (\n            interpolation = "vertex"\n        )',rt+b"]"),
         "invalid_usda",col_path),
        ("authored time-sample array rejected",edit(b"primvars:displayColor =",b"primvars:displayColor.timeSamples ="),
         "unsupported_usda","usda.mesh"),
        ("texture connection not read",edit(b"primvars:displayColor =",b"primvars:displayColor.connect ="),
         "unsupported_usda","usda.mesh"),
        ("material and RGB on same mesh refused",same_mesh_material,"unsupported_vertex_color",col_path),
    ]
    for name in ("constant","uniform","varying","faceVarying"):
        cases.append((f"non-vertex interpolation {name}",form(mode=name),"unsupported_usda",col_path))
    for label,body in (("vertex",conflict_uv_vertex),("literal corner",conflict_uv_literal),
                       ("indexed corner",conflict_uv_indexed)):
        for place,form_body in (("before RGB",display_color(body)),("after RGB",color_before_uv(body))):
            cases.append((f"same mesh {label} UV {place}",(STAGE % form_body).encode("ascii"),
                          "unsupported_vertex_color",col_path))
    tested={}
    for label,bad,code,path in cases:
        assert bad!=raw,label
        changed.write_bytes(bad)
        for out in (prior,absent):
            tested[label]=error(import_asset(engine,changed,out),code,path)["code"]
        assert changed.read_bytes()==bad and original.read_bytes()==raw
        assert prior.read_bytes()==sentinel and not absent.exists() and set(room.iterdir())==start|{changed}

    # Fail on the second mesh's very last RGB row, after a whole valid
    # colored mesh and geometry fields were already admitted temporarily.
    late=STAGE % (display_color(ordinary())+
                display_color(mesh(1,POINTS,SMOOTH,SOURCE_I,None,"vertex"),[*RGB[:-1],RGB[-1][:2]]))
    changed.write_text(late,encoding="ascii")
    initial=clean.read_bytes()
    for out in (prior,absent):
        error(run(engine,"import","--scene",clean,"--asset",changed,"--out",out),
              "invalid_usda",col_path)
    assert changed.read_text()==late and clean.read_bytes()==initial
    assert prior.read_bytes()==sentinel and not absent.exists() and set(room.iterdir())==start|{changed}
    alias=room/"symlink aliases source.json"
    alias.symlink_to(original)
    error(import_asset(engine,original,alias),"output_conflict",str(alias))
    assert alias.is_symlink() and alias.read_bytes()==raw and original.read_bytes()==raw
    return {"typed_refusals":tested,"late_second_mesh_preserves_original_and_prior":True,
            "source_alias_preserved":True}


def colored_strip(verts):
    assert verts in (32759,32760)
    quads=verts//2-1
    points=[(x,r/32.,.125) for r in range(quads+1) for x in (-.375,.5)]
    topo=[i+d for i in range(0,quads*2,2) for d in (0,1,3,0,3,2)]
    if verts%2:
        points.append((0.0625,(quads+1)/32.,.125))
        topo.extend((verts-3,verts-2,verts-1))
    assert len(points)==verts
    values=[RGB[i%len(RGB)] for i in range(verts)]
    return display_color(mesh(0,points,[(0.,0.,1.)]*verts,topo,None,"vertex"),values)


def candidate_caps(engine,root):
    room=root/"real limit including normal aliases"
    room.mkdir()
    prior,absent=room/"prior.json",room/"never.json"
    sentinel=b"keep previous native project"
    prior.write_bytes(sentinel)
    assert len(NORMAL_ORDER)==9
    folded=room/"folded leaf for append.usda"
    folded.write_text(STAGE % display_color(folded_authored(mode="none")),encoding="ascii")
    for n in (32759,32760):
        leaf=colored_strip(n)
        single=room/f"{n} existing colored vertices.usda"
        previous=single.with_suffix(".json")
        single.write_text(STAGE % leaf,encoding="ascii")
        good(import_asset(engine,single,previous))
        existing=previous.read_bytes()
        combined=room/f"{n+9} stage RGB with explicit seams.usda"
        combined.write_text(STAGE % (leaf+display_color(folded_authored(1,mode="none"))),encoding="ascii")
        assert combined.stat().st_size<16*1024*1024
        if n==32759:
            v=room/"actual 32768 rows native.json"
            result=good(import_asset(engine,combined,v))["import"]
            assert result["vertices"]==32768
            d=json.loads(v.read_bytes())
            assert [len(base64.b64decode(x["geometry"]["rgb_f32le"],validate=True))//12
                    for x in d["objects"]] == [32759,9]
            assert v.stat().st_size<=2*1024*1024
            appended=room/"actual RGB scene aggregate cap on append.json"
            good(run(engine,"import","--scene",previous,"--asset",folded,"--out",appended))
            actual=json.loads(appended.read_bytes())
            assert [len(base64.b64decode(x["geometry"]["rgb_f32le"],validate=True))//12
                    for x in actual["objects"]] == [32759,9]
            assert previous.read_bytes()==existing
        else:
            raw=combined.read_bytes()
            start=set(room.iterdir())
            for out in (prior,absent):
                error(import_asset(engine,combined,out),"vertex_color_budget","usda.mesh.primvars:displayColor")
                error(run(engine,"import","--scene",previous,"--asset",folded,"--out",out),
                      "vertex_color_budget","objects[1]")
                assert prior.read_bytes()==sentinel and not absent.exists() and set(room.iterdir())==start
                assert combined.read_bytes()==raw and previous.read_bytes()==existing
    return {"actual_32768_rows_accepted_with_aliases":True,
            "32769_rejected_in_stage_and_when_appending":True}


def main():
    if not __debug__:
        raise SystemExit("run this oracle without python -O")
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--check-caps",action="store_true",help="exercise actual expanded RGB row caps")
    args.add_argument("--engine",type=Path,help="candidate; omit for frozen red only")
    args.add_argument("--issued",type=Path,required=True,help="frozen R123")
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
