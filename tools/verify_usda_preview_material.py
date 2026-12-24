#!/usr/bin/env python3
"""Real USDA UsdPreviewSurface scalar bindings, frozen red and native material oracle."""
import argparse
import json
from pathlib import Path
import struct

from verify_compact_uv_import import digest, error, good, render, run
from verify_external_skin_pose import bits
from verify_stock_top_textured import Glb
from verify_usda_facevarying import STAGE, import_asset, mesh


WARM={"base_color":[.875,.1875,.3125],"roughness":.21875,"metallic":.625}
COOL={"base_color":[.15625,.6875,.9375],"roughness":.71875,"metallic":.125}
DEFAULT={"base_color":[.8,.8,.8],"roughness":.8,"metallic":0.}
NORMALS=[(-0.,.6,.8),(.6,0.,.8),(.0,-.6,.8)]
ST=[(-0.,.1875),(.875,1.125),(-.375,.6875)]
CAMERA={"eye":[.48,1.07,5.3],"target":[0.,.1,.20],"fov_y_deg":39.}
LIGHT={"direction":[.32,.39,1.],"color":[.93,1.,.88],"intensity":3.4}
INSTANCES=[("Copper",(-1.35,-.65,.20),(-.15,-.62,.28),(-.71,.66,.42)),
           ("Atlantic",(.02,-.64,.22),(1.4,-.78,.19),(.70,.65,.36)),
           (None,(-.50,.72,.125),(.51,.73,.208),(.03,1.55,.28))]


def preview(name,m,*,shader="Surface"):
    c=tuple(m["base_color"])
    return f'''        def Material "{name}"
        {{
            token outputs:surface.connect = </RozzModeling/Looks/{name}/{shader}.outputs:surface>
            def Shader "{shader}"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = {c!r}
                float inputs:metallic = {m["metallic"]!r}
                float inputs:roughness = {m["roughness"]!r}
                int inputs:useSpecularWorkflow = 0
                float inputs:opacity = 1.0
                float inputs:opacityThreshold = 0.0
                token outputs:surface
            }}
        }}
'''


def geometry(no,bind,points):
    g=mesh(no,points,NORMALS,[2,0,1],ST,"vertex")
    if bind is not None:
        label=f'def Mesh "Mesh_{no}"'
        assert g.count(label)==1
        g=g.replace(label,label+' (prepend apiSchemas = ["MaterialBindingAPI"])',1)
        close="    }\n"
        assert g.count(close)==1
        g=g.replace(close,f"        rel material:binding = </RozzModeling/Looks/{bind}>\n"+close,1)
    return g


def stage(*,mats=None,binding=True,instances=INSTANCES):
    # Table order differs from mesh order. Two distinct binding names and
    # one unbound sibling detect simply assigning the first/default material.
    if mats is None:
        mats=preview("Atlantic",COOL,shader="Pbr")+preview("Copper",WARM)
    looks='' if not binding else '    def Scope "Looks"\n    {\n'+mats+'    }\n'
    meshes=''.join(geometry(i,name if binding else None,points)
                   for i,(name,*points) in enumerate(instances))
    return (STAGE % (looks+meshes)).encode("ascii")


def prepare_frozen(issued,room):
    source,plain=[room/name for name in ("independent scalar preview surface.UsDa","plain geometry control.usda")]
    raw=stage()
    source.write_bytes(raw)
    plain.write_bytes(stage(binding=False))
    prior,absent=[room/name for name in ("prior.json","never.json")]
    sentinel=b"previous editable file unchanged on old profile refusal"
    prior.write_bytes(sentinel)
    start=set(room.iterdir())
    refused=[error(import_asset(issued,source,out),"unsupported_usda","usda.root")
             for out in (prior,absent)]
    assert source.read_bytes()==raw and prior.read_bytes()==sentinel and not absent.exists()
    assert start==set(room.iterdir())

    native=room/"old explicit geometry.scene.json"
    frozen=good(import_asset(issued,plain,native))["import"]
    assert (frozen["objects"],frozen["vertices"],frozen["triangles"])==(3,9,3)
    assert frozen["warnings"]==["USDA has no scene materials; imported meshes use the default material."]
    doc=json.loads(native.read_bytes())
    doc.update(camera=CAMERA,light=LIGHT)
    hashes={}
    choices=[
        ("native independent authored materials",[WARM,COOL,DEFAULT]),
        ("ordinary default loses material",[DEFAULT,DEFAULT,DEFAULT]),
        ("native swapped material binding",[COOL,WARM,DEFAULT]),
        ("ignore authored roughness",[dict(WARM,roughness=.8),dict(COOL,roughness=.8),DEFAULT]),
        ("ignore authored metallic",[dict(WARM,metallic=0.),dict(COOL,metallic=0.),DEFAULT]),
    ]
    for tag,materials in choices:
        for obj,m in zip(doc["objects"],materials,strict=True):
            obj["material"]=m
        control=room/f"{tag}.json"
        control.write_text(json.dumps(doc,separators=(",",":"),allow_nan=False),encoding="ascii")
        image=room/f"{tag}.png"
        hashes[tag]=render(issued,control,image)["pixel_sha256"]
    assert len(set(hashes.values()))==len(hashes),hashes
    wire=room/"old independently authored native GLB.glb"
    good(run(issued,"export","--scene",room/"native independent authored materials.json","--out",wire))
    return {"frozen_typed_refusals":refused,"no_writes":True,"objects":3,"vertices":9,"triangles":3,
            "source_material_USDA_sha256":digest(raw),"frozen_independent_native_GLb_sha256":digest(wire.read_bytes()),
            "actual_native_CPU_counterfactuals":hashes}


MATERIAL_WARNING="USDA UsdPreviewSurface scalar materials were flattened into native OPAQUE factors."
UNBOUND_WARNING="USDA meshes without a material binding use the default material."
GEOMETRY_WARNING="USDA has no scene materials; imported meshes use the default material."


def factor_words(m):
    return bits([*m["base_color"],m["roughness"],m["metallic"]])


def exact_project(path, expected):
    value=json.loads(path.read_bytes())
    assert len(value["objects"])==len(expected)
    assert not value.get("images") and not value.get("stock_athletic_top")
    for obj,factors in zip(value["objects"],expected,strict=True):
        assert factor_words(obj["material"])==factor_words(factors)
        assert not obj.get("double_sided") and not any(k.endswith("_texture") for k in obj)
    return value


def exact_glb(path,expected):
    a=Glb(path)
    assert len(a.doc["meshes"])==len(expected)
    assert not a.doc.get("images") and not a.doc.get("textures") and not a.doc.get("extensionsUsed")
    for entry,want in zip(a.doc["meshes"],expected,strict=True):
        prim,=entry["primitives"]
        m=a.doc["materials"][prim["material"]]
        assert m.get("alphaMode","OPAQUE")=="OPAQUE" and "alphaCutoff" not in m
        assert not m.get("doubleSided") and not set(m)-{"pbrMetallicRoughness","alphaMode","doubleSided"}
        pbr=m["pbrMetallicRoughness"]
        assert set(pbr)=={"baseColorFactor","roughnessFactor","metallicFactor"}
        c=pbr["baseColorFactor"]
        assert bits(c)==bits([*want["base_color"],1.])
        assert bits([pbr["roughnessFactor"],pbr["metallicFactor"]])==bits([want["roughness"],want["metallic"]])


def candidate(engine,issued,root):
    room=root/"actual candidate"
    room.mkdir()
    original=root/"independent scalar preview surface.UsDa"
    raw=original.read_bytes()
    native=room/"new preserved material scene.json"
    receipt=good(import_asset(engine,original,native))["import"]
    legacy=good(import_asset(issued,root/"plain geometry control.usda",room/"frozen explicit scene.json"))["import"]
    assert receipt["warnings"]==[MATERIAL_WARNING,UNBOUND_WARNING]
    assert {k:v for k,v in receipt.items() if k!="warnings"}=={k:v for k,v in legacy.items() if k!="warnings"}
    expected=[WARM,COOL,DEFAULT]
    actual=exact_project(native,expected)
    geom=root/"old explicit geometry.scene.json"
    plain=json.loads(geom.read_bytes())
    assert [ob["id"] for ob in actual["objects"]]==["import-Mesh_0","import-Mesh_1","import-Mesh_2"]
    assert all({k:v for k,v in a.items() if k!="material"}=={k:v for k,v in b.items() if k!="material"}
               for a,b in zip(actual["objects"],plain["objects"],strict=True))
    assert {k:v for k,v in actual.items() if k!="objects"}=={k:v for k,v in plain.items() if k!="objects"}
    legacy_again=room/"still old scope only.json"
    assert good(import_asset(engine,root/"plain geometry control.usda",legacy_again))["import"]==legacy
    assert legacy_again.read_bytes()==geom.read_bytes()

    only=room/"native only after moving source aside"
    only.mkdir()
    moved=only/"reopened fully native material.json"
    native.rename(moved)
    parked=room/"source temporarily moved out.UsDa"
    original.rename(parked)
    try:
        assert set(only.iterdir())=={moved} and not original.exists()
        wire=room/"actual preserved factors.glb"
        good(run(engine,"export","--scene",moved,"--out",wire))
        assert wire.read_bytes()==(root/"old independently authored native GLB.glb").read_bytes()
        exact_glb(wire,expected)
        round_native=room/"roundtrip from OPAQUE GLB.json"
        good(run(engine,"import","--asset",wire,"--out",round_native))
        exact_project(round_native,expected)
        actual.update(camera=CAMERA,light=LIGHT)
        fixed=room/"actual fixed camera.json"
        fixed.write_text(json.dumps(actual,separators=(",",":"),allow_nan=False),encoding="ascii")
        shot=room/"actual frames.png"
        got=render(engine,fixed,shot)["pixel_sha256"]
        control=root/"native independent authored materials.png"
        assert shot.read_bytes()==control.read_bytes()
        assert shot.read_bytes()!=(root/"ordinary default loses material.png").read_bytes()

        # USD writer is still intentionally geometry-only, as declared
        # by its unchanged scope receipt; it does not roundtrip materials.
        stage_export=room/"actual geometry-only USDA.usda"
        old_stage_export=room/"legacy same geometry-only USDA.usda"
        rec=good(run(engine,"export","--scene",moved,"--out",stage_export))
        old_rec=good(run(issued,"export","--scene",geom,"--out",old_stage_export))
        assert rec["scope"]==old_rec["scope"]=="geometry_only"
        assert {k:v for k,v in rec.items() if k not in ("out","generation_ms")} == {
            k:v for k,v in old_rec.items() if k not in ("out","generation_ms")}
        assert stage_export.read_bytes()==old_stage_export.read_bytes()
        assert b"material:binding" not in stage_export.read_bytes()
    finally:
        parked.rename(original)
    assert original.read_bytes()==raw

    # All-bound alternate fixture: reuse one material over multiple meshes,
    # use a second differently named Shader, and omit only neutral defaults.
    # An above-midpoint decimal should round directly to 0x3f000001 (not
    # through float64); extremes accept without floor/clamp or sign erasure.
    low={"base_color":[-0.,.5,0.],"roughness":.04,"metallic":-0.}
    high={"base_color":[1.,.125,.25],"roughness":1.,"metallic":1.}
    token="0.50000002980232238769531250000000000001"
    no_defaults="\n".join(line for line in preview("_Low",low,shader="Pbr_02").split("\n")
                           if not any(w in line for w in ("useSpecularWorkflow","opacity")))
    no_defaults=no_defaults.replace("(-0.0, 0.5, 0.0)",f"(-0.0, {token}, 0.0)",1)
    assert no_defaults.count(token)==1
    # Slots may be authored in any order: deliberately swap R/M and move
    # the output declaration earlier without modifying any value.
    lines=no_defaults.splitlines(keepends=True)
    mi=next(i for i,s in enumerate(lines) if "inputs:metallic" in s)
    ri=next(i for i,s in enumerate(lines) if "inputs:roughness" in s)
    oi=next(i for i,s in enumerate(lines) if s.strip()=="token outputs:surface")
    lines[mi],lines[ri],lines[oi]=lines[oi],lines[mi],lines[ri]
    alternate=room/"all bound with only required literal factors.usda"
    reversed_names=[("_Low",*INSTANCES[0][1:]),("_High",*INSTANCES[1][1:]),("_Low",*INSTANCES[2][1:])]
    alternate.write_bytes(stage(mats="".join(lines)+preview("_High",high),instances=reversed_names))
    exact_low=dict(low,base_color=[-0.,struct.unpack("<f",struct.pack("<I",0x3f000001))[0],0.])
    alternate_native=room/"direct f32, shared material across two meshes.json"
    result=good(import_asset(engine,alternate,alternate_native))["import"]
    assert result["warnings"]==[MATERIAL_WARNING]
    gold=[exact_low,high,exact_low]
    doc=exact_project(alternate_native,gold)
    assert bits(doc["objects"][0]["material"]["base_color"][:2])==b"\0\0\0\x80\x01\0\0\x3f"
    assert bits([doc["objects"][0]["material"]["metallic"]])==b"\0\0\0\x80"
    alt_wire=room/"authored endpoints and signed-zero OPAQUE factors.glb"
    good(run(engine,"export","--scene",alternate_native,"--out",alt_wire))
    exact_glb(alt_wire,gold)

    appended=room/"append to existing with duplicate imported ID.json"
    orig_native=geom.read_bytes()
    good(run(engine,"import","--scene",geom,"--asset",original,"--out",appended))
    added=json.loads(appended.read_bytes())
    assert [ob["id"] for ob in added["objects"]]==["import-Mesh_0","import-Mesh_1","import-Mesh_2",
                                                 "import-Mesh_0-2","import-Mesh_1-2","import-Mesh_2-2"]
    assert added["objects"][:3]==plain["objects"] and geom.read_bytes()==orig_native
    assert (added["camera"],added["light"])==(plain["camera"],plain["light"])
    assert [factor_words(o["material"]) for o in added["objects"][3:]]==[factor_words(x) for x in expected]
    return {"factor_words_native_GLb_and_GLb_reopen_exact":True,"sole_scope_no_external_resolver":True,
            "literal_midpoint_word":"3f000001","signed_zeros_and_roughness_0_04_endpoints_exact":True,
            "shared_material_and_all_bound_receipt":True,"ordinary_geometry_USDA_output_unchanged":True,
            "source_removed_native_reopen":True,"mixed_append_old_camera_unchanged":True,
            "actual_CPU_pixels_sha256":got}


def candidate_refusals(engine,root):
    room=root/"typed material refusals"
    room.mkdir()
    original=root/"independent scalar preview surface.UsDa"
    raw=original.read_bytes()
    plain=root/"old explicit geometry.scene.json"
    changed,prior,absent=[room/name for name in ("changed.usda","prior.json","never.json")]
    sentinel=b"previous native remains exact"
    prior.write_bytes(sentinel)
    start=set(room.iterdir())
    selector=b"        rel material:binding = </RozzModeling/Looks/Copper>\n"
    workflow=b"int inputs:useSpecularWorkflow = 0"
    roughness=b"float inputs:roughness = 0.21875"
    color=b"color3f inputs:diffuseColor = (0.875, 0.1875, 0.3125)"
    opacity=b"float inputs:opacity = 1.0"
    real_target=b"</RozzModeling/Looks/Atlantic/Pbr.outputs:surface>"
    assert raw.count(real_target)==1
    shader_path="usda.root.Looks.shader"
    mat_path="usda.root.Looks.material"
    binding_path="usda.mesh.material:binding"
    looks_path="usda.root.Looks"

    def edit(old,new):
        assert old in raw,old
        return raw.replace(old,new,1)

    base_mats=preview("Atlantic",COOL,shader="Pbr")+preview("Copper",WARM)
    independent_linked=b"color3f inputs:diffuseColor.connect = </RozzModeling/Looks/Atlantic/Finish.outputs:surface>"
    modifier=b"prepend apiSchemas = [\"MaterialBindingAPI\"]"
    expected=[
        ("roughness below native floor refuses rather than clamps",edit(roughness,b"float inputs:roughness = 0.039"),
         "unsupported_usda",shader_path),
        ("roughness above one",edit(roughness,b"float inputs:roughness = 1.0625"),"unsupported_usda",shader_path),
        ("nonfinite roughness",edit(roughness,b"float inputs:roughness = inf"),"invalid_usda",shader_path),
        ("malformed float",edit(roughness,b"float inputs:roughness = value"),"invalid_usda",shader_path),
        ("negative metallic",edit(b"float inputs:metallic = 0.625",b"float inputs:metallic = -0.125"),
         "unsupported_usda",shader_path),
        ("over-one metallic",edit(b"float inputs:metallic = 0.625",b"float inputs:metallic = 1.125"),
         "unsupported_usda",shader_path),
        ("over-one linear RGB",edit(color,b"color3f inputs:diffuseColor = (1.25, 0.1875, 0.3125)"),
         "unsupported_usda",shader_path),
        ("negative linear RGB",edit(color,b"color3f inputs:diffuseColor = (0.875, -0.01, 0.3125)"),
         "unsupported_usda",shader_path),
        ("nonfinite RGB",edit(color,b"color3f inputs:diffuseColor = (0.875, NaN, 0.3125)"),
         "invalid_usda",shader_path),
        ("incomplete color vector",edit(color,b"color3f inputs:diffuseColor = (0.875, 0.1875)"),
         "invalid_usda",shader_path),
        ("no implicit roughness",edit(roughness,b""),"invalid_usda",shader_path),
        ("no implicit diffuse color",edit(color,b""),"invalid_usda",shader_path),
        ("no implicit metallic",edit(b"float inputs:metallic = 0.625",b""),"invalid_usda",shader_path),
        ("specular workflow is not reinterpreted",edit(workflow,b"int inputs:useSpecularWorkflow = 1"),
         "unsupported_usda",shader_path),
        ("not opaque BLEND",edit(opacity,b"float inputs:opacity = 0.6875"),"unsupported_usda",shader_path),
        ("not opaque MASK",edit(b"float inputs:opacityThreshold = 0.0",b"float inputs:opacityThreshold = .5"),
         "unsupported_usda",shader_path),
        ("different shader family",edit(b'info:id = "UsdPreviewSurface"',b'info:id = "UsdUVTexture"'),
         "unsupported_usda",shader_path),
        ("unsupported emissive even when zero",edit(color,color+b"\n color3f inputs:emissiveColor = (0,0,0)"),
         "unsupported_usda",shader_path),
        ("explicit color space not silently discarded",edit(color,color+b' (colorSpace = "srgb_rec709_scene")'),
         "invalid_usda",shader_path),
        ("map connection forbidden",edit(color,independent_linked),"unsupported_usda",shader_path),
        ("asset file forbidden",edit(color,color+b"\n asset inputs:file = @opaque chart.png@"),
         "unsupported_usda",shader_path),
        ("animated roughness forbidden",edit(roughness,b"float inputs:roughness.timeSamples = {0:0.31}"),
         "unsupported_usda",shader_path),
        ("duplicate authored factor",edit(roughness,roughness+b"\n"+roughness),
         "invalid_usda",shader_path),
        ("missing local Shader output",edit(b"                token outputs:surface\n",b""),
         "invalid_usda",shader_path),
        ("second material shader forbidden",edit(b'            def Shader "Pbr"',
             b'            def Shader "Extra" {}\n            def Shader "Pbr"'),"unsupported_usda",mat_path),
        ("material output must designate its own Shader",
            edit(real_target,b"</RozzModeling/Looks/Copper/Surface.outputs:surface>"),"unsupported_usda",mat_path),
        ("not an alternate shader output",
            edit(real_target,b"</RozzModeling/Looks/Atlantic/Pbr.outputs:displacement>"),
            "unsupported_usda",mat_path),
        ("shader output cannot use layer composition",
            edit(real_target,b"@elsewhere.usda@</RozzModeling/Looks/Atlantic/Pbr.outputs:surface>"),
            "unsupported_usda",mat_path),
        ("binding misses declared material",edit(selector,
             b"        rel material:binding = </RozzModeling/Looks/Unknown>\n"),"unsupported_usda",binding_path),
        ("binding cannot target external material",edit(selector,
             b"        rel material:binding = @elsewhere.usda@</External>\n"),"unsupported_usda",binding_path),
        ("binding cannot be relative",edit(selector,
             b"        rel material:binding = <../Looks/Copper>\n"),"unsupported_usda",binding_path),
        ("material purposes not silently folded",edit(selector,selector.replace(b"material:binding",b"material:binding:preview")),
         "unsupported_usda",binding_path),
        ("unapplied binding API refused",edit(b" ("+modifier+b")",b""),"unsupported_usda","usda.mesh"),
        ("second binding relationship refused",edit(selector,selector+selector),"unsupported_usda","usda.mesh"),
        ("binding API with no direct relationship refused",edit(selector,b""),"invalid_usda",binding_path),
        ("extra API schema refused",edit(modifier,b'prepend apiSchemas = ["MaterialBindingAPI","CollectionAPI"]'),
         "invalid_usda",binding_path),
        ("duplicate declaration refused",stage(mats=base_mats+preview("Copper",COOL)),
         "invalid_usda",mat_path),
        ("unbound declaration refused",stage(mats=base_mats+preview("Dead",COOL)),
         "unsupported_usda",looks_path),
        ("empty Looks refused",stage(mats=""),"invalid_usda",looks_path),
        ("over-long USD identifier",stage(mats=base_mats+preview("_"+"b"*63,COOL)),
         "unsupported_usda",mat_path),
        ("root composition rejected",edit(b'    metersPerUnit = 1\n',b'    metersPerUnit = 1\n    subLayers = [@one.usda@]\n'),
         "unsupported_usda","usda.stage"),
    ]
    tested={}
    for label,bad,code,path in expected:
        assert bad!=raw,label
        changed.write_bytes(bad)
        for out in (prior,absent):
            tested[label]=error(import_asset(engine,changed,out),code,path)["code"]
        assert changed.read_bytes()==bad and original.read_bytes()==raw
        assert prior.read_bytes()==sentinel and not absent.exists() and set(room.iterdir())==start|{changed}

    # The second mesh's late binding fails after a valid first material
    # and mesh have already been read. Verify no partial project append.
    late=edit(b"rel material:binding = </RozzModeling/Looks/Atlantic>",
              b"rel material:binding = </RozzModeling/Looks/Unknown>")
    changed.write_bytes(late)
    initial=plain.read_bytes()
    for out in (prior,absent):
        error(run(engine,"import","--scene",plain,"--asset",changed,"--out",out),
              "unsupported_usda",binding_path)
    assert changed.read_bytes()==late and plain.read_bytes()==initial
    assert prior.read_bytes()==sentinel and not absent.exists() and set(room.iterdir())==start|{changed}
    alias=room/"symlink aliases source.json"
    alias.symlink_to(original)
    error(import_asset(engine,original,alias),"output_conflict",str(alias))
    assert alias.is_symlink() and alias.read_bytes()==raw and original.read_bytes()==raw
    return {"typed_refusals":tested,"late_binding_preserves_prior_and_existing_scene":True,
            "source_alias_preserved":True}


def candidate_caps(engine,root):
    room=root/"real bounded in-layer material declarations"
    room.mkdir()
    prior,absent=room/"prior.json",room/"never.json"
    sentinel=b"protect previous native"
    prior.write_bytes(sentinel)

    def form(total):
        factors=[]
        looks=[]
        geo=[]
        for i in range(total):
            # Real separate triangle faces, and bindings cover the table.
            x,y=(i%8)*.375-1.5,(i//8)*.375-1.5
            m={"base_color":[i/64,.5,1.],"roughness":.25+(i%8)/16,"metallic":(64-i)/64}
            # Hit the independent identifier limit, with a second 63-byte
            # name in the *same* local property address.
            name = "_"+"m"*62 if i==0 else f"Mat_{i:02}"
            shader = "_"+"s"*62 if i==0 else "Surface"
            factors.append(m)
            looks.append(preview(name,m,shader=shader))
            geo.append((name,(x,y,.25),(x+.25,y,.25),(x+.125,y+.25,.25)))
        return stage(mats="".join(looks),instances=geo),factors

    at,above,out=[room/name for name in ("64 material rows.usda","65 material rows.usda","at profile cap.json")]
    src,want=form(64)
    at.write_bytes(src)
    record=good(import_asset(engine,at,out))["import"]
    assert (record["objects"],record["vertices"],record["triangles"])==(64,192,64)
    assert record["warnings"]==[MATERIAL_WARNING]
    exact_project(out,want)
    src,_=form(65)
    above.write_bytes(src)
    initial=set(room.iterdir())
    for target in (prior,absent):
        error(import_asset(engine,above,target),"import_limit","usda.root.Looks")
        assert prior.read_bytes()==sentinel and not absent.exists() and above.read_bytes()==src
        assert set(room.iterdir())==initial
    return {"actual_64_materials_preserved":True,"valid_65_refused_bounded_without_writes":True,
            "two_63_byte_identifiers_in_same_local_path":True}


def main():
    if not __debug__:
        raise SystemExit("run this oracle without python -O")
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--check-caps",action="store_true",help="exercise actual material and identifier bounds")
    args.add_argument("--engine",type=Path,help="candidate; omit for frozen red only")
    args.add_argument("--issued",type=Path,required=True,help="frozen R121")
    args.add_argument("--work",type=Path,required=True,help="new directory for generated witnesses")
    opts=args.parse_args()
    opts.work.mkdir()
    room=opts.work.resolve()
    data=prepare_frozen(opts.issued.resolve(),room)
    if opts.engine is not None:
        data["candidate"]=candidate(opts.engine.resolve(),opts.issued.resolve(),room)
        data["refusals"]=candidate_refusals(opts.engine.resolve(),room)
        if opts.check_caps:
            data["caps"]=candidate_caps(opts.engine.resolve(),room)
    print(json.dumps(data,sort_keys=True))


if __name__=="__main__":
    main()
