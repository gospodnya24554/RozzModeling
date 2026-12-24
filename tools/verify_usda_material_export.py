#!/usr/bin/env python3
"""Frozen material-loss witness and explicit same-layer static USDA round trip."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import struct

from verify_compact_uv_import import error, good, render, run, texture_png
from verify_external_skin_pose import bits, native_indices, native_rows
from verify_stock_top_textured import Glb
from verify_usda_preview_material import DEFAULT, GEOMETRY_WARNING, MATERIAL_WARNING, NORMALS, ST, preview, stage

if not __debug__:
    raise RuntimeError("run without Python optimization")

FROZEN = "e7a7094b4c3d34d2d7487acec71da962d2764e71964080fcc0bd7bbea3f67535"
FLAG = "--preserve-usda-materials"
COPPER = {"base_color":[.8623046875,.15625,.3125], "roughness":.34375, "metallic":.625}
OCEAN = {"base_color":[.1650390625,.6767578125,.908203125], "roughness":.71875, "metallic":.15625}
ZERO_RED = {"base_color":[0.,.5,.75], "roughness":.04, "metallic":0.}
NEGATIVE_ZERO_RED = {"base_color":[-0.,.5,.75], "roughness":.04, "metallic":0.}
MATERIALS = (COPPER,OCEAN,COPPER,ZERO_RED,NEGATIVE_ZERO_RED)
P = [
    [(-1.5,-.625,.1875),(-.40625,-.6875,.25),(-1.,.5625,.4375)],
    [(-.3125,-.6875,.25),(.875,-.59375,.203125),(.3125,.6875,.375)],
    [(.9375,-.625,.1875),(1.9375,-.5,.25),(1.375,.6875,.4375)],
    [(-.75,.8125,.125),(.1875,.71875,.125),(-.375,1.375,.3125)],
    [(.28125,.71875,.25),(1.375,.875,.203125),(.71875,1.5,.15625)],
]
CAMERA = {"eye":[.4375,.9375,5.25],"target":[.1875,.3125,.25],"fov_y_deg":44.}
LIGHT = {"direction":[.3125,.375,1.],"color":[.9375,1.,.875],"intensity":3.25}
TRIANGLE = [2,0,1]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def compact(doc):
    return json.dumps(doc,separators=(",",":"),allow_nan=False).encode()


def f32(n):
    return struct.unpack("<f",struct.pack("<f",n))[0]


def rows_words(rows):
    return b"".join(bits(row) for row in rows)


def expect_factors(value, expected):
    assert bits([*value["base_color"],value["roughness"],value["metallic"]])==bits(
        [*expected["base_color"],expected["roughness"],expected["metallic"]]),(value,expected)


def input_stage():
    # Deliberately not first-use order, and two numerically equal but
    # bit-distinct materials. These are authored graph/surface factors.
    table = "".join(preview(name,m) for name,m in [
        ("Cooling",OCEAN),("Zero_Neg",NEGATIVE_ZERO_RED),("Copper",COPPER),("Zero_Pos",ZERO_RED)])
    return stage(mats=table,instances=[(name,*p) for name,p in zip(
        ("Copper","Cooling","Copper","Zero_Pos","Zero_Neg"),P,strict=True)])


def exact_project(path, factors=MATERIALS, uv=None):
    if uv is None:
        uv = [(f32(u), f32(1.-f32(v))) for u,v in ST]
    doc=json.loads(path.read_bytes())
    assert len(doc["objects"])==len(factors)
    assert not doc.get("images") and not doc.get("stock_athletic_top")
    for pos,obj,mat in zip(P,doc["objects"],factors,strict=True):
        expect_factors(obj["material"],mat)
        assert not obj.get("double_sided") and not any(k.endswith("_texture") for k in obj)
        assert bits(obj["position"])==bits([0.,0.,0.])
        g=obj["geometry"]
        assert rows_words(native_rows(g["positions"],3))==rows_words(pos)
        assert rows_words(native_rows(g["normals"],3))==rows_words(NORMALS)
        assert rows_words(native_rows(g["uv"],2))==rows_words(uv)
        assert native_indices(g["indices"])==TRIANGLE
    return doc


def export(engine, source, out, *, materials=False):
    return run(engine,"export","--scene",source,*((FLAG,) if materials else ()),"--out",out)


def fixed(source, target):
    d=json.loads(source.read_bytes())
    target.write_bytes(compact(dict(d,camera=CAMERA,light=LIGHT)))
    return target


def scope_controls(working):
    tex=deepcopy(working)
    tex["images"]=[base64.b64encode(texture_png("base")).decode()]
    tex["objects"][0]["base_color_texture"] = {"image":0,"alpha_factor":.875}
    side=deepcopy(working)
    side["objects"][0]["double_sided"]=True
    side["objects"][0]["geometry"].pop("uv")
    rgb=deepcopy(working)
    rgb["objects"][0]["geometry"]={
        "kind":"mesh_compact_rgb",
        "positions":base64.b64encode(rows_words(P[0])).decode(),
        "normals":base64.b64encode(rows_words(NORMALS)).decode(),
        "indices":"u16le:"+base64.b64encode(struct.pack("<3H",*TRIANGLE)).decode(),
        "rgb_f32le":base64.b64encode(rows_words([(.75,.2,.3),(-0.,.8,.7),(.4,.1,.9)])).decode(),
    }
    return {"PNG base map":tex,"double sided":side,"authored vertex RGB":rgb}


def frozen(engine, work):
    usd=work/"independent Looks material sources.usda"
    usd.write_bytes(input_stage())
    native=work/"native material source.scene.json"
    rec=good(run(engine,"import","--asset",usd,"--out",native))["import"]
    doc=exact_project(native)
    assert rec["warnings"]==[MATERIAL_WARNING]
    assert (rec["objects"],rec["vertices"],rec["triangles"])==(5,15,5)
    native_bytes=native.read_bytes()
    source_glb=work/"source actual native.glb"
    good(run(engine,"export","--scene",native,"--out",source_glb))

    plain=work/"frozen default material-less export.usda"
    export_receipt=good(export(engine,native,plain))
    assert export_receipt["scope"]=="geometry_only"
    emitted=plain.read_bytes()
    assert b"Looks" not in emitted and b"inputs:diffuseColor" not in emitted and b"material:binding" not in emitted

    reference=deepcopy(doc)
    for o in reference["objects"]:
        o["material"]=DEFAULT
    ref=work/"same geometry manually default materials.scene.json"
    ref.write_bytes(compact(reference))
    plain_ref=work/"old default material geometry.usda"
    assert good(export(engine,ref,plain_ref))["scope"]=="geometry_only"
    assert emitted==plain_ref.read_bytes()
    reopened=work/"actual lossy round trip.scene.json"
    returned=good(run(engine,"import","--asset",plain,"--out",reopened))["import"]
    assert returned["warnings"]==[GEOMETRY_WARNING]
    exact_project(reopened,(DEFAULT,)*5)
    frame_a=work/"original materials.png"
    frame_b=work/"materials lost on old export.png"
    a=render(engine,fixed(native,work/"original fixed view.scene.json"),frame_a)
    b=render(engine,fixed(reopened,work/"lost fixed view.scene.json"),frame_b)
    assert a["pixel_sha256"]!=b["pixel_sha256"] and frame_a.read_bytes()!=frame_b.read_bytes()

    prior,absent=work/"previous result.usda",work/"must-not-be-created.usda"
    sentinel=b"previous owned output must not be changed"
    prior.write_bytes(sentinel)
    start=set(work.iterdir())
    first_red=[error(export(engine,native,out,materials=True),"usage",FLAG)
               for out in (prior,absent)]
    assert not absent.exists() and prior.read_bytes()==sentinel and start==set(work.iterdir())
    bad={}
    for (name,doc),code in zip(scope_controls(doc).items(),
        ("unsupported_texture_backend","unsupported_double_sided_backend","unsupported_vertex_color_backend"),
        strict=True):
        src=work/(name+".scene.json")
        raw=compact(doc)
        src.write_bytes(raw)
        start=set(work.iterdir())
        bad[name]=[error(export(engine,src,out),code,"--out") for out in (prior,absent)]
        assert src.read_bytes()==raw and not absent.exists() and prior.read_bytes()==sentinel
        assert start==set(work.iterdir())
    assert native.read_bytes()==native_bytes
    return {
        "baseline_sha256":sha(engine.read_bytes()),"authored_material_source_sha256":sha(usd.read_bytes()),
        "native_input_sha256":sha(native_bytes),"native_glb_sha256":sha(source_glb.read_bytes()),
        "geometry_only_usda_sha256":sha(emitted),
        "default_export_scope":export_receipt["scope"],"frozen_explicit_red":first_red,
        "current_scoped_no_write":bad,"all_inputs_and_prior_preserved":True,
        "real_pixels_before_and_after_old_export":{
            "authored":a["pixel_sha256"],"dropped_materials":b["pixel_sha256"]},
        "old_default_matches_manually_default_materials":True,
    }


NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def array(stage, attribute):
    m=re.search(r"^\s*"+re.escape(attribute)+r"\s*=\s*\[([^\]]*)\]",stage,flags=re.M)
    assert m,attribute
    return NUMBER.findall(m[1])


def ordered_wire(path, *, uv_expected=None):
    """Independent structural check of the emitted canonical subset, not an OpenUSD runtime."""
    txt=path.read_bytes().decode("ascii")
    assert txt.startswith('#usda 1.0\n(')
    assert txt.count('def Xform "RozzModeling"')==1
    assert txt.count('def Scope "Looks"')==1
    assert txt.count('prepend apiSchemas = ["MaterialBindingAPI"]')==5
    assert all(x not in txt for x in ('@','references','subLayers','opacity','texture','doubleSided','displayColor'))
    looks,body=txt.split('    def Mesh "Mesh_0"',1)
    body='    def Mesh "Mesh_0"'+body
    tokens=re.findall(
        r'def Material "(Material_[0-9]+)"\s*\{\s*'
        r'token outputs:surface.connect = </RozzModeling/Looks/(Material_[0-9]+)/Preview\.outputs:surface>\s*'
        r'def Shader "Preview"\s*\{\s*uniform token info:id = "UsdPreviewSurface"\s*'
        r'color3f inputs:diffuseColor = \(([^)]*)\)\s*float inputs:metallic = (\S+)\s*'
        r'float inputs:roughness = (\S+)\s*token outputs:surface\s*\}\s*\}',looks)
    assert len(tokens)==4 and looks.count('def Shader')==4 and looks.count('def Material')==4
    for i,((name,target,c,m,r),expected) in enumerate(zip(tokens,
            (COPPER,OCEAN,ZERO_RED,NEGATIVE_ZERO_RED),strict=True)):
        assert name==target==f"Material_{i}"
        expect_factors(dict(base_color=list(map(float,NUMBER.findall(c))),roughness=float(r),metallic=float(m)),expected)
    nodes=[match for match in re.finditer(r'    def Mesh "Mesh_([0-9]+)"',body)]
    assert [int(node[1]) for node in nodes]==list(range(5))
    assert body.count('rel material:binding =')==5
    for i,(start,end,pos) in enumerate(zip([a.start() for a in nodes],
            [a.start() for a in nodes[1:]]+[len(body)],P,strict=True)):
        piece=body[start:end]
        assert piece.count('prepend apiSchemas = ["MaterialBindingAPI"]')==1
        fields=(("point3f[] points",pos),("normal3f[] normals",NORMALS),
                ("texCoord2f[] primvars:st",ST if uv_expected is None else uv_expected[i]))
        for attribute,rows in fields:
            assert bits(list(map(float,array(piece,attribute))))==rows_words(rows),(i,attribute)
        assert list(map(int,array(piece,"int[] faceVertexCounts")))==[3]
        assert list(map(int,array(piece,"int[] faceVertexIndices")))==TRIANGLE
        link=re.findall(r'rel material:binding = </RozzModeling/Looks/(Material_[0-9]+)>',piece)
        assert link==[f"Material_{[0,1,0,2,3][i]}"]
    return sha(path.read_bytes())


def glb_words(p,uvs=None):
    g=Glb(p)
    j=g.doc
    assert not j.get("images") and not j.get("textures") and not j.get("skins") and not j.get("animations")
    assert len(j["meshes"])==5
    for i,(mesh,points,want) in enumerate(zip(j["meshes"],P,MATERIALS,strict=True)):
        primitive,=mesh["primitives"]
        a=primitive["attributes"]
        assert set(a)=={"POSITION","NORMAL","TEXCOORD_0"}
        uv = [(f32(u),f32(1.-f32(v))) for u,v in ST] if uvs is None else uvs[i]
        for attr,shape,rows in (("POSITION","VEC3",points),("NORMAL","VEC3",NORMALS),("TEXCOORD_0","VEC2",uv)):
            assert g.accessor(a[attr],shape,(5126,),3,34962)[2]==rows_words(rows),(i,attr)
        _,fmt,data=g.accessor(primitive["indices"],"SCALAR",(5123,5125),3,34963)
        assert [x for x, in fmt.iter_unpack(data)]==TRIANGLE
        m=j["materials"][primitive["material"]]
        assert m.get("alphaMode","OPAQUE")=="OPAQUE" and not m.get("doubleSided")
        f=m["pbrMetallicRoughness"]
        assert set(f)=={"baseColorFactor","roughnessFactor","metallicFactor"}
        assert bits(f["baseColorFactor"][3:])==bits([1.])
        expect_factors(dict(base_color=f["baseColorFactor"][:3],roughness=f["roughnessFactor"],metallic=f["metallicFactor"]),want)
    return g.digest


def accepted(rec, expected, target):
    assert (rec["scope"],rec["format"],rec["materials"])==("static_usda_preview_materials","usda",expected)
    assert rec["output_bytes"]==target.stat().st_size<=16*1024*1024
    return rec


def candidate(engine, base, work, ref):
    src=work/"native material source.scene.json"
    original=src.read_bytes()
    write=work/"exact new material export.UsDa"
    rec=accepted(good(export(engine,src,write,materials=True)),4,write)
    assert (rec["geometry"]["meshes"],rec["geometry"]["vertices"],rec["geometry"]["triangles"])==(5,15,5)
    y=ordered_wire(write)
    stash=work/"portable single-stage copy"
    stash.mkdir()
    moved=write.rename(stash/write.name)
    old=work/"source temporarily aside.scene.json"
    src.rename(old)
    try:
        # Move the output into a fresh directory and reopen through both
        # binaries. Only the R127 writer is new; the actual R126 reader
        # must understand this complete layer without any sidecar.
        assert set(stash.iterdir())=={moved} and not src.exists()
        proofs=[]
        for label,binary in (("candidate actual importer",engine),("R126 legacy importer",base)):
            native=stash/(label+".scene.json")
            rec=good(run(binary,"import","--asset",moved,"--out",native))["import"]
            assert rec["warnings"]==[MATERIAL_WARNING]
            exact_project(native)
            out=stash/(label+".glb")
            good(run(binary,"export","--scene",native,"--out",out))
            assert glb_words(out)==ref["native_glb_sha256"]
            fixed_view=fixed(native,stash/(label+" fixed view.scene.json"))
            png=stash/(label+".png")
            info=render(binary,fixed_view,png)
            assert info["pixel_sha256"]==ref["real_pixels_before_and_after_old_export"]["authored"]
            assert png.read_bytes()==(work/"original materials.png").read_bytes()
            proofs.append(native)
        assert proofs[0].read_bytes()==proofs[1].read_bytes()
        again=stash/"repeat preserving export.usda"
        accepted(good(export(engine,proofs[0],again,materials=True)),4,again)
        assert again.read_bytes()==moved.read_bytes()
    finally:
        old.rename(src)
    assert original==src.read_bytes()

    legacy=work/"default must not be changed by this option.usda"
    assert good(export(engine,src,legacy))["scope"]=="geometry_only"
    assert legacy.read_bytes()==(work/"frozen default material-less export.usda").read_bytes()

    # With one known V double-rounding loss, exact f32 conversion (not a
    # clamp or approximation) must remain the original writer convention.
    edge_doc=exact_project(src)
    edge_doc["objects"][2]["geometry"]["uv"][0][1]=2**-26
    edge_src=stash/"f32 edge only.scene.json"
    edge_src.write_bytes(compact(edge_doc))
    edge=stash/"the f32 V limit.usda"
    accepted(good(export(engine,edge_src,edge,materials=True)),4,edge)
    edge_st=[list(ST) for _ in range(5)]
    edge_st[2][0]=(ST[0][0],1.)
    ordered_wire(edge,uv_expected=edge_st)
    edge_out=stash/"rounding after one complement.scene.json"
    good(run(base,"import","--asset",edge,"--out",edge_out))
    actual=json.loads(edge_out.read_bytes())
    all_uv=[]
    for i,o in enumerate(actual["objects"]):
        want=[(u,f32(1.-f32(v))) for u,v in edge_st[i]]
        assert rows_words(native_rows(o["geometry"]["uv"],2))==rows_words(want)
        all_uv.append(want)
    out=stash/"exact GLB after old V convention.glb"
    good(run(engine,"export","--scene",edge_out,"--out",out))
    hold=glb_words(out,all_uv)
    return {"exact_scalar_wires_and_order":True,"four_distinct_bitwise_materials":4,
            "authored_static_material_USDA_sha256":y,
            "read_back_by_exact_R126_importer":True,"static_GLB_sha256":ref["native_glb_sha256"],
            "exact_native_CPU_pixels_sha256":ref["real_pixels_before_and_after_old_export"]["authored"],
            "legacy_output_unchanged":True,"f32_v_caveat":{"input":2**-26,"written_t":1.0,"reopened_v":0.0,
                                                          "out_glb_sha256":hold}}


def guards(engine,work):
    src=work/"native material source.scene.json"
    room=work/"bounded export guard cases"
    room.mkdir()
    absent,prior=room/"new.usda",room/"actual previous.usda"
    original=src.read_bytes()
    sentinel=b"keep this previous asset"
    prior.write_bytes(sentinel)
    got={}
    for name,value in scope_controls(exact_project(src)).items():
        probe=room/(name+".scene.json")
        raw=compact(value)
        probe.write_bytes(raw)
        code={"PNG base map":"unsupported_texture_backend","double sided":"unsupported_double_sided_backend",
              "authored vertex RGB":"unsupported_vertex_color_backend"}[name]
        got[name]=error(export(engine,probe,absent,materials=True),code,"--out")
        assert probe.read_bytes()==raw and not absent.exists()
    d=exact_project(src)
    bad_shapes={
        "spherical procedural source": {"kind":"sphere","radius":.375,"segments":12},
        "wrapped author source": {"kind":"modified","source":d["objects"][0]["geometry"],
                                  "modifiers":[{"kind":"rotate","degrees":[0,15,0]}]},
        "synthesized normal source": {k:v for k,v in d["objects"][0]["geometry"].items() if k!="normals"},
    }
    for name,g in bad_shapes.items():
        bad=deepcopy(d)
        bad["objects"][0]["geometry"]=g
        test=room/(name+".scene.json")
        test.write_bytes(compact(bad))
        got[name]=error(export(engine,test,absent,materials=True),"unsupported_usda_materials","objects[0].geometry")
        assert not absent.exists()
    exact=room/"64 unique after 65 bound meshes.scene.json"
    cd=deepcopy(d)
    row=cd["objects"][0]
    cd["objects"]=[]
    for i in range(65):
        o=deepcopy(row)
        o["id"]=f"bounded-{i}"
        o["position"]=[i/64,0,0]
        o["material"]=dict(COPPER,base_color=[(i%64)/128,.25,.5625])
        cd["objects"].append(o)
    exact.write_bytes(compact(cd))
    cap=room/"64 unique materials, 65 bindings.usda"
    accepted(good(export(engine,exact,cap,materials=True)),64,cap)
    read=room/"64 material reopen.scene.json"
    reread=good(run(engine,"import","--asset",cap,"--out",read))["import"]
    assert reread["objects"]==65 and reread["warnings"]==[MATERIAL_WARNING]
    actual=json.loads(read.read_bytes())
    for a,b in zip(actual["objects"],cd["objects"],strict=True):
        expect_factors(a["material"],b["material"])
    overflow=room/"65 unique material cap.scene.json"
    cd["objects"][-1]["material"]["base_color"][0]=.5
    overflow.write_bytes(compact(cd))
    got["unique material limit"]=error(export(engine,overflow,absent,materials=True),"usda_material_limit","materials")
    assert prior.read_bytes()==sentinel and not absent.exists()

    got["new-only occupied"]=error(export(engine,src,prior,materials=True),"output_conflict",str(prior))
    wrong=room/"must not write other format.glb"
    got["output suffix"]=error(export(engine,src,wrong,materials=True),"output_format","--out")
    assert not wrong.exists()
    got["native source only"]=error(run(engine,"export",FLAG,"--out",absent),"usage","--scene")
    got["duplicate switch"]=error(run(engine,"export","--scene",src,FLAG,FLAG,"--out",absent),"usage",FLAG)
    got["nonflag value guard"]=error(run(engine,"export","--scene",FLAG,"--out",absent),"usage","--scene")
    got["unrelated override guard"]=error(run(engine,"export","--scene",src,FLAG,"--commands",room/"must not open.json","--out",absent),
                                            "usage",FLAG)
    assert not absent.exists()
    if os.name=="posix":
        hard,sym=room/"hard link to native.usda",room/"symlink to native.usda"
        os.link(src,hard)
        sym.symlink_to(src)
        for link in (hard,sym):
            got[link.name]=error(export(engine,src,link,materials=True),"output_conflict",str(link))
        assert hard.read_bytes()==sym.read_bytes()==original and sym.is_symlink()
    contender=room/"competing open file target.usda"
    start=set(room.iterdir())
    with ThreadPoolExecutor(max_workers=2) as pool:
        a,b=pool.map(lambda p: export(engine,p,contender,materials=True),(src,exact))
    yes,no=(a,b) if a.returncode==0 else (b,a)
    success=good(yes)
    got["other concurrent publication refused"]=error(no,"output_conflict",str(contender))
    assert success["materials"] in (4,64) and success["output_bytes"]==contender.stat().st_size
    assert set(room.iterdir())==start|{contender}
    assert src.read_bytes()==original and prior.read_bytes()==sentinel and not absent.exists()
    return {"typed_refusals":got,"64_unique_sets_supported_in_65_meshes":True,
            "existing_input_and_outputs_preserved":True}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--engine",type=Path,help="candidate; omit to replay only the frozen red")
    args=parser.parse_args()
    base=args.baseline.resolve(strict=True)
    assert sha(base.read_bytes())==FROZEN
    work=args.out.resolve()
    work.mkdir()
    receipt=frozen(base,work)
    if args.engine:
        engine=args.engine.resolve(strict=True)
        receipt["candidate_sha256"]=sha(engine.read_bytes())
        receipt["portability_and_exactness"]=candidate(engine,base,work,receipt)
        receipt["guarded_scope"]=guards(engine,work)
    print(json.dumps(receipt,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
