#!/usr/bin/env python3
"""Actual GLB extension refusal and independent baked UV0 comparison."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import struct

from verify_compact_uv_import import digest, error, good, render, run, texture_png
from verify_external_skin_pose import Builder, bits, native_indices, native_rows, write_glb
from verify_stock_top_textured import Glb

KHR = "KHR_texture_transform"
FLAG = "--bake-base-color-uv-transform"
WARNING = "KHR_texture_transform was baked into UV0; texture transform metadata was not retained."
TRANSFORM = {"offset": [.28125,-.21875], "scale": [-.625,1.375], "rotation": .625, "texCoord": 0}
POSITIONS = [(-1.375,-.75,.125), (-.125,-.625,.1875), (-.1875,.8125,.25), (-1.3125,.6875,.1875)]
NORMALS = [(0.,0.,1.)]*len(POSITIONS)
UV = [(-.375,.1875), (.875,-.3125), (1.3125,.9375), (.125,1.1875)]
INDICES = [2,0,1,3,0,2]
MATERIAL = {"baseColorFactor": [.6875,.5,.875,.625], "roughnessFactor": .55, "metallicFactor": .15625}
CAMERA = {"eye":[1.25,1.31,4.55], "target":[-.65,.0,.2], "fov_y_deg":31.}
LIGHT = {"direction":[.23,.38,1.], "color":[.92,1.,.88], "intensity":3.15}


def binary32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def authored_bake(uv=UV, t=TRANSFORM, *, mutant=None):
    """Independent scalar reading of Khronos's column-major T*R*S shader."""
    su, sv = t.get("scale", [1.,1.])
    ou, ov = t.get("offset", [0.,0.])
    a = t.get("rotation", 0.)
    c, s = math.cos(a), math.sin(a)
    out = []
    for u,v in uv:
        x, y = su*u, sv*v
        p = ou + c*x - s*y, ov + s*x + c*y
        if mutant == "scale_after_rotate":
            p = ou + su*(c*u - s*v), ov + sv*(s*u + c*v)
        if mutant == "v_flip":
            p = p[0], 1.-p[1]
        if mutant == "premature_wrap":
            p = p[0] % 1., p[1] % 1.
        out.append(tuple(map(binary32, p)))
    return out


def asset(path, uv=UV, *, declared=None, transform=None, mixed=False):
    """One real embedded OPAQUE PNG material, authored normals and indexed UV0."""
    b = Builder()
    p = b.rows(POSITIONS, "VEC3", target=34962, bounds=True)
    n = b.rows(NORMALS, "VEC3", target=34962)
    st = b.rows(uv, "VEC2", target=34962)
    i = b.rows([(i,) for i in INDICES], "SCALAR", 5123, 34963)
    texture = {"index": 0, "texCoord": 0}
    pbr = deepcopy(MATERIAL)
    pbr["baseColorTexture"] = texture
    doc = {"asset":{"version":"2.0","generator":"independent texture-transform study"},
           "scene":0, "scenes":[{"nodes":[0]}],
           "nodes":[{"mesh":0,"name":"surveyed painted panel"}],
           "meshes":[{"primitives":[{"attributes":{"POSITION":p,"NORMAL":n,"TEXCOORD_0":st},
                                     "indices":i,"mode":4,"material":0}]}],
           "materials":[{"alphaMode":"OPAQUE","pbrMetallicRoughness":pbr}],
           "images":[{"bufferView":b.store(texture_png("base")),"mimeType":"image/png"}],
           "textures":[{"source":0,"sampler":0}],
           "samplers":[{"magFilter":9728,"minFilter":9728,"wrapS":10497,"wrapT":10497}]}
    if mixed:
        # A second material's untransformed base color, data map and tangent
        # normal must remain exact, even sharing the first material's PNG.
        q = b.rows([(x + 2.0,y,z) for x,y,z in POSITIONS], "VEC3", target=34962, bounds=True)
        tangent = b.rows([(1.,-0.,0.,-1.)]*len(POSITIONS), "VEC4", target=34962)
        doc["nodes"] += [{"mesh":0,"name":"reused transformed material","translation":[.125,.1875,-.5]},
                         {"mesh":1,"name":"untransformed all role panel"}]
        doc["scenes"][0]["nodes"] += [1,2]
        doc["meshes"].append({"primitives":[{"attributes":{"POSITION":q,"NORMAL":n,"TEXCOORD_0":st,
                                                          "TANGENT":tangent},
                                            "indices":i,"mode":4,"material":1}]})
        # The untransformed panel uses original UV0, even when the first
        # primitive's companion has already baked its own input accessor.
        doc["meshes"][1]["primitives"][0]["attributes"]["TEXCOORD_0"] = b.rows(UV, "VEC2", target=34962)
        for k, kind in enumerate(("mr","normal"),1):
            doc["images"].append({"bufferView":b.store(texture_png(kind)),"mimeType":"image/png"})
            doc["textures"].append({"source":k,"sampler":0})
        second = deepcopy(MATERIAL)
        second.update({"baseColorTexture":{"index":0},"metallicRoughnessTexture":{"index":1}})
        doc["materials"].append({"alphaMode":"OPAQUE","pbrMetallicRoughness":second,
                                 "normalTexture":{"index":2,"scale":.75}})
    if declared is not None:
        doc["extensionsUsed"] = [KHR]
        if declared == "required":
            doc["extensionsRequired"] = [KHR]
    if transform is not None:
        texture["extensions"] = {KHR: deepcopy(transform)}
    b.write(doc, path)


def convert(engine, path, out, *, bake=False):
    flags = (FLAG,) if bake else ()
    return run(engine, "import", "--asset", path, *flags, "--out", out)


def shot(engine, source, output):
    doc=json.loads(source.read_bytes())
    doc.update(camera=CAMERA, light=LIGHT)
    fixed = output.with_name(output.stem + " fixed camera.scene.json")
    fixed.write_text(json.dumps(doc,separators=(",", ":"),allow_nan=False),encoding="utf-8")
    return render(engine, fixed, output)["pixel_sha256"]


def frozen(engine, work):
    required, optional = work / "required mapped asset.glb", work / "optional mapped asset.glb"
    asset(required, declared="required", transform=TRANSFORM)
    asset(optional, declared="optional", transform=TRANSFORM)
    original = [p.read_bytes() for p in (required, optional)]
    prior, absent = work / "prior.scene.json", work / "never.scene.json"
    old = b"existing output for independent refusal checks"
    prior.write_bytes(old)
    start = set(work.iterdir())
    required_error = [error(convert(engine, required, out), "unsupported_glb", "asset")
                      for out in (prior, absent)]
    optional_error = [error(convert(engine, optional, out), "unsupported_texture", "textures")
                      for out in (prior, absent)]
    explicit_error = [error(convert(engine, required, out, bake=True), "usage", FLAG)
                      for out in (prior, absent)]
    assert prior.read_bytes() == old and not absent.exists() and set(work.iterdir()) == start
    assert [p.read_bytes() for p in (required, optional)] == original

    before = authored_bake()
    assert any(v < 0. for row in before for v in row) and any(v > 1. for row in before for v in row)
    renders = {}
    for mode in ("baked", "scale_after_rotate", "v_flip", "premature_wrap", "identity"):
        control = work / f"{mode}.glb"
        native = work / f"{mode}.scene.json"
        asset(control, uv=UV if mode == "identity" else authored_bake(mutant=mode))
        response = good(convert(engine, control, native))
        assert response["import"]["vertices"] == 4 and response["import"]["triangles"] == 2
        renders[mode] = shot(engine, native, work / f"{mode}.png")
    assert len(set(renders.values())) == len(renders), renders
    return {"required_glb_sha256":digest(original[0]), "optional_glb_sha256":digest(original[1]),
            "required_errors":required_error, "optional_errors":optional_error,
            "explicit_flag_red":explicit_error, "never_overwrites": True,
            "CPU_pixels_of_baked_and_counterfactual_coordinates": renders,
            "independent_baked_uv_f32":before}


def exact_authored_native(path, uv):
    doc=json.loads(path.read_bytes())
    obj=doc["objects"][0]
    geo=obj["geometry"]
    for field,want,columns in (("positions",POSITIONS,3),("normals",NORMALS,3),("uv",uv,2)):
        rows=native_rows(geo[field],columns)
        assert [bits(row) for row in rows] == [bits(row) for row in want], field
    assert native_indices(geo["indices"]) == INDICES
    binding=obj["base_color_texture"]
    assert binding["image"] == 0 and bits([binding["alpha_factor"]]) == bits([MATERIAL["baseColorFactor"][3]])
    m=obj["material"]
    assert bits(m["base_color"]) == bits(MATERIAL["baseColorFactor"][:3])
    assert bits([m["roughness"],m["metallic"]]) == bits([MATERIAL["roughnessFactor"],MATERIAL["metallicFactor"]])


def exact_authored_export(path, uv):
    g=Glb(path)
    doc=g.doc
    prim,=doc["meshes"][0]["primitives"]
    assert not any(key in doc for key in ("extensionsRequired","extensionsUsed","extensions"))
    assert set(prim["attributes"]) == {"POSITION","NORMAL","TEXCOORD_0"}
    for key,want,fmt in (("POSITION",POSITIONS,"VEC3"),("NORMAL",NORMALS,"VEC3"),("TEXCOORD_0",uv,"VEC2")):
        _,_,raw=g.accessor(prim["attributes"][key],fmt,(5126,),len(want),34962)
        assert raw == b"".join(bits(row) for row in want), key
    _,fmt,raw=g.accessor(prim["indices"],"SCALAR",(5123,5125),len(INDICES),34963)
    assert [i for (i,) in fmt.iter_unpack(raw)] == INDICES
    pbr=doc["materials"][0]["pbrMetallicRoughness"]
    assert "extensions" not in pbr["baseColorTexture"]
    ref=doc["textures"][pbr["baseColorTexture"]["index"]]
    image=doc["images"][ref["source"]]
    assert image["mimeType"] == "image/png" and "uri" not in image
    assert g.view(image["bufferView"])[1] == texture_png("base")
    sampler=doc["samplers"][ref["sampler"]]
    assert (sampler["minFilter"],sampler["magFilter"],sampler["wrapS"],sampler["wrapT"]) == (9728,9728,10497,10497)


def expect_baked(engine, source, out):
    reply=good(convert(engine, source, out, bake=True))
    assert reply["import"]["warnings"] == [WARNING], reply
    return reply


def candidate(engine, issued, root):
    room=root/"actual candidate"
    room.mkdir()
    original=root/"required mapped asset.glb"
    raw=original.read_bytes()
    baked=root/"baked.scene.json"
    fixed_uv=authored_bake()
    travel=room/"native only"
    travel.mkdir()
    observed=[]
    for mode in ("optional","required"):
        source=root/f"{mode} mapped asset.glb"
        output=room/f"{mode} result.scene.json"
        expect_baked(engine, source, output)
        assert output.read_bytes() == baked.read_bytes()
        exact_authored_native(output,fixed_uv)
        observed.append(output)
    relocated=travel/"editable without original GLB.scene.json"
    observed[1].rename(relocated)
    parked=room/"removed authored source.glb"
    original.rename(parked)
    try:
        assert set(travel.iterdir()) == {relocated} and not original.exists()
        out=room/"exact CPU comparison.png"
        assert shot(engine,relocated,out) == shot(issued,baked,room/"frozen same view.png")
        assert out.read_bytes() == (room/"frozen same view.png").read_bytes()
        export=room/"reopened ordinary GLB.glb"
        reference=room/"frozen ordinary GLB.glb"
        good(run(engine,"export","--scene",relocated,"--out",export))
        good(run(issued,"export","--scene",baked,"--out",reference))
        assert export.read_bytes() == reference.read_bytes()
        exact_authored_export(export,fixed_uv)
    finally:
        parked.rename(original)
    assert original.read_bytes() == raw

    authored=room/"affected and unaffected maps.glb"
    control=room/"only affected coordinates independently baked.glb"
    asset(authored,declared="required",transform=TRANSFORM,mixed=True)
    asset(control,uv=fixed_uv,mixed=True)
    out=room/"mixed converted.scene.json"
    previous=room/"mixed frozen companion.scene.json"
    receipt=expect_baked(engine,authored,out)
    assert receipt["import"]["objects"] == 3
    good(convert(issued,control,previous))
    assert out.read_bytes() == previous.read_bytes()
    doc=json.loads(out.read_bytes())
    untouched=doc["objects"][2]
    assert untouched["base_color_texture"]["image"] == doc["objects"][0]["base_color_texture"]["image"] == 0
    assert untouched["normal_texture"]["image"] == 2 and untouched["metallic_roughness_texture"]["image"] == 1
    assert [bits(v) for v in untouched["geometry"]["uv"]] == [bits(v) for v in UV]
    mixed_pixels = shot(engine,out,room/"mixed corrected.png")
    assert mixed_pixels == shot(issued,previous,room/"mixed frozen.png")

    identity_uv=[(-0.,.1875),*UV[1:]]
    zero=room/"identity stage.glb"
    zero_ref=room/"plain signed zero.glb"
    zero_native=room/"identity.scene.json"
    zero_control=room/"identity frozen.scene.json"
    asset(zero,uv=identity_uv,declared="optional",transform={})
    asset(zero_ref,uv=identity_uv)
    expect_baked(engine,zero,zero_native)
    good(convert(issued,zero_ref,zero_control))
    assert zero_native.read_bytes() == zero_control.read_bytes()
    assert bits(json.loads(zero_native.read_bytes())["objects"][0]["geometry"]["uv"][0]) == bits(identity_uv[0])

    bound=room/"both exact UV endpoints.glb"
    bound_out=room/"bounded UV0.scene.json"
    asset(bound,declared="optional",transform={"offset":[-128.,128.],"scale":[0.,0.]})
    expect_baked(engine,bound,bound_out)
    exact_authored_native(bound_out,[(-128.,128.)]*len(UV))
    return {"whole_native_and_reexport_exact":True,
            "mixed_CPU_pixels_sha256":mixed_pixels,
            "mixed_shared_png_other_roles_untouched":True,
            "identity_signed_zero":True,"includes_both_exact_UV_bounds":True}


def candidate_refusals(engine, root):
    room=root/"typed candidate refusals"
    room.mkdir()
    original=root/"required mapped asset.glb"
    original_bytes=original.read_bytes()
    magic,version,size,meta_len,meta_type=struct.unpack_from("<4sIII4s",original_bytes)
    assert (magic,version,size,meta_type) == (b"glTF",2,len(original_bytes),b"JSON")
    source_doc=json.loads(original_bytes[20:20+meta_len])
    bin_len,bin_type=struct.unpack_from("<I4s",original_bytes,20+meta_len)
    source_bin=original_bytes[28+meta_len:]
    assert bin_type == b"BIN\0" and bin_len == len(source_bin)
    absent,prior,mutated=(room/name for name in ("never.scene.json","prior.scene.json","altered source.glb"))
    prior.write_bytes(b"untouched previous output")

    def primary(d):
        return d["materials"][0]

    def factors(d):
        return primary(d)["pbrMetallicRoughness"]

    def base(d):
        return factors(d)["baseColorTexture"]

    def ext(d):
        return base(d)["extensions"][KHR]

    def attrs(d):
        return d["meshes"][0]["primitives"][0]["attributes"]

    def unused(d):
        plain=deepcopy(primary(d))
        plain["pbrMetallicRoughness"]["baseColorTexture"].pop("extensions")
        d["materials"].append(plain)
        d["meshes"][0]["primitives"][0]["material"]=1

    def quantized(d):
        coord=d["accessors"][attrs(d)["TEXCOORD_0"]]
        coord.update(componentType=5123,normalized=True)

    def wrong_count(d):
        d["accessors"][attrs(d)["TEXCOORD_0"]]["count"]=3

    cases=[
        ("unknown required extension",lambda d:d["extensionsRequired"].append("KHR_materials_unlit")),
        ("unknown optional extension",lambda d:d["extensionsUsed"].append("KHR_materials_unlit")),
        ("extension list not declared",lambda d:d.pop("extensionsUsed")),
        ("duplicate declaration",lambda d:d["extensionsUsed"].append(KHR)),
        ("unhandled material extension",lambda d:primary(d).update(extensions={"KHR_materials_unlit":{}})),
        ("unhandled base texture extension",lambda d:base(d)["extensions"].update(VENDOR_sample={})),
        ("extension dictionary outside allowed sites",lambda d:d["meshes"][0]["primitives"][0].update(
            extensions={"VENDOR_surface_metadata":{}})),
        ("declared but not used",unused),
        ("no payload on any material",lambda d:base(d).pop("extensions")),
        ("empty extension dictionary",lambda d:base(d).update(extensions={})),
        ("null extension dictionary",lambda d:base(d).update(extensions=None)),
        ("null rotation is not omitted",lambda d:ext(d).update(rotation=None)),
        ("unsupported rotation unit key",lambda d:ext(d).update(rotationDegrees=30)),
        ("wrong offset shape",lambda d:ext(d).update(offset=[.5])),
        ("outer texCoord selects secondary set",lambda d:base(d).update(texCoord=1)),
        ("extension texCoord selects secondary set",lambda d:ext(d).update(texCoord=1)),
        ("secondary UV attribute even when unused",lambda d:attrs(d).update(TEXCOORD_1=attrs(d)["TEXCOORD_0"])),
        ("no authored UV0",lambda d:attrs(d).pop("TEXCOORD_0")),
        ("no normalized integer UV in this bake",quantized),
        ("affected material alpha mask",lambda d:primary(d).update(alphaMode="MASK",alphaCutoff=.5)),
        ("affected material alpha blend",lambda d:primary(d).update(alphaMode="BLEND")),
        ("affected material double sided",lambda d:primary(d).update(doubleSided=True)),
        ("must not clamp authored material roughness",lambda d:factors(d).update(roughnessFactor=.03125)),
        ("affected material identity MR map",lambda d:factors(d).update(metallicRoughnessTexture={"index":0})),
        ("affected material identical transformed MR map",lambda d:factors(d).update(
            metallicRoughnessTexture={"index":0,"extensions":{KHR:deepcopy(TRANSFORM)}})),
        ("affected material independent normal map",lambda d:primary(d).update(normalTexture={"index":0})),
        ("affected material unsupported occlusion",lambda d:primary(d).update(occlusionTexture={"index":0})),
        ("not nearest",lambda d:d["samplers"][0].update(minFilter=9729)),
        ("not repeat",lambda d:d["samplers"][0].update(wrapT=33071)),
        ("missing explicit filter",lambda d:d["samplers"][0].pop("magFilter")),
        ("post transform UV outside bound",lambda d:ext(d).update(offset=[127.75,.25],scale=[1.,1.],rotation=0)),
        ("just beyond positive precision boundary",lambda d:ext(d).update(offset=[128.0000001,0.],scale=[0.,0.])),
    ]
    records={}
    for label,change in cases:
        doc=deepcopy(source_doc)
        change(doc)
        write_glb(mutated,doc,source_bin)
        authored=mutated.read_bytes()
        assert authored != original_bytes
        for out in (prior,absent):
            records[label]=error(convert(engine,mutated,out,bake=True),"unsupported_texture_transform",KHR)["code"]
        assert mutated.read_bytes() == authored and prior.read_bytes() == b"untouched previous output"
        assert not absent.exists() and set(room.iterdir()) == {prior,mutated}

    doc=deepcopy(source_doc)
    wrong_count(doc)
    write_glb(mutated,doc,source_bin)
    error(convert(engine,mutated,absent,bake=True),"invalid_glb","TEXCOORD_0")
    doc=deepcopy(source_doc)
    doc["images"][0].update(uri="never-read-external.png")
    write_glb(mutated,doc,source_bin)
    error(convert(engine,mutated,absent,bake=True),"unsupported_texture","textures")

    # The opt-in must not change ordinary required/optional behavior, even
    # after an earlier successful conversion in this same process environment.
    error(convert(engine,original,absent),"unsupported_glb","asset")
    error(convert(engine,root/"optional mapped asset.glb",absent),"unsupported_texture","textures")
    assert original.read_bytes() == original_bytes and not absent.exists()
    assert not list(room.glob(".rozz-*.tmp"))
    return {"typed_profile_refusals":records,"all_prior_and_absent_destinations_untouched":True}


def main():
    if not __debug__:
        raise SystemExit("run this oracle without python -O")
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--engine", type=Path, help="candidate; omit for frozen red only")
    args.add_argument("--issued", type=Path, required=True, help="frozen R115")
    args.add_argument("--work", type=Path, required=True, help="new directory for generated witnesses")
    opts = args.parse_args()
    opts.work.mkdir()
    root=opts.work.resolve()
    report=frozen(opts.issued.resolve(),root)
    if opts.engine is not None:
        report["candidate"]=candidate(opts.engine.resolve(),opts.issued.resolve(),root)
        report["refusals"]=candidate_refusals(opts.engine.resolve(),root)
    print(json.dumps(report,sort_keys=True))


if __name__ == "__main__":
    main()
