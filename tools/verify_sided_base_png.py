#!/usr/bin/env python3
"""Independent static textured double-sided GLB, frozen refusal and CPU controls."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import struct
import zlib

from verify_compact_uv_import import chunk, error, good, render, run
from verify_double_sided import analytic
from verify_external_skin_pose import Builder, bits, native_indices, native_rows, write_glb
from verify_stock_top_textured import Glb

if not __debug__:
    raise RuntimeError("run without Python optimization")

FROZEN = "406567f5a7253fd631da3644d4f7cf5aae8351826cbfbc83f942591afd7232b8"
FLAG = "--preserve-double-sided"
VERTEX_COLOR = "--preserve-vertex-colors"
POINTS = [(-.8125, -.6875, .15625), (.875, -.5625, .21875),
          (.75, .8125, .3125), (-.71875, .65625, .1875)]
NORMALS = [(-0., .6, .8), (-.6, 0., .8), (.48, -.36, .8), (.6, -0., .8)]
TINY = struct.unpack("<f", struct.pack("<I", 1))[0]
UV = [(-0., TINY), (1.3125, -.1875), (1.1875, 1.3125), (-.375, .875)]
INDICES = [2, 0, 1, 3, 0, 2]
PBR = {"baseColorFactor": [.6875, .8125, .4375, .625],
       "roughnessFactor": .53125, "metallicFactor": .15625}
NATIVE_LIGHT = {"direction": [.25, .375, 1.], "color": [.875, 1., .9375], "intensity": 2.75}
FRONT = {"eye": [.375, .21875, 4.], "target": [.0625, .0625, .21875], "fov_y_deg": 37.5}
BACK = {"eye": [-.1875, .3125, -3.25], "target": FRONT["target"], "fov_y_deg": 37.5}
SIDES = {"front": FRONT, "back": BACK}
NATIVE_ID = "woven-wayfinder"
PNG_DIMS = (11, 7)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def compact(doc):
    return json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()


def painted_png(*, opaque=False, rgb=False):
    """Pattern with varying quadrants, repeated UV and real zero alpha texels."""
    w, h = PNG_DIMS
    rows = bytearray()
    for y in range(h):
        rows.append(0)
        for x in range(w):
            rows.extend(((39 + 37*x + 19*y) % 256,
                         (23 + 13*x + 41*y) % 256,
                         (171 - 21*x + 9*y) % 256))
            if not rgb:
                rows.append(255 if opaque else (57*x + 83*y) % 256)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2 if rgb else 6, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"sRGB", b"\0")
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def authored(path, *, side=True, image=None, uv=UV):
    """Self-contained glTF 2.0: separate binary FLOAT P/N/UV and u16 I."""
    b = Builder()
    p = b.rows(POINTS, "VEC3", target=34962, bounds=True)
    n = b.rows(NORMALS, "VEC3", target=34962)
    st = b.rows(uv, "VEC2", target=34962)
    i = b.rows([(x,) for x in INDICES], "SCALAR", 5123, 34963)
    image = painted_png() if image is None else image
    t = b.store(image)
    b.write({"asset": {"version": "2.0", "generator": "independent woven sign oracle"},
             "scene": 0, "scenes": [{"nodes": [0]}],
             "nodes": [{"mesh": 0, "name": NATIVE_ID}],
             "meshes": [{"primitives": [{"attributes": {"POSITION": p, "NORMAL": n,
                                                        "TEXCOORD_0": st},
                                        "indices": i, "mode": 4, "material": 0}]}],
             "materials": [{"alphaMode": "OPAQUE", "doubleSided": side,
                            "pbrMetallicRoughness": dict(PBR, baseColorTexture={"index": 0, "texCoord": 0})}],
             "images": [{"bufferView": t, "mimeType": "image/png"}],
             "textures": [{"source": 0, "sampler": 0}],
             "samplers": [{"magFilter": 9728, "minFilter": 9728, "wrapS": 10497, "wrapT": 10497}]},
            path)


def authored_native(*, view, flip=False, image=None, clear=False, side=False, uv=UV):
    """Native comparator authored by hand, not by stripping the candidate output."""
    geo = {"kind": "mesh", "positions": POINTS, "indices": INDICES,
           "normals": [[-x for x in n] for n in NORMALS] if flip else NORMALS}
    obj = {"id": "import-" + NATIVE_ID, "position": [0., 0., 0.],
           "material": {"base_color": PBR["baseColorFactor"][:3],
                        "roughness": PBR["roughnessFactor"], "metallic": PBR["metallicFactor"]},
           "geometry": geo}
    doc = {"version": 1, "objects": [obj], "camera": SIDES[view], "light": NATIVE_LIGHT}
    if not clear:
        geo["uv"] = uv
        obj["base_color_texture"] = {"image": 0, "alpha_factor": PBR["baseColorFactor"][3]}
        doc["images"] = [base64.b64encode(painted_png() if image is None else image).decode()]
    if side:
        obj["double_sided"] = True
    return doc


def load_asset(engine, source, output, *flags):
    return run(engine, "import", "--asset", source, *flags, "--out", output)


def native_control(engine, work, name, **options):
    ref = work / (name + ".scene.json")
    ref.write_bytes(compact(authored_native(**options)))
    return render(engine, ref, work / (name + ".png"))["pixel_sha256"]


def frozen(engine, work):
    source = work / "woven wayfinder original.glb"
    control = work / "independent one-sided paint.glb"
    authored(source)
    authored(control, side=False)
    before = source.read_bytes()
    prior, absent = work / "prior.scene.json", work / "not written.scene.json"
    old = b"existing output for exact no-write checks"
    prior.write_bytes(old)
    start = set(work.iterdir())
    refused = {}
    for mode, flags, code, path in (("ordinary", (), "unsupported_texture", "textures"),
                                     ("explicit", (FLAG,), "unsupported_double_sided", "asset")):
        refused[mode] = [error(load_asset(engine, source, target, *flags), code, path)
                         for target in (absent, prior)]
    assert prior.read_bytes() == old and not absent.exists() and set(work.iterdir()) == start
    assert source.read_bytes() == before

    # Legacy admits the same geometry, image and sampler when the role is one-sided.
    native = work / "legacy one-sided.scene.json"
    old_reply = good(load_asset(engine, control, native))
    assert (old_reply["import"]["vertices"], old_reply["import"]["triangles"]) == (4, 2)
    native_src = work / "native sides plus texture refusals.scene.json"
    native_src.write_bytes(compact(authored_native(view="front", side=True)))
    frozen_native_error = error(run(engine, "render", "--scene", native_src, "--backend", "cpu",
                                    "--out", absent.with_suffix(".png")),
                                "unsupported_double_sided", "objects[0]")
    assert not absent.with_suffix(".png").exists()

    pixels = {}
    for view in SIDES:
        flip = view == "back"
        pixels[view] = {
            "independent_painted_expected": native_control(engine, work, view + "-proper",
                                                          view=view, flip=flip),
            "counterfactual_flip": native_control(engine, work, view + "-incorrect-flip",
                                                  view=view, flip=not flip),
            "counterfactual_no_png": native_control(engine, work, view + "-no-png",
                                                   view=view, flip=flip, clear=True),
            "counterfactual_uv_flip": native_control(engine, work, view + "-incorrect-v",
                                                    view=view, flip=flip,
                                                    uv=[(u, 1.-v) for u, v in UV]),
            "same_rgb_alpha_only": native_control(engine, work, view + "-alpha-255",
                                                 view=view, flip=flip, image=painted_png(opaque=True)),
        }
        witness = pixels[view].copy()
        assert witness.pop("same_rgb_alpha_only") == witness["independent_painted_expected"]
        assert len(set(witness.values())) == 4, witness
    return {"frozen_sha256": sha(engine.read_bytes()), "source_sha256": sha(before),
            "embedded_png_sha256": sha(painted_png()), "refusals": refused,
            "direct_native_refusal": frozen_native_error, "old_valid_control": old_reply["import"],
            "frozen_cpu_pixel_controls": pixels, "source_and_prior_unchanged": True}


def rows_words(rows):
    return b"".join(bits(row) for row in rows)


def native_words(doc, image, factors=PBR):
    obj, = doc["objects"]
    geo = obj["geometry"]
    assert obj["double_sided"] is True and obj["id"].startswith("import-")
    assert bits(obj["position"]) == bits([0., 0., 0.])
    assert not set(obj).intersection(("normal_texture", "metallic_roughness_texture"))
    binding = obj["base_color_texture"]
    assert set(binding) == {"image", "alpha_factor"} and binding["image"] == 0
    assert bits([binding["alpha_factor"]]) == bits(factors["baseColorFactor"][3:])
    assert bits(obj["material"]["base_color"]) == bits(factors["baseColorFactor"][:3])
    assert bits([obj["material"]["roughness"], obj["material"]["metallic"]]) == bits(
        [factors["roughnessFactor"], factors["metallicFactor"]])
    for key, rows, width in (("positions", POINTS, 3), ("normals", NORMALS, 3), ("uv", UV, 2)):
        slot = "uv_f32le" if key == "uv" and geo["kind"] == "mesh_compact_uv" else key
        assert rows_words(native_rows(geo[slot], width)) == rows_words(rows), key
    assert native_indices(geo["indices"]) == INDICES
    encoded, = doc["images"]
    assert base64.b64decode(encoded, validate=True) == image


def glb_words(path, image, factors=PBR):
    g = Glb(path)
    doc = g.doc
    prim, = doc["meshes"][0]["primitives"]
    assert prim.get("mode", 4) == 4
    attrs = prim["attributes"]
    assert set(attrs) == {"POSITION", "NORMAL", "TEXCOORD_0"}
    for key, shape, rows in (("POSITION", "VEC3", POINTS), ("NORMAL", "VEC3", NORMALS),
                              ("TEXCOORD_0", "VEC2", UV)):
        _, _, data = g.accessor(attrs[key], shape, (5126,), len(rows), 34962)
        assert data == rows_words(rows), key
    _, unpack, data = g.accessor(prim["indices"], "SCALAR", (5123, 5125), len(INDICES), 34963)
    assert [i for (i,) in unpack.iter_unpack(data)] == INDICES
    material = doc["materials"][prim["material"]]
    assert material["doubleSided"] is True and material.get("alphaMode", "OPAQUE") == "OPAQUE"
    assert not set(material).intersection(("alphaCutoff", "normalTexture", "emissiveTexture", "occlusionTexture"))
    f = material["pbrMetallicRoughness"]
    assert not set(f).intersection(("metallicRoughnessTexture", "extensions"))
    assert bits(f["baseColorFactor"]) == bits(factors["baseColorFactor"])
    assert bits([f["roughnessFactor"], f["metallicFactor"]]) == bits(
        [factors["roughnessFactor"], factors["metallicFactor"]])
    binding = f["baseColorTexture"]
    assert binding.get("texCoord", 0) == 0 and "extensions" not in binding
    tex, = doc["textures"]
    a, = doc["images"]
    sampler, = doc["samplers"]
    assert (binding["index"], tex["sampler"], tex["source"]) == (0, 0, 0)
    assert a["mimeType"] == "image/png" and "uri" not in a
    assert g.view(a["bufferView"])[1] == image
    assert [sampler[k] for k in ("minFilter", "magFilter", "wrapS", "wrapT")] == [9728, 9728, 10497, 10497]
    return g.digest


def patched_number(source, target, original, authored_lexeme):
    # Rebuild bounded framing with exact JSON decimal lexeme (no Python f64 round).
    raw = source.read_bytes()
    size = struct.unpack_from("<I", raw, 12)[0]
    meta, rest = raw[20:20+size].rstrip(b" "), raw[20+size:]
    assert meta.count(original) == 1
    meta = meta.replace(original, authored_lexeme)
    meta += b" " * (-len(meta) % 4)
    target.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, 20+len(meta)+len(rest), len(meta), b"JSON")
                       + meta + rest)


def exact_candidate(engine, work, oracle):
    native_only = work / "native after relocation"
    native_only.mkdir()
    authored_inputs = work / "candidate source files"
    authored_inputs.mkdir()
    result = {}
    for case, image in (("RGBA8", painted_png()), ("RGB8", painted_png(rgb=True)),
                        ("RGBA8 alpha-only variant", painted_png(opaque=True))):
        source = authored_inputs / (case + ".glb")
        authored(source, image=image)
        original = source.read_bytes()
        dest = work / (case + ".scene.json")
        rec = good(load_asset(engine, source, dest, FLAG))
        assert rec["scope"] == "static_double_sided" and rec["double_sided_objects"] == 1
        assert rec["vertex_color_rows"] == 0 and rec["import"] == oracle["old_valid_control"]
        assert source.read_bytes() == original
        # The input is physically gone when the saved native document next opens.
        source.unlink()
        moved = native_only / dest.name
        dest.rename(moved)
        persisted = json.loads(moved.read_bytes())
        native_words(persisted, image)
        ex = native_only / (case + ".glb")
        good(run(engine, "export", "--scene", moved, "--out", ex))
        wire = glb_words(ex, image)
        again = native_only / (case + " imported again.scene.json")
        good(load_asset(engine, ex, again, FLAG))
        reopened = json.loads(again.read_bytes())
        native_words(reopened, image)
        # Existing GLB exports do not serialize native object IDs.
        resumed = native_only / (case + " exported again.glb")
        good(run(engine, "export", "--scene", again, "--out", resumed))
        assert resumed.read_bytes() == ex.read_bytes()
        shots = {}
        for view, camera in SIDES.items():
            fixed = native_only / (case + " " + view + ".scene.json")
            fixed.write_bytes(compact(dict(persisted, camera=camera, light=NATIVE_LIGHT)))
            png = native_only / (case + " " + view + ".png")
            info = render(engine, fixed, png)
            assert info["pixel_sha256"] == oracle["frozen_cpu_pixel_controls"][view]["independent_painted_expected"]
            assert png.read_bytes() == (work / (view + "-proper.png")).read_bytes(), (case, view)
            shots[view] = info["pixel_sha256"]
        result[case] = {"glb_sha256": wire, "png_sha256": sha(image),
                        "cpu_pixels": shots, "native_bytes": moved.stat().st_size,
                        "repeat_export_byte_exact": True}

    # Exact direct binary32 PBR parse including authored alpha -0. This
    # positive differs from changing the encoded texel alpha above.
    source = work / "woven wayfinder original.glb"
    midi = authored_inputs / "PBR directly rounded upper-half.glb"
    value = b"0.50000002980232238769531250000000000001"
    patched_number(source, midi, b"[0.6875,0.8125,0.4375,0.625]", b"["+value+b",0.8125,0.4375,-0]")
    expected = struct.unpack("<f", struct.pack("<I", 0x3f000001))[0]
    pbr = dict(PBR, baseColorFactor=[expected, .8125, .4375, -0.])
    precise = native_only / "precision and opaque alpha zero.scene.json"
    good(load_asset(engine, midi, precise, FLAG))
    precise_doc = json.loads(precise.read_bytes())
    native_words(precise_doc, painted_png(), pbr)
    out = native_only / "precision and opaque alpha zero.glb"
    good(run(engine, "export", "--scene", precise, "--out", out))
    result["specific PBR words"] = {"glb_sha256": glb_words(out, painted_png(), pbr),
                                     "R": "0x3f000001", "alpha": "0x80000000"}
    for view, camera in SIDES.items():
        fixed = native_only / ("alpha-factor zero " + view + ".scene.json")
        fixed.write_bytes(compact(dict(precise_doc, camera=camera, light=NATIVE_LIGHT)))
        a = render(engine, fixed, native_only / ("alpha-factor zero " + view + ".png"))
        counter = deepcopy(json.loads(fixed.read_bytes()))
        counter["objects"][0]["base_color_texture"]["alpha_factor"] = 1.0
        fixed.write_bytes(compact(counter))
        b = render(engine, fixed, native_only / ("alpha-factor one " + view + ".png"))
        assert a["pixel_sha256"] == b["pixel_sha256"]

    return result


def legacy_controls(engine, baseline, work):
    legacy = {}
    for label, src, flags in (
        ("plain paint", work / "independent one-sided paint.glb", ()),
        ("plain sides", work / "legacy scalar sides.glb", (FLAG,)),
        ("sides with old vertex colors", work / "legacy RGB sides.glb", (FLAG, VERTEX_COLOR)),
    ):
        if flags:
            src.write_bytes(analytic((1., 1.5, 2.), True, len(flags) == 2, True))
        l = work / ("old " + label + ".scene.json")
        r = work / ("new " + label + ".scene.json")
        a = good(load_asset(baseline, src, l, *flags))
        b = good(load_asset(engine, src, r, *flags))
        assert a["import"] == b["import"]
        if flags:
            assert a["scope"] == b["scope"]
        assert l.read_bytes() == r.read_bytes(), label
        x, y = l.with_suffix(".glb"), r.with_suffix(".glb")
        good(run(baseline, "export", "--scene", l, "--out", x))
        good(run(engine, "export", "--scene", r, "--out", y))
        assert x.read_bytes() == y.read_bytes(), label
        legacy[label] = {"native_sha256": sha(r.read_bytes()), "glb_sha256": sha(y.read_bytes())}
    return legacy


def mixed_fixture(path, source, *, bad=False):
    first = Glb(source)
    doc = deepcopy(first.doc)
    b = Builder()
    b.binary = bytearray(first.bin)
    b.views = doc["bufferViews"]
    b.accessors = doc["accessors"]
    secondary = [(x+2.5, y-.1875, z+.25) for x,y,z in POINTS]
    p = b.rows(secondary, "VEC3", target=34962, bounds=True)
    i = doc["meshes"][0]["primitives"][0]["indices"]
    if bad:
        i = b.rows([(x,) for x in INDICES[:-1] + [4]], "SCALAR", 5123, 34963)
    doc["meshes"].append({"primitives": [{"attributes": {"POSITION":p, "NORMAL":1},
                                          "indices":i, "mode":4, "material":1}]})
    doc["materials"].append({"pbrMetallicRoughness": {"baseColorFactor":[.375,.5,.75,1.],
                                                       "roughnessFactor":.625, "metallicFactor":.25}})
    doc["nodes"].append({"mesh":1,"name":"ordinary-scaffold"})
    doc["scenes"][0]["nodes"].append(1)
    b.write(doc, path)
    return secondary


def sized_png(w, h, noisy=False):
    n = 4*w*h
    colors = hashlib.shake_128(b"file-size-specific synthetic painted panel").digest(n) if noisy else (
        bytes([39, 196, 179, 15])*w*h)
    rows = b"".join(b"\0"+colors[y*4*w:(y+1)*4*w] for y in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR", ihdr)+chunk(b"IDAT", zlib.compress(rows))+chunk(b"IEND", b"")


def actual_guards(engine, work):
    workdir = work / "guarded independent cases"
    workdir.mkdir()
    original = work / "woven wayfinder original.glb"
    original_bytes = original.read_bytes()
    source = Glb(original)
    absent = workdir / "never.scene.json"
    prior = workdir / "prior.scene.json"
    sentinel = b"none of these checks may replace this prior destination"
    prior.write_bytes(sentinel)
    failures = {}

    def refuse(label, path, code, field, flags=(FLAG,)):
        before = set(workdir.iterdir())
        old = path.read_bytes()
        failures[label] = [error(load_asset(engine, path, dst, *flags), code, field)
                           for dst in (absent, prior)]
        assert path.read_bytes() == old and prior.read_bytes() == sentinel
        assert not absent.exists() and set(workdir.iterdir()) == before

    def change(label, code, field, action):
        doc, binary = deepcopy(source.doc), bytearray(source.bin)
        action(doc, binary)
        path = workdir / (label + ".glb")
        write_glb(path, doc, binary)
        refuse(label, path, code, field)

    def m(d): return d["materials"][0]
    def pbr(d): return m(d)["pbrMetallicRoughness"]
    def texture(d): return pbr(d)["baseColorTexture"]
    def attr(d): return d["meshes"][0]["primitives"][0]["attributes"]
    def uv_access(d): return d["accessors"][attr(d)["TEXCOORD_0"]]
    def binary_at(d, semantic):
        a = d["accessors"][attr(d)[semantic]]
        return d["bufferViews"][a["bufferView"]].get("byteOffset", 0) + a.get("byteOffset", 0)
    def png_byte(d):
        v = d["bufferViews"][d["images"][0]["bufferView"]]
        return v["byteOffset"] + v["byteLength"] - 1

    scoped = "unsupported_double_sided"
    mat = "material"
    tex = "textures"
    attrs = "attributes"
    for label, field, mutate in (
        ("declared MASK without base map", mat, lambda d,b: (m(d).update(alphaMode="MASK"),
                                                               pbr(d).pop("baseColorTexture"))),
        ("BLEND", mat, lambda d,b: m(d).update(alphaMode="BLEND")),
        ("declared cutoff on opaque", mat, lambda d,b: m(d).update(alphaCutoff=0)),
        ("explicit null is not opaque", mat, lambda d,b: m(d).update(alphaMode=None)),
        ("explicit null is not absent map", mat, lambda d,b: pbr(d).update(baseColorTexture=None)),
        ("one sided requires ordinary route", mat, lambda d,b: m(d).update(doubleSided=False)),
        ("emissive factors", mat, lambda d,b: m(d).update(emissiveFactor=[.125,0,0])),
        ("emissive map", mat, lambda d,b: m(d).update(emissiveTexture={"index":0})),
        ("occlusion map", mat, lambda d,b: m(d).update(occlusionTexture={"index":0})),
        ("normal map", mat, lambda d,b: m(d).update(normalTexture={"index":0})),
        ("MR map", mat, lambda d,b: pbr(d).update(metallicRoughnessTexture={"index":0})),
        ("second maps slot is unsupported", mat, lambda d,b: texture(d).update(index=1)),
        ("UV selector one", mat, lambda d,b: texture(d).update(texCoord=1)),
        ("UV0 omitted", "TEXCOORD_0", lambda d,b: attr(d).pop("TEXCOORD_0")),
        ("UV0 rows short", "TEXCOORD_0", lambda d,b: uv_access(d).update(count=3)),
        ("normalized 16-bit UV", "TEXCOORD_0", lambda d,b: uv_access(d).update(componentType=5123, normalized=True)),
        ("extra UV attribute", attrs, lambda d,b: attr(d).update(TEXCOORD_1=attr(d)["TEXCOORD_0"])),
        ("extra tangent attribute", attrs, lambda d,b: attr(d).update(TANGENT=attr(d)["NORMAL"])),
        ("no authored normals", "NORMAL", lambda d,b: attr(d).pop("NORMAL")),
        ("negative zero P cannot be exported bit-exact", "POSITION",
         lambda d,b: struct.pack_into("<I",b,binary_at(d,"POSITION"),0x80000000)),
        ("external URI", tex, lambda d,b: d["images"][0].update(uri="different.png")),
        ("null URI is still not embedded profile", tex, lambda d,b: d["images"][0].update(uri=None)),
        ("JPEG MIME", tex, lambda d,b: d["images"][0].update(mimeType="image/jpeg")),
        ("unused second image", tex, lambda d,b: d["images"].append(dict(d["images"][0]))),
        ("texture sampler omitted", tex, lambda d,b: d["textures"][0].pop("sampler")),
        ("sampler mag omitted", tex, lambda d,b: d["samplers"][0].pop("magFilter")),
        ("mipmap filtering", tex, lambda d,b: d["samplers"][0].update(minFilter=9984)),
        ("linear mag", tex, lambda d,b: d["samplers"][0].update(magFilter=9729)),
        ("clamp", tex, lambda d,b: d["samplers"][0].update(wrapS=33071)),
        ("mirror", tex, lambda d,b: d["samplers"][0].update(wrapT=33648)),
        ("node translation", "nodes", lambda d,b: d["nodes"][0].update(translation=[0,0,0])),
        ("hidden node camera", "nodes", lambda d,b: d["nodes"][0].update(camera=0)),
        ("unreferenced material", mat, lambda d,b: d["materials"].append({"doubleSided":True})),
        ("KHR transform", "asset", lambda d,b: texture(d).update(
             extensions={"KHR_texture_transform":{"offset":[.125,.25]}})),
    ):
        change(label, scoped, field, mutate)

    for label, code, field, mutate in (
        ("plain default stays strict", "unsupported_texture", "textures", None),
        ("paired RGB flag not a painted product mode", scoped, "asset", None),
        ("COLOR_0 not silently ignored", "unsupported_vertex_color", "COLOR_0",
         lambda d,b: attr(d).update(COLOR_0=attr(d)["NORMAL"])),
        ("nonfinite UV0", "invalid_glb", "TEXCOORD_0",
         lambda d,b: struct.pack_into("<I",b,binary_at(d,"TEXCOORD_0"),0x7f800000)),
        ("factor roughness unsuitable", "invalid_glb","material",lambda d,b: pbr(d).update(roughnessFactor=.03125)),
        ("float payload malformed", "invalid_glb","bufferViews",lambda d,b: d["bufferViews"][0].update(byteLength=len(b)+1)),
        ("PNG CRC broken", "invalid_texture","textures",lambda d,b: b.__setitem__(png_byte(d),b[png_byte(d)] ^ 1)),
        ("borrowed geometry view posing as PNG", "invalid_texture","textures",
         lambda d,b: d["images"][0].update(bufferView=d["accessors"][attr(d)["NORMAL"]]["bufferView"])),
    ):
        if mutate is None:
            refuse(label, original, code, field, () if code == "unsupported_texture" else (FLAG, VERTEX_COLOR))
        else:
            change(label, code, field, mutate)

    mixed = workdir / "proper scalar companion.glb"
    points = mixed_fixture(mixed, original)
    mixed_native = workdir / "mixed material compound.scene.json"
    got = good(load_asset(engine, mixed, mixed_native, FLAG))
    assert (got["import"]["objects"], got["import"]["vertices"], got["import"]["triangles"],
            got["double_sided_objects"], got["vertex_color_rows"]) == (2, 8, 4, 1, 0)
    stored = json.loads(mixed_native.read_bytes())
    first, sibling = stored["objects"]
    native_words(dict(stored, objects=[first]), painted_png())
    assert sibling["id"] == "import-ordinary-scaffold" and not sibling.get("double_sided")
    assert not set(sibling) & {"base_color_texture", "normal_texture", "metallic_roughness_texture"}
    assert rows_words(native_rows(sibling["geometry"]["positions"], 3)) == rows_words(points)
    mixed_export = workdir / "mixed material compound-export.glb"
    good(run(engine,"export","--scene",mixed_native,"--out",mixed_export))
    doc = Glb(mixed_export).doc
    assert len(doc["images"]) == 1 and len(doc["materials"]) == 2
    assert "baseColorTexture" not in doc["materials"][1]["pbrMetallicRoughness"]
    late = workdir / "invalid index in second scalar primitive.glb"
    mixed_fixture(late, original, bad=True)
    refuse("late index protects first valid painted piece", late, "invalid_glb", "indices")

    for label, image in (("too many texture pixels", sized_png(1024, 257)),
                         ("encoded PNG larger than budget", sized_png(512, 512, True))):
        path = workdir / (label + ".glb")
        authored(path, image=image)
        refuse(label, path, "texture_budget", "textures")
    cap = workdir / "legal exact texel limit.glb"
    cap_native = workdir / "legal exact texel limit.scene.json"
    image_cap = sized_png(512, 512)
    authored(cap, image=image_cap)
    good(load_asset(engine, cap, cap_native, FLAG))
    native_words(json.loads(cap_native.read_bytes()), image_cap)

    # Guard the real filesystem destination, not just a pre-screen in the
    # script. Two independent CLI calls compete for the same new JSON.
    assert original.read_bytes() == original_bytes
    prev_names = set(workdir.iterdir())
    failures["occupied on valid input"] = [error(load_asset(engine, original, prior, FLAG),
                                                  "output_conflict", str(prior))]
    assert prior.read_bytes() == sentinel
    competed = workdir / "competing publication.scene.json"
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda p: load_asset(engine, p, competed, FLAG), (original, cap)))
    ok, = [r for r in results if r.returncode == 0]
    no, = [r for r in results if r.returncode != 0]
    good(ok)
    failures["other concurrent publication refused"] = [error(no, "output_conflict", str(competed))]
    winning_image = painted_png() if str(original) in ok.args else image_cap
    native_words(json.loads(competed.read_bytes()), winning_image)
    assert set(workdir.iterdir()) == prev_names | {competed}
    if os.name == "posix":
        hard = workdir / "existing hard-link.scene.json"
        alias = workdir / "existing symlink.scene.json"
        dangling = workdir / "existing dangling symlink.scene.json"
        missing = workdir / "dangling target absent.scene.json"
        os.link(original, hard)
        alias.symlink_to(original)
        dangling.symlink_to(missing)
        for link in (hard, alias, dangling):
            failures[link.stem] = [error(load_asset(engine, original, link, FLAG),
                                         "output_conflict", str(link))]
        assert original.read_bytes() == hard.read_bytes() == alias.read_bytes() == original_bytes
        assert alias.is_symlink() and dangling.is_symlink() and not missing.exists()

    # Render/backend refusals occur in the engine before any output is written
    # (including before GPU initialization). No hardware claim is made here.
    valid = work / "native after relocation" / "RGBA8.scene.json"
    prior_binary = b"old unrelated file, including for rejected backends"
    for label, args, suffix, code, field in (
        ("gpu", ("render","--backend","gpu"), ".png", "unsupported_double_sided_backend", "--backend"),
        ("trace", ("trace",), ".png", "unsupported_double_sided_backend", "geometry"),
        ("trace-progressive", ("trace-progressive",), ".png", "unsupported_progressive", "scene"),
        ("indexed", ("pack-indexed",), ".rzim", "indexed_pack_scope", "images"),
        ("ply-pieces", ("export-ply-pieces",), ".ply.zip", "unsupported_ply_pieces", "geometry"),
        *[(x,("export",),"."+x,"unsupported_double_sided_backend","--out") for x in ("ply","stl","obj","usda")],
    ):
        out = workdir / ("unsupported " + label + suffix)
        failures["backend "+label] = [error(run(engine,*args,"--scene",valid,"--out",out),code,field)]
        assert not out.exists()
        out.write_bytes(prior_binary)
        occupied_code, occupied_field = {
            "indexed": ("output_conflict", str(out)),
            "ply-pieces": ("output_conflict", "--out"),
        }.get(label, (code, field))
        failures["backend "+label].append(
            error(run(engine,*args,"--scene",valid,"--out",out),occupied_code,occupied_field))
        assert out.read_bytes() == prior_binary

    # A hand-written native input must not bypass the sided PNG constraints.
    for label, alter in (
        ("native mask without UV", lambda o: (o["base_color_texture"].update(alpha_cutoff=0.),
                                               o["geometry"].pop("uv"))),
        ("native MR role", lambda o: o.update(metallic_roughness_texture={"image":0})),
        ("native no normals", lambda o: o["geometry"].pop("normals")),
        ("native no bound PNG", lambda o: o.pop("base_color_texture")),
        ("native yaw wrapper", lambda o: o.update(geometry={"kind":"modified","source":o["geometry"],
                                      "modifiers":[{"kind":"rotate","degrees":[0,15,0]}]})),
    ):
        doc = authored_native(view="front", side=True)
        alter(doc["objects"][0])
        native = workdir / (label + ".scene.json")
        native.write_bytes(compact(doc))
        out = workdir / (label + ".png")
        failures[label] = [error(run(engine,"render","--scene",native,"--backend","cpu","--out",out),
                                 scoped,"objects[0]")]
        assert not out.exists()
    return {"typed_refusals": failures, "exact_gpu_or_trace_run": False, "mixed_scalar_preserved": True,
            "exact_texel_cap_preserved": 512 * 512, "source_and_prior_unchanged": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engine", type=Path, help="candidate binary; if omitted only the frozen red runs")
    a = parser.parse_args()
    base = a.baseline.resolve(strict=True)
    assert sha(base.read_bytes()) == FROZEN
    work = a.out.resolve()
    work.mkdir()
    report = frozen(base, work)
    if a.engine:
        engine = a.engine.resolve(strict=True)
        report["candidate_sha256"] = sha(engine.read_bytes())
        report["exact_profile"] = exact_candidate(engine, work, report)
        report["exact_legacy"] = legacy_controls(engine, base, work)
        report["guards"] = actual_guards(engine, work)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
