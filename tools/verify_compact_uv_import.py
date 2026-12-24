#!/usr/bin/env python3
"""Real native import witnesses for dense authored UV0, using independent GLBs."""
import argparse
import base64
import hashlib
import json
import math
import re
from pathlib import Path
import struct
import subprocess
import zlib

from reference_scene_png import inspect_png
from verify_stock_top_textured import Glb

if not __debug__:
    raise RuntimeError("run without Python optimization")

CAP = 2 * 1024 * 1024
DENSE = (192, 176)
ACTOR = "raised_mosaic"
TINY = struct.unpack("<f", b"\x01\0\0\0")[0]


def run(binary, *args):
    return subprocess.run([binary, *map(str, args)], capture_output=True, timeout=45)


def good(result):
    assert result.returncode == 0 and not result.stderr, (result.args, result.stderr.decode())
    doc = json.loads(result.stdout)
    assert doc["ok"] is True, doc
    return doc


def error(result, code, path):
    assert result.returncode != 0 and not result.stdout, (result.args, result.stdout, result.stderr)
    doc = json.loads(result.stderr)
    assert doc["ok"] is False and doc["error"]["code"] == code and doc["error"]["path"] == path, (result.args, doc)
    return doc["error"]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False), encoding="utf-8")


def chunk(tag, raw):
    return struct.pack(">I", len(raw)) + tag + raw + struct.pack(">I", zlib.crc32(tag + raw))


def texture_png(role):
    w, h = 21, 17
    rgba = role == "base"
    rows = bytearray()
    for y in range(h):
        rows.append(0)
        for x in range(w):
            if role == "base":
                rows.extend([(17 + 17*x + 7*y) % 256, (49 + 3*x + 19*y) % 256,
                             (127 + 11*x + 2*y) % 256, (27*x + 7*y) % 256])
            elif role == "mr":
                rows.extend([(13*x + 7*y) % 256, 116 + (x*5 + y*3) % 112, 33 + (x*7 + y*11) % 210])
            else:
                rows.extend([112 + (x*3 + y) % 42, 105 + (x*2 + y*5) % 51, 194 + (x + y*3) % 59])
    head = struct.pack(">IIBBBBB", w, h, 8, 6 if rgba else 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"sRGB", b"\0")
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def unit(v):
    size = math.sqrt(sum(x * x for x in v))
    return tuple(x / size for x in v)


def mosaic(nx, ny, *, relief=1.0):
    positions, normals, uv, tangents, indices = [], [], [], [], []
    for row in range(ny):
        for col in range(nx):
            s, t = col / (nx - 1), row / (ny - 1)
            x, y = 4.94 * s - 2.43, 3.17 * t - 1.59
            waves = (0.16 * math.sin(2.1*x) * math.cos(1.35*y),
                     0.083 * math.sin(3.2*(x+y)), 0.049 * math.cos(2.7*(x-y)))
            dx = (0.336 * math.cos(2.1*x) * math.cos(1.35*y)
                  + 0.2656 * math.cos(3.2*(x+y)) - 0.1323 * math.sin(2.7*(x-y)))
            dy = (-0.216 * math.sin(2.1*x) * math.sin(1.35*y)
                  + 0.2656 * math.cos(3.2*(x+y)) + 0.1323 * math.sin(2.7*(x-y)))
            positions.append((x, y, 0.4 + relief * sum(waves)))
            dx, dy = relief * dx, relief * dy
            normals.append(unit((-dx, -dy, 1.)))
            tangents.append(unit((1., -0., dx)) + (-1.,))
            uv.append((1.3125 * s - .09375 + .013 * math.cos(9.17*t),
                       1.171875 - 1.3125 * t + .009 * math.sin(10.73*s)))
            if row == col == 0:
                uv[-1] = (-0.0, TINY)
            if row != ny - 1 and col != nx - 1:
                a = row * nx + col
                b, c, d = a + 1, a + nx + 1, a + nx
                indices += [a, b, d, b, c, d] if (row + col) % 2 else [a, b, c, a, c, d]
    return {"POSITION": positions, "NORMAL": normals, "TEXCOORD_0": uv, "TANGENT": tangents, "indices": indices}


def f32_payload(rows):
    return b"".join(struct.pack("<" + "f" * len(row), *row) for row in rows)


def glb(path, geometry, *, texture=True, normals_map=False, keep_image_table=False):
    """Write one indexed primitive, standalone original PNGs, no external loader."""
    binary = bytearray()
    views, accessors = [], []

    def store(raw, target=None):
        binary.extend(bytes(-len(binary) % 4))
        view = {"buffer": 0, "byteOffset": len(binary), "byteLength": len(raw)}
        if target is not None:
            view["target"] = target
        views.append(view)
        binary.extend(raw)
        return len(views) - 1

    def accessor(raw, component, count, shape, target, *, bounds=None):
        item = {"bufferView": store(raw, target), "componentType": component, "count": count, "type": shape}
        if bounds is not None:
            item["min"], item["max"] = bounds
        accessors.append(item)
        return len(accessors) - 1

    positions = geometry["POSITION"]
    n = len(positions)
    attributes = {
        tag: accessor(f32_payload(geometry[tag]), 5126, n, shape, 34962,
                      bounds=([min(v) for v in zip(*positions)], [max(v) for v in zip(*positions)])
                      if tag == "POSITION" else None)
        for tag, shape in [("POSITION", "VEC3"), ("NORMAL", "VEC3"), ("TEXCOORD_0", "VEC2"), ("TANGENT", "VEC4")]
        if tag in ("POSITION", "NORMAL") or (texture and tag == "TEXCOORD_0") or (normals_map and tag == "TANGENT")
    }
    indices = geometry["indices"]
    assert max(indices) < 65535
    index = accessor(struct.pack("<" + "H" * len(indices), *indices), 5123, len(indices), "SCALAR", 34963)
    pbr = {"baseColorFactor": [0.6875, 0.5, 0.875, 0.625], "roughnessFactor": 0.55, "metallicFactor": .15625}
    material = {"pbrMetallicRoughness": pbr, "alphaMode": "OPAQUE"}
    document = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": ACTOR}], "meshes": [{"primitives": [
            {"attributes": attributes, "indices": index, "material": 0, "mode": 4}
        ]}], "accessors": accessors, "bufferViews": views, "materials": [material],
    }
    pngs = {}
    if texture or keep_image_table:
        roles = ["base", "mr"] + (["normal"] if normals_map else [])
        pngs = {role: texture_png(role) for role in roles}
        document["images"] = [{"bufferView": store(pngs[role]), "mimeType": "image/png"} for role in roles]
        document["samplers"] = [{"minFilter": 9728, "magFilter": 9728, "wrapS": 10497, "wrapT": 10497}]
        document["textures"] = [{"source": i, "sampler": 0} for i in range(len(roles))]
        if texture:
            pbr["baseColorTexture"], pbr["metallicRoughnessTexture"] = {"index": 0}, {"index": 1}
            if normals_map:
                material["normalTexture"] = {"index": 2, "scale": .5}
    binary.extend(bytes(-len(binary) % 4))
    document["buffers"] = [{"byteLength": len(binary)}]
    meta = json.dumps(document, separators=(",", ":"), allow_nan=False).encode()
    meta += b" " * (-len(meta) % 4)
    path.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, 28 + len(meta) + len(binary), len(meta), b"JSON")
                     + meta + struct.pack("<I4s", len(binary), b"BIN\0") + binary)
    return pngs


def import_asset(engine, source, out):
    return run(engine, "import", "--asset", source, "--out", out)


def actual_frozen_red(issued, folder, artifact):
    held, absent = folder / "preexisting.scene.json", folder / "must not appear.scene.json"
    sentinel = b"previous output remains byte exact on budget refusal\n"
    held.write_bytes(sentinel)
    before = artifact.read_bytes()
    codes = []
    for out in (held, absent):
        codes.append(error(import_asset(issued, artifact, out), "budget_exceeded", "$"))
        assert held.read_bytes() == sentinel and not absent.exists() and artifact.read_bytes() == before
    assert not list(folder.glob(".rozz-*.tmp"))
    return {"with_prior_and_absent": codes, "asset_bytes": len(before), "asset_sha256": digest(before)}


def b64(raw):
    return base64.b64encode(raw).decode("ascii")


def bits(values):
    return struct.pack("<" + "f" * len(values), *values)


def encoded_indices(values):
    assert max(values) < 65535
    return struct.pack("<" + "H" * len(values), *values)


def legacy_cases(issued, root):
    fixtures = {
        "small_projection": (9, 7, False, "mesh"),
        "all_roles": (16, 12, True, "mesh"),
        "packed_fits": (141, 127, False, "mesh_packed"),
        "compact_fits": (163, 156, False, "mesh_compact"),
    }
    out = {}
    for name, (nx, ny, with_normal, kind) in fixtures.items():
        authored = mosaic(nx, ny, relief=.25 if with_normal else 1.)
        source = root / f"{name} source.glb"
        native = root / f"{name} issued.scene.json"
        maps = glb(source, authored, normals_map=with_normal)
        receipt = good(import_asset(issued, source, native))["import"]
        assert (receipt["vertices"], receipt["triangles"]) == (nx * ny, 2 * (nx - 1) * (ny - 1))
        obj = json.loads(native.read_bytes())["objects"][0]
        assert obj["geometry"]["kind"] == kind, (name, obj["geometry"]["kind"], native.stat().st_size)
        assert native.stat().st_size <= CAP
        out[name] = dict(source=source, native=native, kind=kind, authored=authored, maps=maps, receipt=receipt)
    return out


def projection(geometry_only_bytes, old_role_bytes, authored):
    # Preserve the frozen Rust serializer's exact camera, factors, P/N/I,
    # image table and object field order. The only projected key/value is
    # uv_f32le and the explicit variant name, plus the old real role fields.
    template = geometry_only_bytes.rstrip(b"\n")
    binding = re.search(rb'"objects":\[\{(.*?),"id":', old_role_bytes)[1]
    old = json.loads(template)
    assert old["objects"][0]["geometry"]["kind"] == "mesh_compact" and old["images"]
    assert binding == b'"base_color_texture":{"image":0,"alpha_factor":0.625},"metallic_roughness_texture":{"image":1}'
    marker = b'"objects":[{'
    assert template.count(marker) == 1
    bound = template.replace(marker, marker + binding + b",", 1)
    assert bound.count(b'"kind":"mesh_compact"') == 1
    bound = bound.replace(b'"kind":"mesh_compact"', b'"kind":"mesh_compact_uv"', 1)
    fence = b'},"material":'
    assert bound.count(fence) == 1
    uv = b64(f32_payload(authored["TEXCOORD_0"]))
    expected = bound.replace(fence, b',"uv_f32le":"' + uv.encode() + b'"' + fence, 1)
    assert len(expected) < CAP
    assert b64(f32_payload(authored["POSITION"])) == old["objects"][0]["geometry"]["positions"]
    return expected


def explicit_compact(obj, authored):
    g = obj["geometry"]
    g.clear()
    g.update(kind="mesh_compact_uv", positions=b64(f32_payload(authored["POSITION"])),
             indices="u16le:" + b64(encoded_indices(authored["indices"])),
             normals=b64(f32_payload(authored["NORMAL"])),
             uv_f32le=b64(f32_payload(authored["TEXCOORD_0"])))


def native_words(doc, authored, maps):
    assert len(doc["objects"]) == 1
    obj = doc["objects"][0]
    assert obj["id"] == "import-raised_mosaic" and bits(obj["position"]) == bits([0., 0., 0.])
    g = obj["geometry"]
    assert set(g) == {"kind", "positions", "normals", "indices", "uv_f32le"}
    assert g["kind"] == "mesh_compact_uv"
    assert g["indices"] == "u16le:" + b64(encoded_indices(authored["indices"]))
    for label, attr in (("positions", "POSITION"), ("normals", "NORMAL"), ("uv_f32le", "TEXCOORD_0")):
        actual = base64.b64decode(g[label], validate=True)
        assert actual == f32_payload(authored[attr]), label
        assert g[label] == b64(actual), label
    assert bits(obj["material"]["base_color"]) == bits([.6875, .5, .875])
    assert bits([obj["material"]["roughness"], obj["material"]["metallic"]]) == bits([.55, .15625])
    assert obj["base_color_texture"] == {"image": 0, "alpha_factor": .625}
    assert obj["metallic_roughness_texture"] == {"image": 1}
    assert [base64.b64decode(v, validate=True) for v in doc["images"]] == list(maps.values())
    if "normal" in maps:
        normal = obj["normal_texture"]
        assert normal["image"] == 2 and bits([normal["scale"]]) == bits([.5])
        assert base64.b64decode(normal["tangents_f32le"], validate=True) == f32_payload(authored["TANGENT"])
    else:
        assert "normal_texture" not in obj


def glb_words(path, authored, maps):
    asset = Glb(path)
    doc = asset.doc
    assert len(doc["meshes"]) == 1 and len(doc["materials"]) == 1
    primitive, = doc["meshes"][0]["primitives"]
    assert primitive["mode"] == 4 and primitive["material"] == 0
    fields = {"POSITION": "VEC3", "NORMAL": "VEC3", "TEXCOORD_0": "VEC2"}
    if "normal" in maps:
        fields["TANGENT"] = "VEC4"
    attrs = primitive["attributes"]
    assert set(attrs) == set(fields), attrs
    actual = {}
    for key, shape in fields.items():
        _, _, raw = asset.accessor(attrs[key], shape, (5126,), len(authored[key]), 34962)
        assert raw == f32_payload(authored[key]), key
        actual[key] = digest(raw)
    indices = authored["indices"]
    _, row, raw = asset.accessor(primitive["indices"], "SCALAR", (5123, 5125), len(indices), 34963)
    assert [i for (i,) in row.iter_unpack(raw)] == indices
    actual["ordered_indices_words"] = digest(encoded_indices(indices))

    material, = doc["materials"]
    assert material.get("alphaMode", "OPAQUE") == "OPAQUE"
    pbr = material["pbrMetallicRoughness"]
    # OPAQUE exporter can encode the authored alpha factor as exactly 1
    # when it is semantically ignored; the native alpha bits were checked.
    assert bits(pbr["baseColorFactor"][:3]) == bits([.6875, .5, .875])
    assert bits([pbr["roughnessFactor"], pbr["metallicFactor"]]) == bits([.55, .15625])
    refs = {"base": pbr["baseColorTexture"], "mr": pbr["metallicRoughnessTexture"]}
    if "normal" in maps:
        refs["normal"] = material["normalTexture"]
        assert bits([refs["normal"]["scale"]]) == bits([.5])
    for role, binding in refs.items():
        assert binding.get("texCoord", 0) == 0
        tex = doc["textures"][binding["index"]]
        sampler = doc["samplers"][tex["sampler"]]
        assert sampler.get("minFilter") == sampler.get("magFilter") == 9728
        assert sampler.get("wrapS", 10497) == sampler.get("wrapT", 10497) == 10497
        image = doc["images"][tex["source"]]
        assert image["mimeType"] == "image/png" and "uri" not in image
        _, raw = asset.view(image["bufferView"])
        assert raw == maps[role], role
        actual[f"png_{role}"] = digest(raw)
    return actual


def render(engine, source, target, wh=(193, 149)):
    good(run(engine, "render", "--scene", source, "--backend", "cpu", "--width", wh[0], "--height", wh[1],
             "--out", target))
    info = inspect_png(target, *wh)
    assert info["nonuniform"], info
    return info


def dense_positive(engine, root, source, authored, maps, expected):
    input_bytes = source.read_bytes()
    out = root / "dense restored.scene.json"
    restored = good(import_asset(engine, source, out))["import"]
    triangles = len(authored["indices"]) // 3
    assert (restored["vertices"], restored["triangles"], restored["objects"]) == (DENSE[0] * DENSE[1], triangles, 1)
    actual = out.read_bytes()
    assert len(actual) <= CAP and actual.rstrip(b"\n") == expected
    assert actual in (expected, expected + b"\n") and source.read_bytes() == input_bytes
    native_words(json.loads(actual), authored, maps)
    png_before = root / "dense before relocation.png"
    info = render(engine, out, png_before)
    portable = root / "portable only"
    portable.mkdir()
    retired = root / "inputs moved aside"
    retired.mkdir()
    source.rename(retired / source.name)
    saved = portable / "only.scene.json"
    out.rename(saved)
    png_after = root / "dense after relocation.png"
    after = render(engine, saved, png_after)
    assert info == after and png_before.read_bytes() == png_after.read_bytes()
    exported = root / "dense relocated export.glb"
    good(run(engine, "export", "--scene", saved, "--out", exported))
    assets = glb_words(exported, authored, maps)
    assert set(portable.iterdir()) == {saved}
    assert (retired / source.name).read_bytes() == input_bytes
    return {"import": restored, "native_bytes": len(actual), "accessor_and_image_sha256": assets,
            "relocated_png_pixel_sha256": info["pixel_sha256"]}


def check_legacy_and_small(engine, issued, root, controls):
    measured = {}
    for name, case in controls.items():
        candidate = root / f"{name} candidate.scene.json"
        reply = good(import_asset(engine, case["source"], candidate))["import"]
        assert reply == case["receipt"] and candidate.read_bytes() == case["native"].read_bytes(), name
        measured[name] = {"kind": case["kind"], "native_bytes": candidate.stat().st_size,
                          "native_sha256": digest(candidate.read_bytes())}

    chosen = controls["all_roles"]
    old_scene = chosen["native"]
    new_scene = root / "all roles explicit compact uv.scene.json"
    exact = json.loads(old_scene.read_bytes())
    explicit_compact(exact["objects"][0], chosen["authored"])
    native_words(exact, chosen["authored"], chosen["maps"])
    write_json(new_scene, exact)
    old_png, new_png = root / "all roles frozen.png", root / "all roles compact uv.png"
    a, b = render(issued, old_scene, old_png), render(engine, new_scene, new_png)
    assert a == b and old_png.read_bytes() == new_png.read_bytes()
    # Each role really influences the pictured surface, not just its JSON.
    for role in ("base_color_texture", "normal_texture", "metallic_roughness_texture"):
        stripped = json.loads(old_scene.read_bytes())
        stripped["objects"][0].pop(role)
        old_neutral = root / f"old control without {role}.scene.json"
        write_json(old_neutral, stripped)
        info = render(issued, old_neutral, root / f"old control without {role}.png")
        assert info["pixel_sha256"] != a["pixel_sha256"], role
    a_glb, b_glb = root / "all roles frozen.glb", root / "all roles compact uv.glb"
    good(run(issued, "export", "--scene", old_scene, "--out", a_glb))
    good(run(engine, "export", "--scene", new_scene, "--out", b_glb))
    assert a_glb.read_bytes() == b_glb.read_bytes()
    measured["all_roles"]["explicit_packed_cpu_and_glb_exact"] = glb_words(b_glb, chosen["authored"], chosen["maps"])
    return measured


def scope_terrain(engine, root, folder):
    artifact = folder / "dense.glb"
    expected = (folder / "dense.projection.mesh_compact_uv.json").read_bytes()
    before = artifact.read_bytes()
    output = root / "independent terrain converted.scene.json"
    report = good(import_asset(engine, artifact, output))["import"]
    assert (report["vertices"], report["triangles"]) == (33124, 65522)
    actual = output.read_bytes()
    assert actual in (expected, expected + b"\n") and artifact.read_bytes() == before
    assert len(actual) <= CAP
    return {"actual_matches_frozen_byte_projection": True, "bytes": len(actual), "sha256": digest(expected)}

def malformed_and_over_limit(engine, issued, root):
    rejects = root / "typed refusals"
    rejects.mkdir()
    tiny = root / "all roles explicit compact uv.scene.json"
    initial = tiny.read_bytes()
    # VALID as a Base64 encoding but canonical padding only has zero unused
    # bits. Build a deliberately different encoding of the same raw bytes.
    source = json.loads(initial)
    uv = base64.b64decode(source["objects"][0]["geometry"]["uv_f32le"], validate=True)
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
    fewer = b64(uv[:-8])
    assert fewer.endswith("==")
    low = alphabet.index(fewer[-3])
    assert low % 16 == 0
    noncanonical = fewer[:-3] + alphabet[low + 1] + "=="
    assert base64.b64decode(noncanonical, validate=True) == uv[:-8]

    bad = [
        ("missing field", None, "invalid_json", "$"),
        ("null is not packed UV", "null", "invalid_json", "$"),
        ("numeric rows forbidden in explicit field", [[0.0, 0.0]], "invalid_json", "$"),
        ("empty packed input", "", "invalid_json", "$"),
        ("declared but wrong encoding prefix", "f32le:" + b64(uv), "invalid_json", "$"),
        ("bad Base64 alphabet", "!" + b64(uv)[1:], "invalid_json", "$"),
        ("bad Base64 padding", fewer[:-1], "invalid_json", "$"),
        ("noncanonical Base64 pad bits", noncanonical, "invalid_json", "$"),
        ("decoded bytes not a pair", b64(uv[:-1]), "invalid_json", "$"),
        ("valid packed rows fewer than positions", fewer, "invalid_mesh", "objects[0].geometry.uv"),
        ("valid packed rows more than positions", b64(uv + uv[:8]), "invalid_mesh", "objects[0].geometry.uv"),
    ]
    for label, word in (("positive infinity", 0x7f800000), ("negative infinity", 0xff800000), ("NaN", 0x7fc00001)):
        bad.append((label, b64(uv[:4] + struct.pack("<I", word) + uv[8:]), "invalid_json", "$"))
    prior, absent = rejects / "existing GLB.glb", rejects / "must not appear.glb"
    sentinel = b"existing output that an invalid packed UV project must not replace"
    prior.write_bytes(sentinel)
    outcomes = {}
    case = rejects / "bad.scene.json"
    for label, malformed, code, path in bad:
        doc = json.loads(initial)
        obj = doc["objects"][0]
        if code == "invalid_mesh":
            # Use a valid unbound control so role eligibility does not
            # intentionally reject missing/extra UV rows before geometry does.
            for role in ("base_color_texture", "normal_texture", "metallic_roughness_texture"):
                obj.pop(role)
        g = obj["geometry"]
        if malformed is None:
            del g["uv_f32le"]
        elif malformed == "null":
            g["uv_f32le"] = None
        else:
            g["uv_f32le"] = malformed
        write_json(case, doc)
        bytes_before = case.read_bytes()
        for out in (prior, absent):
            outcomes[label] = error(run(engine, "export", "--scene", case, "--out", out), code, path)
            assert prior.read_bytes() == sentinel and not absent.exists()
            assert case.read_bytes() == bytes_before and tiny.read_bytes() == initial
            assert set(rejects.iterdir()) == {prior, case}

    # Another real smooth raised sheet, not extra metadata or unreferenced
    # pixels. The three compact geometry fields alone already exceed 2 MiB.
    over_geometry = mosaic(205, 187)
    count = len(over_geometry["POSITION"])
    tr = len(over_geometry["indices"]) // 3
    minimum = sum(4 * ((n + 2) // 3) for n in (12*count, 12*count, 8*count, 6*tr))
    assert minimum > CAP
    large = rejects / "larger substantive surface.glb"
    control = rejects / "same larger structure without UV.glb"
    glb(large, over_geometry)
    glb(control, over_geometry, texture=False)
    control_output = rejects / "coordinate-only larger accepted.scene.json"
    shape = good(import_asset(issued, control, control_output))["import"]
    assert (shape["vertices"], shape["triangles"]) == (count, tr)
    original = large.read_bytes()
    held, unwritten = rejects / "previous native.scene.json", rejects / "overlimit absent.scene.json"
    held.write_bytes(sentinel)
    for out in (held, unwritten):
        outcomes["substantive surface still over compact cap"] = error(
            import_asset(engine, large, out), "budget_exceeded", "$")
        assert held.read_bytes() == sentinel and not unwritten.exists() and large.read_bytes() == original
    assert not list(rejects.glob(".rozz-*.tmp"))
    return {"codes": outcomes, "larger_valid_source_bytes": len(original), "packed_minimum_bytes": minimum}


def append_keeps_preexisting(engine, root, controls, expected):
    base = controls["small_projection"]["native"]
    existing = base.read_bytes()
    dense = root / "inputs moved aside" / "dense raised authored mosaic.glb"
    output = root / "existing authored mesh plus new dense patch.scene.json"
    receipt = good(run(engine, "import", "--scene", base, "--asset", dense, "--out", output))["import"]
    assert (receipt["objects"], receipt["vertices"]) == (1, DENSE[0] * DENSE[1])
    before, got = json.loads(existing), json.loads(output.read_bytes())
    original, appended = got["objects"]
    assert original == before["objects"][0] and original["geometry"]["kind"] == "mesh"
    assert got["camera"] == before["camera"] and got["light"] == before["light"]
    assert got["images"][:len(before["images"])] == before["images"]
    assert appended["id"] == "import-raised_mosaic-2"
    assert appended["geometry"] == json.loads(expected)["objects"][0]["geometry"]
    assert output.stat().st_size <= CAP and base.read_bytes() == existing
    return {"old_kind": original["geometry"]["kind"], "appended_kind": appended["geometry"]["kind"],
            "native_output_bytes": output.stat().st_size}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True, help="candidate engine, or frozen R111 for red")
    parser.add_argument("--issued", type=Path, required=True, help="frozen R111")
    parser.add_argument("--work", type=Path, required=True, help="new directory for generated witnesses")
    parser.add_argument("--frozen-red", action="store_true", help="run the actual old rejection witnesses only")
    parser.add_argument("--scope-proof-dir", type=Path, help="optional independent dense terrain and frozen projection")
    args = parser.parse_args()
    args.work.mkdir()
    engine, issued, root = args.engine.resolve(), args.issued.resolve(), args.work.resolve()
    authored = mosaic(*DENSE)
    input_glb = root / "dense raised authored mosaic.glb"
    maps = glb(input_glb, authored)
    control, native = root / "same full geometry without UV.glb", root / "geometry control.scene.json"
    glb(control, authored, texture=False, keep_image_table=True)
    report = good(import_asset(issued, control, native))["import"]
    triangles = len(authored["indices"]) // 3
    assert (report["vertices"], report["triangles"]) == (DENSE[0] * DENSE[1], triangles)
    assert native.stat().st_size <= CAP
    proof = {"geometry_only_import_succeeds": report, "geometry_only_native_bytes": native.stat().st_size,
             "old": actual_frozen_red(issued, root, input_glb)}
    controls = legacy_cases(issued, root)
    expected = projection(native.read_bytes(), controls["small_projection"]["native"].read_bytes(), authored)
    proof["old_legacy_kinds"] = {name: case["kind"] for name, case in controls.items()}
    proof["independent_same_view_native_projection"] = {"bytes": len(expected), "sha256": digest(expected)}
    if not args.frozen_red:
        proof["new"] = dense_positive(engine, root, input_glb, authored, maps, expected)
        proof["legacy_unchanged"] = check_legacy_and_small(engine, issued, root, controls)
        proof["fail_closed"] = malformed_and_over_limit(engine, issued, root)
        proof["append"] = append_keeps_preexisting(engine, root, controls, expected)
        if args.scope_proof_dir:
            proof["separate_scope_terrain"] = scope_terrain(engine, root, args.scope_proof_dir.resolve())
    print(json.dumps(proof, sort_keys=True))


if __name__ == "__main__":
    main()
