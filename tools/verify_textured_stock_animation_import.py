#!/usr/bin/env python3
"""Exercise explicit painted stock Walk/Run restore with actual engine binaries.

A pinned R108 engine supplies the old exporter. This oracle compares the
restored project and complete re-exports, not a general glTF decoder.
Native CPU raster and f32 depth are exercised separately in Rust.
"""

import argparse
import base64
from copy import deepcopy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import struct
import zlib

from verify_stock_animation_import import (
    ACTOR, DURATION, JOINTS, KEYS, LOWEST, TRACKS, actor_of, add, analyze, bits,
    canonical_json, checked, decoded, digest, export, f32, invoke, maximum_pose_delta,
    pose_world, refusal, rewrite_glb, rotate,
)
from verify_stock_top_textured import CHART, FORMATS, PROFILE, SLOTS, Glb, read_reference, verify


FLAG = "--stock-top-textured"
ROOT = Path(__file__).resolve().parents[1]
ASSET_LIMIT = 1_245_556
PNG_LIMIT = 272 * 1024


def chunk(kind, raw):
    return struct.pack(">I", len(raw)) + kind + raw + struct.pack(">I", zlib.crc32(kind + raw))


def atlas(edge, channels, *, level=6, tint_seed=0, alpha=255, size=None):
    rows = bytearray()
    for y in range(edge):
        rows.append(0)
        for x in range(edge):
            rows.extend(((31 + 17 * x + 3 * y + tint_seed) % 256,
                         (79 + 5 * x + 13 * y + tint_seed * 3) % 256,
                         (101 + 7 * x + 11 * y + tint_seed * 5) % 256))
            if channels == 4:
                rows.append(alpha if x == 0 and y == 0 else 255)
    header = struct.pack(">IIBBBBB", edge, edge, 8, 2 if channels == 3 else 6, 0, 0, 0)
    head = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"sRGB", b"\0")
    tail = chunk(b"IEND", b"")
    if size is None:
        return head + chunk(b"IDAT", zlib.compress(rows, level)) + tail
    # Legal stored DEFLATE blocks and contiguous nonempty IDATs reach the
    # precise endpoint without ancillary junk or data after the zlib stream.
    extra = size - len(head) - len(tail) - len(rows) - 6  # zlib header + checksum
    num_idat = (3 * extra) % 5 or 5
    num_block, remainder = divmod(extra - num_idat * 12, 5)
    assert not remainder and 0 < num_block <= len(rows)
    stream = bytearray(b"\x78\x01")
    for i in range(num_block):
        part = rows[i * len(rows) // num_block:(i + 1) * len(rows) // num_block]
        assert 0 < len(part) <= 65535
        stream.extend(struct.pack("<BHH", int(i + 1 == num_block), len(part), 65535 ^ len(part)))
        stream.extend(part)
    stream.extend(struct.pack(">I", zlib.adler32(rows)))
    assert zlib.decompress(stream) == rows
    result = head + b"".join(chunk(b"IDAT", stream[i * len(stream) // num_idat:(i + 1) * len(stream) // num_idat])
                              for i in range(num_idat)) + tail
    assert len(result) == size
    return result


def restore(binary, source, out, *, textured=True):
    return invoke(binary, "import-stock-animation", "--asset", source, "--out", out,
                  *((FLAG,) if textured else ()))


@dataclass
class Fixture:
    root: Path
    clip: str
    edge: int
    source: Path
    doc: dict
    png: bytes
    glb: bytes
    proof: dict


def garment_motion(glb, clip, assets):
    # Evaluate a small independent CPU skin sample from ordered GLB accessor
    # bytes. All aliases are checked in every pose, separate from the renderer.
    doc = glb.doc
    nodes = doc["nodes"]
    assert len(nodes) == JOINTS + 1
    assert doc["scenes"] == [{"nodes": [0, 1]}]
    parents = {child: i for i, node in enumerate(nodes[1:], 1) for child in node.get("children", [])}
    assert set(parents) == set(range(2, JOINTS + 1))
    inverse_binds, _ = decoded(glb, doc["skins"][0]["inverseBindMatrices"], "MAT4", 5126, JOINTS)
    attrs = doc["meshes"][0]["primitives"][1]["attributes"]
    positions, _ = decoded(glb, attrs["POSITION"], "VEC3", 5126, 1158, 34962)
    joints_id = attrs["JOINTS_0"]
    joints_spec = doc["accessors"][joints_id]
    joints, _ = decoded(glb, joints_id, "VEC4", joints_spec["componentType"], 1158, 34962)
    weights, _ = decoded(glb, attrs["WEIGHTS_0"], "VEC4", 5126, 1158, 34962)
    clip_obj = doc["animations"][0]
    samplers = clip_obj["samplers"]
    count = KEYS[clip]
    time_id = samplers[0]["input"]
    rows, _ = decoded(glb, time_id, "SCALAR", 5126, count)
    times = [r[0] for r in rows]
    length = f32(DURATION[clip])
    assert bits(times) == bits([f32(length * f32(i / (count - 1))) for i in range(count - 1)] + [length])
    tracks = {}
    assert len(clip_obj["channels"]) == len(samplers) == len(TRACKS) == 14
    for i, (channel, sampler, (node, path)) in enumerate(zip(clip_obj["channels"], samplers, TRACKS, strict=True)):
        assert channel == {"sampler": i, "target": {"node": node, "path": path}}
        assert sampler["input"] == time_id and sampler["interpolation"] == "LINEAR"
        tracks[(node, path)], _ = decoded(glb, sampler["output"],
                                         "VEC3" if path == "translation" else "VEC4", 5126, count)
    _, _, _, mapping, _ = read_reference(assets)

    def skin(i, world):
        result = [0., 0., 0.]
        for joint, weight in zip(joints[i], weights[i], strict=True):
            if weight:
                t, q = world[joint + 1]
                for n, value in enumerate(add(t, rotate(q, add(positions[i], inverse_binds[joint][12:15])))):
                    result[n] += weight * value
        assert all(math.isfinite(x) for x in result)
        return tuple(result)

    samples = [0, count // 4, count // 2, count - 1]
    measured = []
    for key in samples:
        world = pose_world(nodes, parents, tracks, key, [0.] * 3)
        for alias in range(1118, 1158):
            assert skin(alias, world) == skin(mapping[alias], world)
        measured.append([skin(i, world) for i in range(0, 1158, 17)])
    assert maximum_pose_delta(measured[0], measured[1]) > 0.02
    assert maximum_pose_delta(measured[0], measured[2]) > 0.002, (clip, maximum_pose_delta(measured[0], measured[2]))
    assert maximum_pose_delta(measured[0], measured[-1]) < 1e-5
    return {"garment_skin_points_per_key": len(measured[0]), "positional_seam_pairs_per_key": 40,
            "sampled_keys": samples}


def attach(issued, seed, png_path, out):
    return checked(invoke(issued, "stock-top-texture", "--scene", seed, "--png", png_path, "--out", out))


def fixtures(issued, root, assets):
    template = checked(invoke(issued, "inspect", "--preset", "human"))["scene"]
    template["objects"] = [actor_of(template)]
    variants = [
        # Both clip branches for each admitted dimension, distinct tints and
        # opaque RGB/RGBA. The large files exercise the explicit >1 MiB GLB route.
        (64, "walk", 3, 6, [0.125, 0.875, 0.375]),
        (64, "run", 4, 6, [-0.0, LOWEST, 0.75]),
        (128, "walk", 4, 6, [0.625, 0.125, 0.875]),
        (128, "run", 3, 6, [0.75, 0.5, 0.25]),
        (256, "walk", 4, 0, [0.25, 0.875, 0.5]),
        (256, "run", 4, 0, [1.0, 0.375, 0.625]),
    ]
    made = {}
    for trial, (edge, clip, channels, level, tint) in enumerate(variants):
        name = f"{edge}-{clip}"
        folder = root / f"{name} issued source"
        folder.mkdir()
        actor_doc = deepcopy(template)
        actor = actor_of(actor_doc)
        actor["material"] = {"base_color": [0.125 * (trial + 1), 0.375, 0.625],
                             "roughness": 0.625, "metallic": 0.125}
        if name == "64-run":
            actor["position"] = [-0.0, 0.0, -0.0]
            actor["material"] = {"base_color": [1.0, -0.0, LOWEST], "roughness": 0.04, "metallic": -0.0}
        if name == "128-run":  # GLB contains neither these view choices nor the old timeline.
            actor_doc["camera"]["eye"] = [3., 1.25, 2.75]
            actor_doc["light"]["intensity"] = 1.25

        bare_seed = folder / "bare.scene.json"
        bare_glb = folder / "bare.glb"
        canonical_json(bare_seed, actor_doc)
        export(issued, bare_glb, clip, "--scene", bare_seed)
        bare, _, body = analyze(bare_glb, clip, actor)
        assert not bare.doc.get("images") and body["tracks"] == 14
        actor_doc["stock_athletic_top"] = {"actor": ACTOR, "profile": PROFILE, "base_color": tint}
        seed = folder / "stock seed.scene.json"
        png_path = folder / "independent atlas.png"
        project = folder / "painted.scene.json"
        control_glb = folder / "unpainted.glb"
        source = folder / "canonical issued.glb"
        canonical_json(seed, actor_doc)
        png = atlas(edge, channels, level=level, tint_seed=trial * 29,
                    size=PNG_LIMIT if name == "256-walk" else None)
        png_path.write_bytes(png)
        attach(issued, seed, png_path, project)
        export(issued, control_glb, clip, "--scene", bare_seed, "--stock-athletic-top")
        old_report = export(issued, source, clip, "--scene", project, FLAG)
        proof = verify(control_glb, source, project, assets)
        assert (proof["clip"], proof["keys"], proof["atlas"], proof["png_channels"], proof["png_sha256"]) == (
            clip, KEYS[clip], [edge, edge], channels, digest(png)
        ), proof
        assert old_report["garment"]["texture"]["embedded_bytes"] == len(png)
        glb = Glb(source)
        animated_body = glb.doc["meshes"][0]["primitives"][0]
        bare_body = bare.doc["meshes"][0]["primitives"][0]
        for field in ("POSITION", "NORMAL", "JOINTS_0", "WEIGHTS_0"):
            assert glb.accessor(animated_body["attributes"][field], target=34962)[2] == bare.accessor(
                bare_body["attributes"][field], target=34962)[2], field
        assert glb.accessor(animated_body["indices"], target=34963)[2] == bare.accessor(
            bare_body["indices"], target=34963)[2]
        proof.update(garment_motion(glb, clip, assets))
        payload = source.read_bytes()
        assert len(payload) <= ASSET_LIMIT
        if edge == 256:
            assert 256 * 1024 < len(png) <= PNG_LIMIT, len(png)
            assert len(payload) > 1024 * 1024, len(payload)
        made[name] = Fixture(folder, clip, edge, source, json.loads(project.read_bytes()), png, payload, proof)
    return template, made


def assert_receipt(receipt, case, out):
    assert set(receipt) == {"ok", "command", "actor", "scope", "clip", "joints", "key_count",
                            "matches_stock_60_profile", "sampled_tracks_saved", "out", "output_bytes",
                            "garment"}, receipt
    assert receipt["command"] == "import-stock-animation" and receipt["scope"] == "canonical_stock_human_textured_top"
    assert receipt["actor"] == ACTOR and receipt["clip"] == case.clip.title()
    assert receipt["joints"] == JOINTS and receipt["key_count"] == KEYS[case.clip]
    assert receipt["matches_stock_60_profile"] is True and receipt["sampled_tracks_saved"] is False
    assert receipt["out"] == str(out) and receipt["output_bytes"] == out.stat().st_size
    assert receipt["garment"] == {
        "profile": PROFILE, "vertices": 1158, "triangles": 2060, "alpha_mode": "OPAQUE",
        "texture": {"chart": CHART, "width": case.edge, "height": case.edge, "embedded_bytes": len(case.png)},
    }, receipt


def positive(engine, issued, root, template, cases):
    for name, case in cases.items():
        out = root / f"{name} restored.scene.json"
        if name == "128-walk":
            receipt = checked(invoke(engine, "import-stock-animation", FLAG, "--out", out, "--asset", case.source))
        elif name == "128-run":
            receipt = checked(invoke(engine, "import-stock-animation", "--asset", case.source, FLAG, "--out", out))
        else:
            receipt = checked(restore(engine, case.source, out))
        assert_receipt(receipt, case, out)
        # Default bare route must not reinterpret a painted GLB as a bare actor.
        forbidden = root / f"{name} bare route must not publish.scene.json"
        code = "input_too_large" if len(case.glb) > 1024 * 1024 else "unsupported_stock_animation"
        refusal(restore(engine, case.source, forbidden, textured=False), code, "--asset")
        assert not forbidden.exists()

        current = json.loads(out.read_bytes())
        assert len(current["objects"]) == 1 and not current.get("images")
        expected, actual = actor_of(case.doc), actor_of(current)
        assert actual["geometry"] == expected["geometry"] and actual["geometry"]["kind"] == "human"
        assert bits(actual["position"]) == bits([0.0] * 3)
        assert bits(actual["material"]["base_color"]) == bits(expected["material"]["base_color"])
        for field in ("roughness", "metallic"):
            assert bits([actual["material"][field]]) == bits([expected["material"][field]])
        assert not any(actual.get(key) for key in ("base_color_texture", "normal_texture", "metallic_roughness_texture"))
        assert current["camera"] == template["camera"] and current["light"] == template["light"]
        assert not set(current) & {"animations", "timeline", "clip", "fps"}
        expected_top, actual_top = case.doc["stock_athletic_top"], current["stock_athletic_top"]
        assert set(actual_top) == {"actor", "profile", "base_color", "texture"}
        assert actual_top["actor"] == ACTOR and actual_top["profile"] == PROFILE
        assert bits(actual_top["base_color"]) == bits(expected_top["base_color"])
        assert set(actual_top["texture"]) == {"chart", "png"} and actual_top["texture"]["chart"] == CHART
        assert base64.b64decode(actual_top["texture"]["png"], validate=True) == case.png

        portable = root / f"{name} portable without inputs"
        portable.mkdir()
        saved = portable / "only restored.scene.json"
        out.rename(saved)
        assert case.source.read_bytes() == case.glb
        assert (case.root / "independent atlas.png").read_bytes() == case.png
        # Delete every input: even a hidden path/provenance dependency cannot
        # make these standalone re-exports succeed after relocation.
        shutil.rmtree(case.root)
        for label, exporter in (("candidate", engine), ("frozen", issued)):
            replayed = root / f"{name} {label} reexport.glb"
            export(exporter, replayed, case.clip, "--scene", saved, FLAG)
            assert replayed.read_bytes() == case.glb, (name, label)
        assert set(portable.iterdir()) == {saved}
        case.proof["relocated_reexport_exact_on_old_and_new"] = True


def replace_once(blob, old, new):
    assert blob.count(old) == 1, old
    return blob.replace(old, new)


def patch_meta(source, old, new):
    # For exact-mismatch examples, preserve every unrelated metadata byte
    # rather than normalizing the source JSON in Python before comparing.
    raw = source.read_bytes()
    end = 20 + struct.unpack_from("<I", raw, 12)[0]
    meta = replace_once(raw[20:end].rstrip(b" "), old, new)
    meta += b" " * (-len(meta) % 4)
    return (struct.pack("<4sIII4s", b"glTF", 2, 20 + len(meta) + len(raw) - end, len(meta), b"JSON")
            + meta + raw[end:])


def replace_png(glb, png):
    doc = deepcopy(glb.doc)
    view = doc["bufferViews"][doc["images"][0]["bufferView"]]
    data = bytes(glb.bin[:view["byteOffset"]]) + png
    data += bytes(-len(data) % 4)
    doc["buffers"][0]["byteLength"] = len(data)
    view["byteLength"] = len(png)
    return rewrite_glb(glb.path, doc, binary=data)


def patch_accessor(glb, index, row, change):
    spec = glb.doc["accessors"][index]
    view = glb.doc["bufferViews"][spec["bufferView"]]
    layout = struct.Struct("<" + FORMATS[spec["componentType"]] * SLOTS[spec["type"]])
    assert 0 <= row < spec["count"]
    raw = bytearray(glb.path.read_bytes())
    at = (28 + struct.unpack_from("<I", raw, 12)[0] + view.get("byteOffset", 0) +
          spec.get("byteOffset", 0) + row * view.get("byteStride", layout.size))
    before = bytes(raw[at:at + layout.size])
    replacement = layout.pack(*change(list(layout.unpack(before))))
    assert before != replacement
    raw[at:at + layout.size] = replacement
    return bytes(raw)


def negatives(issued, engine, root, inputs):
    room = root / "typed refusals"
    room.mkdir()
    case = inputs["64-walk"]
    source, raw = case.source, case.glb
    small = Glb(source)
    large_walk = inputs["256-walk"]
    large_run = Glb(inputs["256-run"].source)
    doc = small.doc
    top = doc["meshes"][0]["primitives"][1]
    attrs = top["attributes"]
    unsupported = "unsupported_stock_animation"
    malformed = "invalid_stock_glb"
    png_path = "stock_athletic_top.texture.png"
    prior = room / "prior.scene.json"
    absent = room / "must not appear.scene.json"
    prior_bytes = b"existing output must not be changed\n"
    prior.write_bytes(prior_bytes)

    def toggle_first(values):
        values[0] += 0.0009765625
        return values

    def flip_normal(values):
        axis = max(range(3), key=lambda k: abs(values[k]))
        values[axis] = -values[axis]
        return values

    def changed_triangle(values):
        return [(values[0] + 1) % 1158]

    clip = doc["animations"][0]
    rotate_output = clip["samplers"][1]["output"]
    skin_accessor = doc["skins"][0]["inverseBindMatrices"]
    view_index = doc["images"][0]["bufferView"]
    view = doc["bufferViews"][view_index]
    image_group = f'"images":[{{"bufferView":{view_index},"mimeType":"image/png"}}]'.encode()
    assert view_index == len(doc["bufferViews"]) - 1
    assert (view["byteOffset"] + view["byteLength"]) % 4 and raw[-1] == 0
    cases = [
        ("ordered top position", patch_accessor(small, attrs["POSITION"], 47, toggle_first), unsupported),
        ("unit top normal", patch_accessor(small, attrs["NORMAL"], 47, flip_normal), unsupported),
        ("top UV seam", patch_accessor(small, attrs["TEXCOORD_0"], 1118, toggle_first), unsupported),
        ("ordered top indices", patch_accessor(small, top["indices"], 4, changed_triangle), unsupported),
        ("exact inverse bind", patch_accessor(small, skin_accessor, 27, toggle_first), unsupported),
        ("finite rotation key sign", patch_accessor(small, rotate_output, 21, lambda v: [-x for x in v]), unsupported),
        ("finite time key", patch_accessor(small, clip["samplers"][0]["input"], 14, toggle_first), unsupported),
        ("top alpha mode", patch_meta(source, b'"alphaMode":"OPAQUE"', b'"alphaMode":"MASK"'), unsupported),
        ("linear mag sampler", patch_meta(source, b'"magFilter":9728', b'"magFilter":9729'), unsupported),
        ("clamped repeat sampler", patch_meta(source, b'"wrapS":10497', b'"wrapS":33071'), unsupported),
        ("top texture shifted UV set", patch_meta(source, b'"texCoord":0', b'"texCoord":1'), unsupported),
        ("label spoof leaves Walk tracks", patch_meta(source, b'"name":"Walk"', b'"name":"Run"'), unsupported),
        ("external image path", patch_meta(source, image_group, image_group[:-2] + b',"uri":"not-local.png"}]'), unsupported),
        ("external BIN path", patch_meta(source, b'"buffers":[{', b'"buffers":[{"uri":"not-local.bin",'), unsupported),
        ("wrong PNG MIME", patch_meta(source, b'"mimeType":"image/png"', b'"mimeType":"image/jpeg"'), unsupported),
        ("padding is checked", raw[:-1] + b"\x01", unsupported),
        ("truncated BIN", raw[:-1], malformed),
        ("past JSON cap", rewrite_glb(source, json_length=64 * 1024 + 4), malformed),
        ("past bounded GLB", raw + bytes(ASSET_LIMIT + 1 - len(raw)), "input_too_large"),
        ("wrong PNG dimensions", replace_png(small, atlas(96, 3)), "unsupported_stock_top_texture"),
        ("nonopaque decoded texel", replace_png(small, atlas(64, 4, alpha=254)), "unsupported_stock_top_texture"),
        ("bad PNG chunk CRC", replace_png(small, case.png[:-1] + bytes([case.png[-1] ^ 1])), "invalid_stock_top_texture"),
        ("valid PNG one byte over PNG cap", replace_png(large_run, atlas(256, 4, size=PNG_LIMIT + 1)), "texture_budget"),
    ]
    exact_bound = rewrite_glb(large_walk.source, json_length=64 * 1024)
    assert len(exact_bound) == ASSET_LIMIT
    cases.append(("at whole GLB bound not canonical", exact_bound, unsupported))
    for label, slot, code in (("bad PNG view index", view_index + 1, malformed),
                              ("nonfinal PNG view", view_index - 1, unsupported)):
        wrong = deepcopy(doc)
        wrong["images"][0]["bufferView"] = slot
        cases.append((label, rewrite_glb(source, wrong), code))
    wrong = deepcopy(doc)
    wrong["bufferViews"][view_index]["byteOffset"] += 1
    cases.append(("invalid BIN view alignment", rewrite_glb(source, wrong), malformed))
    wrong = deepcopy(doc)
    wrong["bufferViews"][view_index]["byteLength"] += 8
    cases.append(("invalid BIN view extent", rewrite_glb(source, wrong), malformed))
    wrong = deepcopy(doc)
    new_root = len(wrong["nodes"])
    wrong["nodes"].append({"children": [1], "translation": [0.125, -0.0, 0.25]})
    wrong["scenes"][0]["nodes"] = [0, new_root]
    wrong["skins"][0]["skeleton"] = new_root
    cases.append(("nonzero stock actor placement", rewrite_glb(source, wrong), unsupported))

    outcomes = {}
    mutating = room / "mutating.glb"
    for label, changed, code in cases:
        assert changed != raw
        mutating.write_bytes(changed)
        expected_path = png_path if code in (
            "unsupported_stock_top_texture", "invalid_stock_top_texture", "texture_budget",
        ) else "--asset"
        outcomes[label] = refusal(restore(engine, mutating, absent), code, expected_path)["code"]
        assert mutating.read_bytes() == changed and source.read_bytes() == raw
        assert prior.read_bytes() == prior_bytes and not absent.exists()
        assert set(room.iterdir()) == {prior, mutating}

    # Real untextured stock and bare archetypes must not silently enter the
    # opt-in cloth route. Normal animated and static import remain separate.
    for flavor in ("bare", "unpainted"):
        path = case.root / f"{flavor}.glb"
        outcomes[flavor] = refusal(restore(engine, path, absent), unsupported, "--asset")["code"]
    before, after = [refusal(invoke(binary, "import", "--asset", source, "--out", absent),
                              "unsupported_glb") for binary in (issued, engine)]
    assert before == after and not absent.exists()
    static = room / "ordinary.glb"
    checked(invoke(issued, "export", "--preset", "studio", "--out", static))
    outputs = []
    for label, binary in (("issued", issued), ("candidate", engine)):
        out = room / f"{label} unchanged static.scene.json"
        checked(invoke(binary, "import", "--asset", static, "--out", out))
        outputs.append(out.read_bytes())
    assert outputs[0] == outputs[1]
    assert refusal(restore(engine, static, absent), unsupported, "--asset")["code"] == unsupported

    symlink = room / "occupied symlink.scene.json"
    hardlink = room / "occupied hardlink.scene.json"
    symlink.symlink_to(source)
    hardlink.hardlink_to(prior)
    for dest in (prior, symlink, hardlink):
        outcomes[dest.name] = refusal(restore(engine, source, dest), "output_conflict")["code"]
        assert prior.read_bytes() == prior_bytes and hardlink.read_bytes() == prior_bytes
        assert symlink.is_symlink() and symlink.readlink() == source and source.read_bytes() == raw
    false_source = room / "linked input.glb"
    false_source.symlink_to(source)
    outcomes["nonregular source"] = refusal(restore(engine, false_source, absent), "input_file_type", "--asset")["code"]
    wrong_suffix = room / "not explicitly scene.json.tmp"
    outcomes["wrong output suffix"] = refusal(restore(engine, source, wrong_suffix), "usage", "--out")["code"]
    duplicate = invoke(engine, "import-stock-animation", FLAG, "--asset", source, "--out", absent, FLAG)
    outcomes["duplicate profile flag"] = refusal(duplicate, "usage", "import-stock-animation")["code"]
    assert not absent.exists() and not wrong_suffix.exists()
    assert source.read_bytes() == raw and prior.read_bytes() == prior_bytes
    return outcomes

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True, help="engine with the import change")
    parser.add_argument("--issued", type=Path, required=True, help="pinned R108 engine for fixture export")
    parser.add_argument("--work", type=Path, required=True, help="new directory for generated witnesses")
    parser.add_argument("--assets", type=Path, default=ROOT / "assets", help="frozen stock RZV/RZU assets")
    parser.add_argument("--fixtures-only", action="store_true", help="verify the frozen exporter oracle before import")
    args = parser.parse_args()
    args.work.mkdir()
    issued, root = args.issued.resolve(), args.work.resolve()
    template, inputs = fixtures(issued, root, args.assets.resolve())
    report = {"ok": True, "fixtures_only": args.fixtures_only,
              "cases": {name: case.proof for name, case in inputs.items()}}
    if not args.fixtures_only:
        engine = args.engine.resolve()
        report["typed_refusals"] = negatives(issued, engine, root, inputs)
        positive(engine, issued, root, template, inputs)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
