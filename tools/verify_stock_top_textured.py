#!/usr/bin/env python3
"""Independent readback of a --stock-top-textured GLB and its untextured stock control.

Run once for Walk and once for Run. Supply the actual committed textured
scene as the PNG/tint oracle, and a --stock-athletic-top GLB of the same
human and clip as the animation oracle. No engine, renderer, or third-party
libraries are called. This is not a general glTF conformance validator.
"""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import struct
import sys
import zlib


RZV_SHA = "e560cdbb14c3196712f6dc1c88fd929d61b00e160dfcfa4bc6d1cf037a2874f2"
RZU_SHA = "dd07c2f6dc9a0f23bbc7006ae6786b693b00f6b8368c3f63f85e7045daf47583"
SOURCE, VIEW, ALIASES, TRIANGLES, JOINTS = 1118, 1158, 40, 2060, 163
GLB_LIMIT, SCENE_LIMIT, PNG_LIMIT = 8 * 1024**2, 2 * 1024**2, 272 * 1024
PROFILE, CHART = "stock_athletic_top_v1", "stock_athletic_top_uv_v1"
KEYS = {"walk": 70, "run": 47}
FORMATS = {5121: "B", 5123: "H", 5125: "I", 5126: "f"}
SLOTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
FIELDS = {
    "POSITION": ("VEC3", (5126,), 0, 12),
    "NORMAL": ("VEC3", (5126,), 12, 12),
    "JOINTS_0": ("VEC4", (5121, 5123), 24, 4),
    "WEIGHTS_0": ("VEC4", (5126,), 28, 16),
}
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bounded(path, limit):
    with path.open("rb") as handle:
        raw = handle.read(limit + 1)
    require(len(raw) <= limit, f"{path.name}: exceeds {limit} bytes")
    return raw


def at(items, index):
    require(type(index) is int and 0 <= index < len(items), f"invalid index {index!r}")
    return items[index]


def without(obj, *fields):
    return {key: value for key, value in obj.items() if key not in fields}


class Glb:
    def __init__(self, path):
        self.path = path
        raw = bounded(path, GLB_LIMIT)
        self.digest = sha(raw)
        require(len(raw) >= 28, f"{path.name}: missing GLB chunks")
        magic, version, total, json_size, kind = struct.unpack_from("<4sIII4s", raw)
        require((magic, version, total, kind) == (b"glTF", 2, len(raw), b"JSON"),
                f"{path.name}: invalid GLB header")
        next_at = 20 + json_size
        require(json_size % 4 == 0 and next_at + 8 <= len(raw), "bad GLB JSON extent")
        self.doc = json.loads(raw[20:next_at])
        size, kind = struct.unpack_from("<I4s", raw, next_at)
        require(kind == b"BIN\0" and size % 4 == 0 and next_at + 8 + size == len(raw),
                "bad GLB BIN extent")
        require(self.doc["asset"]["version"] == "2.0", "not glTF 2.0")
        require(not self.doc.get("extensionsUsed") and not self.doc.get("extensionsRequired"),
                "unexpected glTF extensions")
        buffers = self.doc["buffers"]
        require(len(buffers) == 1 and "uri" not in buffers[0], "not a standalone embedded GLB")
        payload = buffers[0]["byteLength"]
        require(type(payload) is int and 0 < payload <= size and size - payload <= 3,
                "invalid embedded buffer size")
        require(not any(raw[next_at + 8 + payload:]), "nonzero BIN padding")
        self.bin = memoryview(raw)[next_at + 8:next_at + 8 + payload]

    def view(self, index):
        view = at(self.doc["bufferViews"], index)
        pos, size = view.get("byteOffset", 0), view["byteLength"]
        require(view["buffer"] == 0 and type(pos) is int and type(size) is int
                and pos >= 0 and pos % 4 == 0 and size > 0 and pos + size <= len(self.bin),
                f"invalid bufferView {index}")
        return view, self.bin[pos:pos + size]

    def accessor(self, index, shape=None, components=None, count=None, target=None):
        spec = at(self.doc["accessors"], index)
        component, kind, n = spec["componentType"], spec["type"], spec["count"]
        require("sparse" not in spec and not spec.get("normalized"),
                f"unsupported accessor {index} encoding")
        require(type(n) is int and n > 0 and (count is None or n == count),
                f"invalid count for accessor {index}: {n}")
        require((shape is None or kind == shape) and (components is None or component in components),
                f"wrong layout for accessor {index}: {component}, {kind}")
        row = struct.Struct("<" + FORMATS[component] * SLOTS[kind])
        width = struct.calcsize("<" + FORMATS[component])
        view, blob = self.view(spec["bufferView"])
        role = view.get("target")
        require(role is None or role == target, f"wrong bufferView role for accessor {index}")
        off, stride = spec.get("byteOffset", 0), view.get("byteStride", row.size)
        require(type(off) is int and type(stride) is int and off >= 0 and off % width == 0
                and stride >= row.size and stride % width == 0
                and off + (n - 1) * stride + row.size <= len(blob), f"bad accessor {index} range")
        if stride == row.size:
            data = bytes(blob[off:off + n * row.size])
        else:
            data = b"".join(blob[pos:pos + row.size] for pos in range(off, off + n * stride, stride))
        return spec, row, data


def check_same_accessor(before, ai, after, bi, label, **layout):
    a, _, old = before.accessor(ai, **layout)
    b, _, new = after.accessor(bi, **layout)
    require(without(a, "bufferView", "byteOffset") == without(b, "bufferView", "byteOffset")
            and old == new, f"{label} changed")


def read_reference(assets):
    rzv = bounded(assets / "stock-athletic-top.rzv", 61568)
    rzu = bounded(assets / "stock-athletic-top.rzu", 21728)
    require(sha(rzv) == RZV_SHA and sha(rzu) == RZU_SHA, "frozen RZV/RZU baseline changed")
    magic, nv, nt, nj, reserved, rc = struct.unpack_from("<4s4HI", rzv)
    require((magic, nv, nt, nj, reserved, rc) ==
            (b"RZV1", SOURCE, TRIANGLES, JOINTS, 0, zlib.crc32(rzv[16:])), "invalid pinned RZV")
    magic, edge, nv, nt, nview, nalias, charts, base_crc, uv_crc = struct.unpack_from("<4s6H2I", rzu)
    require((magic, edge, nv, nt, nview, nalias, charts, base_crc, uv_crc) ==
            (b"RZU1", 64, SOURCE, TRIANGLES, VIEW, ALIASES, 6, rc, zlib.crc32(rzu[24:])),
            "invalid pinned RZU")
    uv_end = 24 + VIEW * 8
    uv = rzu[24:uv_end]
    alias_end = uv_end + ALIASES * 2
    alias = struct.unpack_from(f"<{ALIASES}H", rzu, uv_end)
    require(len(set(alias)) == ALIASES and max(alias) < SOURCE, "invalid RZU alias map")
    mapping = tuple(range(SOURCE)) + alias
    canonical = struct.unpack_from(f"<{TRIANGLES * 3}H", rzv, 16 + SOURCE * 44)
    corners = struct.unpack_from(f"<{TRIANGLES * 3}H", rzu, alias_end)
    require(set(corners) == set(range(VIEW)) and tuple(mapping[i] for i in corners) == canonical,
            "frozen atlas no longer maps every ordered corner to its source")
    rows = tuple(rzv[pos:pos + 44] for pos in range(16, 16 + SOURCE * 44, 44))
    return rows, canonical, corners, mapping, uv


def primitive_pair(glb):
    d = glb.doc
    require(len(d["meshes"]) == 1 and len(d["materials"]) == 2, "expected one mesh/two materials")
    require(len(d["nodes"]) == JOINTS + 1 and len(d["skins"]) == 1, "expected one stock rig")
    require(d["nodes"][0]["mesh"] == 0 and d["nodes"][0]["skin"] == 0,
            "body and top must share a single skinned node")
    require(all("mesh" not in v and "skin" not in v for v in d["nodes"][1:]),
            "unexpected additional attachments to the stock rig")
    require(d["skins"][0]["joints"] == list(range(1, JOINTS + 1)), "stock joint order changed")
    primitives = d["meshes"][0]["primitives"]
    require(len(primitives) == 2 and [p["material"] for p in primitives] == [0, 1],
            "expected body and top primitive with distinct materials")
    for p in primitives:
        require(set(p) == {"mode", "material", "indices", "attributes"} and p["mode"] == 4,
                "expected ordinary indexed triangles without morph targets")
    return primitives


def verify_body_and_clip(old, new, body_a, body_b):
    a, b = old.doc, new.doc
    for key in ("asset", "scene", "scenes", "nodes"):
        require(a[key] == b[key], f"body/skeleton {key} changed")
    require(without(a["meshes"][0], "primitives") == without(b["meshes"][0], "primitives"),
            "bind mesh metadata changed")
    old_material, new_material = a["materials"][0], b["materials"][0]
    require(old_material == new_material and "baseColorTexture" not in old_material["pbrMetallicRoughness"],
            "body material changed or picked up the top atlas")
    require(set(body_a["attributes"]) == set(FIELDS) == set(body_b["attributes"]),
            "body vertex attribute set changed")
    for field, (shape, components, _, _) in FIELDS.items():
        check_same_accessor(old, body_a["attributes"][field], new, body_b["attributes"][field],
                            f"body {field}", shape=shape, components=components, target=34962)
    check_same_accessor(old, body_a["indices"], new, body_b["indices"], "body ordered indices",
                        shape="SCALAR", components=(5123, 5125), target=34963)
    skin_a, skin_b = a["skins"][0], b["skins"][0]
    require(without(skin_a, "inverseBindMatrices") == without(skin_b, "inverseBindMatrices"),
            "bind skeleton mapping changed")
    check_same_accessor(old, skin_a["inverseBindMatrices"], new, skin_b["inverseBindMatrices"],
                        "inverse bind matrices", shape="MAT4", components=(5126,), count=JOINTS)
    require(len(a["animations"]) == len(b["animations"]) == 1, "expected a single stock clip")
    clip_a, clip_b = a["animations"][0], b["animations"][0]
    clip = clip_a["name"].lower()
    require(clip in KEYS and clip_a["name"] == clip_b["name"], "clip is not the same Walk/Run")
    require(clip_a["channels"] == clip_b["channels"], "animation channel routing changed")
    channels, sa, sb = clip_a["channels"], clip_a["samplers"], clip_b["samplers"]
    require(0 < len(channels) == len(sa) == len(sb) <= 2 * JOINTS, "unexpected stock clip track count")
    require({c["sampler"] for c in channels} == set(range(len(sa))), "missing/duplicate sampler binding")
    targets = set()
    for channel in channels:
        node, path = channel["target"]["node"], channel["target"]["path"]
        require(type(node) is int and 1 <= node <= JOINTS and (node, path) not in targets
                and path in ("translation", "rotation"), "wrong or duplicate joint track target")
        targets.add((node, path))
        i = channel["sampler"]
        left, right = at(sa, i), at(sb, i)
        require(left.get("interpolation", "LINEAR") == right.get("interpolation", "LINEAR") == "LINEAR",
                f"track {i} interpolation changed")
        check_same_accessor(old, left["input"], new, right["input"], f"track {i} times",
                            shape="SCALAR", components=(5126,), count=KEYS[clip])
        check_same_accessor(old, left["output"], new, right["output"], f"track {i} {path} keys",
                            shape="VEC3" if path == "translation" else "VEC4", components=(5126,),
                            count=KEYS[clip])
    return clip, KEYS[clip], len(channels)


def verify_garment(glb, primitive, rows, mapping, corners, uv=None):
    attrs = primitive["attributes"]
    expected = set(FIELDS) | ({"TEXCOORD_0"} if uv is not None else set())
    require(set(attrs) == expected, "wrong garment vertex attributes")
    for field, (shape, components, start, width) in FIELDS.items():
        spec, row, packed = glb.accessor(attrs[field], shape, components, len(mapping), 34962)
        expected = tuple(rows[source][start:start + width] for source in mapping)
        if field == "JOINTS_0":
            require(tuple(row.iter_unpack(packed)) == tuple(tuple(j) for j in expected),
                    "garment joint IDs disagree with the canonical/alias mapping")
        else:
            require(packed == b"".join(expected), f"garment {field} float bits changed")
        if field == "POSITION":
            positions = tuple(row.iter_unpack(packed))
            axes = tuple(zip(*positions))
            require(row.pack(*spec["min"]) == row.pack(*map(min, axes))
                    and row.pack(*spec["max"]) == row.pack(*map(max, axes)), "incorrect garment bounds")
    _, row, packed = glb.accessor(primitive["indices"], "SCALAR", (5121, 5123, 5125),
                                  len(corners), 34963)
    require(tuple(i for (i,) in row.iter_unpack(packed)) == corners,
            "garment ordered triangle indices/winding changed")
    if uv is not None:
        _, _, packed = glb.accessor(attrs["TEXCOORD_0"], "VEC2", (5126,), len(mapping), 34962)
        require(packed == uv, "TEXCOORD_0 differs from the frozen atlas float words")


def png_profile(data):
    require(len(data) <= PNG_LIMIT and data.startswith(PNG_SIGNATURE), "invalid stock PNG envelope")
    parts, seen, offset, dims = [], set(), len(PNG_SIGNATURE), None
    for ordinal in range(1025):  # IHDR plus the stock decoder's 1024 following chunks.
        require(offset + 12 <= len(data), "truncated stock PNG chunk")
        length, kind = struct.unpack_from(">I4s", data, offset)
        end = offset + length + 12
        require(end <= len(data), "stock PNG chunk exceeds the file")
        body = data[offset + 8:end - 4]
        expected_crc, = struct.unpack_from(">I", data, end - 4)
        require(zlib.crc32(body, zlib.crc32(kind)) == expected_crc, "stock PNG chunk CRC mismatch")
        offset = end
        if ordinal == 0:
            require(kind == b"IHDR" and length == 13, "missing stock PNG IHDR")
            w, h, depth, code, method, filter_method, interlace = struct.unpack(">IIBBBBB", body)
            require(w == h and w in (64, 128, 256) and depth == 8 and code in (2, 6)
                    and method == filter_method == interlace == 0, "wrong stock PNG dimensions/mode")
            require(w == 256 or len(data) <= 256 * 1024, "smaller stock PNG exceeds 256 KiB")
            dims = w, h, 3 if code == 2 else 4
        elif kind == b"IDAT":
            parts.append(body)
        elif kind == b"IEND":
            require(length == 0 and offset == len(data) and b"sRGB" in seen and any(parts),
                    "stock PNG lacks an explicit sRGB stream or exact IEND")
            break
        else:
            permitted = (kind == b"sRGB" and length == 1 and body[0] <= 3
                         or kind == b"gAMA" and body == struct.pack(">I", 45455)
                         or kind == b"cHRM" and body == struct.pack(">8I", 31270, 32900, 64000,
                                                                    33000, 30000, 60000, 15000, 6000))
            require(permitted and not parts and kind not in seen, "unexpected stock PNG metadata")
            seen.add(kind)
    else:
        raise ValueError("stock PNG exceeds the chunk bound")
    w, h, channels = dims
    stride = 1 + w * channels
    inflater = zlib.decompressobj()
    scan = inflater.decompress(b"".join(parts), stride * h + 1)
    require(inflater.eof and not inflater.unused_data and not inflater.unconsumed_tail
            and len(scan) == stride * h, "invalid or excess stock PNG scanlines")
    # Filters reconstruct each channel independently; inspect the RGBA alpha
    # plane without allocating a second full decoded image.
    prior = bytearray(w)
    for y in range(h):
        offset = y * stride
        tag = scan[offset]
        require(tag < 5, "invalid stock PNG filter")
        if channels == 4:
            current = bytearray(w)
            for x in range(w):
                a, b, c = (current[x - 1], prior[x], prior[x - 1]) if x else (0, prior[x], 0)
                if tag == 4:
                    p = a + b - c
                    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                    pred = a if pa <= pb and pa <= pc else b if pb <= pc else c
                else:
                    pred = (0, a, b, (a + b) // 2)[tag]
                current[x] = (scan[offset + 4 + x * 4] + pred) & 255
                require(current[x] == 255, f"stock atlas alpha is not opaque at ({x},{y})")
            prior = current
    return dims


def verify_texture(old, new, scene_path):
    source = json.loads(bounded(scene_path, SCENE_LIMIT))
    attachment = source["stock_athletic_top"]
    require(source["version"] == 1 and attachment["profile"] == PROFILE,
            "expected a committed stock top project")
    require(sum(o["id"] == attachment["actor"] and o["geometry"]["kind"] == "human"
                for o in source["objects"]) == 1, "source does not name one matching human")
    texture = attachment["texture"]
    require(set(texture) == {"png", "chart"} and texture["chart"] == CHART,
            "wrong stock texture descriptor")
    payload = base64.b64decode(texture["png"], validate=True)
    w, h, channels = png_profile(payload)
    a, b = old.doc, new.doc
    require(not {"images", "textures", "samplers"} & a.keys(), "legacy control must be untextured")
    top = b["materials"][1]
    require(top["name"] == a["materials"][1]["name"] and top["alphaMode"] == "OPAQUE"
            and set(top) == {"name", "alphaMode", "pbrMetallicRoughness"},
            "stock top must keep its opaque material contract")
    pbr = top["pbrMetallicRoughness"]
    require(set(pbr) == {"baseColorFactor", "metallicFactor", "roughnessFactor", "baseColorTexture"}
            and pbr["metallicFactor"] == 0 and struct.pack("<f", pbr["roughnessFactor"]) == struct.pack("<f", 0.88),
            "stock material factor/role changed")
    require(struct.pack("<4f", *pbr["baseColorFactor"]) == struct.pack("<4f", *attachment["base_color"], 1.0),
            "GLB does not preserve the scene's linear top tint")
    ref = pbr["baseColorTexture"]
    require(set(ref) <= {"index", "texCoord"} and ref.get("texCoord", 0) == 0,
            "stock PNG is not the untransformed UV0 base-color map")
    for key in ("images", "textures", "samplers"):
        require(len(b[key]) == 1, f"expected one embedded stock {key} entry")
    binding = at(b["textures"], ref["index"])
    require(set(binding) <= {"source", "sampler", "name"}, "unsupported GLB texture variant")
    sampler = at(b["samplers"], binding["sampler"])
    require(sampler.get("minFilter") == sampler.get("magFilter") == 9728
            and sampler.get("wrapS", 10497) == sampler.get("wrapT", 10497) == 10497,
            "stock PNG must keep nearest/repeat sampling without mips")
    image = at(b["images"], binding["source"])
    require(image["mimeType"] == "image/png" and "uri" not in image, "stock PNG is not BIN-embedded")
    view, blob = new.view(image["bufferView"])
    require("target" not in view and "byteStride" not in view and blob == payload,
            "embedded PNG bytes/byteLength differ from the committed scene")
    return {"atlas": [w, h], "png_channels": channels, "png_bytes": len(payload), "png_sha256": sha(payload)}


def verify(legacy, textured, scene, assets):
    rows, canonical, corners, mapping, uv = read_reference(assets)
    old, new = Glb(legacy), Glb(textured)
    old_body, old_top = primitive_pair(old)
    new_body, new_top = primitive_pair(new)
    clip, key_count, tracks = verify_body_and_clip(old, new, old_body, new_body)
    verify_garment(old, old_top, rows, range(SOURCE), canonical)
    verify_garment(new, new_top, rows, mapping, corners, uv)
    texture = verify_texture(old, new, scene)
    return {"ok": True, "clip": clip, "keys": key_count, "exact_tracks": tracks, "joints": JOINTS,
            "ordered_triangles": TRIANGLES, "canonical_vertices": SOURCE, "view_vertices": VIEW,
            "exact_uv_rows": VIEW, "seam_aliases": ALIASES, "legacy_glb_sha256": old.digest,
            "textured_glb_sha256": new.digest, **texture}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--legacy", type=Path, required=True, help="untextured --stock-athletic-top control GLB")
    p.add_argument("--textured", type=Path, required=True, help="--stock-top-textured GLB of the same clip")
    p.add_argument("--scene", type=Path, required=True, help="committed scene with the embedded stock PNG")
    p.add_argument("--assets", type=Path, default=Path(__file__).resolve().parents[1] / "assets",
                   help="directory of the frozen RZV/RZU witnesses")
    args = p.parse_args()
    try:
        print(json.dumps(verify(args.legacy, args.textured, args.scene, args.assets), sort_keys=True))
    except (ValueError, KeyError, TypeError, IndexError, OSError, OverflowError, struct.error, zlib.error) as error:
        print(f"stock-top GLB readback failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
