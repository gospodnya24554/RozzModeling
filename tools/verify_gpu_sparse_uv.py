#!/usr/bin/env python3
"""Real Island and painted card: exact GPU UV allocation and old PNG parity."""
import argparse
import base64
import copy
import json
import math
import re
from pathlib import Path
import tempfile

from verify_authored_normal_fixture import rgb, rozz
from verify_gpu_normal import png

WIDTH, HEIGHT = 257, 161
ISLAND_VERTICES = 33_709
CARD_VERTICES = 4
COLOR_RGBA_BYTES = 16
COMPACT_DELTA = 48
R63_DELTA = 269_720
PIXELS = [(244, 31, 19, 255), (37, 237, 28, 254),
          (24, 46, 244, 0), (243, 207, 22, 255)]


def put(path, content):
    path.write_text(json.dumps(content, separators=(",", ":")))
    return path


def dot(x, y):
    return sum(u * v for u, v in zip(x, y))


def unit(v):
    length = math.sqrt(dot(v, v))
    return [x / length for x in v]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def fixture(bin_, work):
    p = work / "island.json"
    rozz(bin_, ["demo", "--out", p], True)
    origin = json.loads(p.read_text())
    ref_ply = work / "island.ply"
    rozz(bin_, ["export", "--scene", p, "--out", ref_ply], True)
    header = ref_ply.read_bytes().split(b"end_header\n", 1)[0]
    assert re.search(rb"^element vertex 33709$", header, re.M), header
    eye, target = (origin["camera"][x] for x in ("eye", "target"))
    fwd = unit([v - u for u, v in zip(eye, target)])
    right = unit(cross(fwd, [0., 1., 0.]))
    up = cross(right, fwd)
    direction = [-x for x in fwd]

    def point(x, y):
        return [e + f * 6. + r * (x + 1.38) + u * (y + .22)
                for e, f, r, u in zip(eye, fwd, right, up)]

    def pix(v):
        d = [x - y for x, y in zip(v, eye)]
        k = HEIGHT / 2. / (math.tan(math.radians(origin["camera"]["fov_y_deg"] / 2.)) * dot(d, fwd))
        return round((WIDTH - 1) / 2. + dot(d, right) * k), round((HEIGHT - 1) / 2. - dot(d, up) * k)

    plane = {"id": "authored-card", "position": [0, 0, 0],
             "geometry": {"kind": "mesh", "positions": [point(x,y) for x,y in
                         ((-.60,-.58),(.60,-.58),(.60,.58),(-.60,.58))],
                          "normals": [direction] * CARD_VERTICES, "indices": [0, 1, 2, 0, 2, 3],
                          "uv": [[0,1],[1,1],[1,0],[0,0]]},
             "material": {"base_color": [.88,.88,.88], "roughness": .68, "metallic": 0.}}
    scene = copy.deepcopy(origin)
    # Island contributes several meshes, with Ocean and its high unbound
    # indices still drawn immediately after the small mapped card.
    scene["objects"].insert(1, plane)
    texture = png(2, 2, bytes(sum(PIXELS, ())), True)
    scene["images"] = [base64.b64encode(texture).decode()]
    plane["base_color_texture"] = {"image": 0, "alpha_factor": .5}
    probes = [pix(point(x,y)) for x,y in ((-.30,.29),(.30,.29),(-.30,-.29),(.30,-.29))]
    assert len(set(probes)) == 4 and all(0 <= x < WIDTH and 0 <= y < HEIGHT for x,y in probes)
    return origin, scene, probes


def capture(bin_, work, label, scene, angle):
    native = put(work / (label + ".json"), scene)
    out = work / (label + ".png")
    stats = rozz(bin_, ["render", "--scene", native, "--backend", "gpu", "--width", WIDTH,
                       "--height", HEIGHT, "--shadow-angle", angle, "--out", out], True)
    assert stats["backend"] == "wgpu" and stats["adapter_is_software"] and stats["samples_per_pixel"] == 4, stats
    assert "llvmpipe" in stats["adapter"].lower() and "(Gl," in stats["adapter"], stats
    visible = scene["light"]["intensity"] > 0.
    assert stats["shadow_filter"] == ("contact_hardening" if angle > 0 and visible else "fixed_pcf"), stats
    return stats["renderer_bytes"], out.read_bytes(), rgb("ffmpeg", out, WIDTH * HEIGHT * 3)


def at(buf, xy):
    x, y = xy
    i = (y * WIDTH + x) * 3
    return tuple(buf[i:i + 3])


def delta(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def plain(scene):
    s = copy.deepcopy(scene)
    s.pop("images")
    s["objects"][1].pop("base_color_texture")
    return s


def verify_colors(buf, points):
    a, b, c, d = [at(buf, xy) for xy in points]
    assert a[0] > max(a[1:]) + 20, (points, a, b, c, d)
    assert b[1] > max(b[0], b[2]) + 20, (points, a, b, c, d)
    assert c[2] > max(c[:2]) + 20, (points, a, b, c, d)
    assert min(d[:2]) > d[2] + 20, (points, a, b, c, d)
    assert min(delta(x, y) for i,x in enumerate((a,b,c,d)) for y in (a,b,c,d)[i+1:]) > 18
    return a,b,c,d


def verify(bin_, work, previous, red):
    origin, scene, points = fixture(bin_, work)
    a = capture(bin_, work, "bare-card", plain(scene), 0)
    b = capture(bin_, work, "opaque-card", scene, 0)
    inks = verify_colors(b[2], points)
    old_measure = b[0] - a[0]
    assert COMPACT_DELTA == CARD_VERTICES * 8 + COLOR_RGBA_BYTES
    if red:
        # This is a genuine delta from two GPU captures, identical geometry,
        # resolution, and render state, not a planner constant.
        assert old_measure == R63_DELTA == (ISLAND_VERTICES + CARD_VERTICES) * 8 + COLOR_RGBA_BYTES, old_measure
        print("R63 RED: GPU material allocation", old_measure, "wanted", COMPACT_DELTA,
              "; real Island and four painted texels visible", inks)
        return
    assert old_measure == COMPACT_DELTA, ("GPU material allocation includes untextured UV", old_measure, COMPACT_DELTA)
    ambient = copy.deepcopy(scene)
    ambient["light"]["intensity"] = 0.
    clip = copy.deepcopy(ambient)
    clip["objects"][1]["base_color_texture"]["alpha_cutoff"] = .5
    zero = copy.deepcopy(ambient)
    zero["objects"][1]["geometry"]["uv"] = [[0., 0.]] * CARD_VERTICES
    rear = copy.deepcopy(origin)
    rear["light"]["intensity"] = 0.
    full = capture(bin_, work, "full-ambient", ambient, 0)
    flat = capture(bin_, work, "uv-zero-control", zero, 0)
    holes = capture(bin_, work, "alpha-hole-ambient", clip, 0)
    backdrop = capture(bin_, work, "island-alone", rear, 0)
    verify_colors(full[2], points)
    assert min(delta(at(full[2], xy), at(flat[2], xy)) for xy in points[1:]) > 25
    assert all(at(holes[2], points[i]) == at(backdrop[2], points[i]) for i in (1, 2))
    assert min(delta(at(holes[2], points[i]), at(backdrop[2], points[i])) for i in (0, 3)) > 25
    assert len({at(backdrop[2], xy) for xy in [(64,48),(68,116),(132,101)]}) == 3
    if previous is not None:
        frozen = capture(previous, work, "r63-opaque-card", scene, 0)
        assert frozen[1:] == b[1:]
        assert frozen[0] - b[0] == ISLAND_VERTICES * 8
        soft = copy.deepcopy(scene)
        soft["objects"][1]["base_color_texture"]["alpha_cutoff"] = .5
        for label, pair, angle in [("mask-fixed", soft, 0), ("mask-contact", soft, 4),
                                   ("opaque-contact", scene, 4), ("zero-fixed", zero, 0),
                                   ("unbound-fixed", plain(scene), 0)]:
            prior = capture(previous, work, "r63-" + label, pair, angle)
            current = capture(bin_, work, label, pair, angle)
            assert prior[1:] == current[1:], (label, "PNG or FFmpeg RGB changed")
            expected = 0 if label == "unbound-fixed" else ISLAND_VERTICES * 8
            assert prior[0] - current[0] == expected, (label, prior[0], current[0], expected)
    print("33,709 untextured Island vertices and four actually mapped card vertices.",
          "UV 269,704 -> 32 logical GPU bytes;", ISLAND_VERTICES * 8, "bytes saved.",
          "Exact MASK holes, alpha thresholds, and independent zero-UV contrast;", inks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--expect-r63-red", action="store_true")
    mode.add_argument("--compare-previous", type=lambda x: Path(x).resolve())
    p.add_argument("--proof-dir", type=Path)
    a = p.parse_args()
    if a.proof_dir is not None:
        a.proof_dir.mkdir(parents=True, exist_ok=True)
        verify(a.binary.resolve(), a.proof_dir.resolve(), a.compare_previous, a.expect_r63_red)
    else:
        with tempfile.TemporaryDirectory(prefix="rozz-sparse-uv-") as t:
            verify(a.binary.resolve(), Path(t), a.compare_previous, a.expect_r63_red)
