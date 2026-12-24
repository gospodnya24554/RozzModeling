#!/usr/bin/env python3
"""Offscreen native GL cutouts and raw authored normals; independent geometry reference."""
import argparse
import base64
import copy
import math
import struct
import tempfile
from pathlib import Path

import verify_gpu_normal as n
import verify_mask_normal as c
import verify_metallic_roughness as m


NEUTRAL = (128, 128, 255, 0)
WHITE = (255, 255, 255, 255)
AMBIENT_ERROR = 1
ACTIVE_ERROR = 1


def frame(bin_, work, tag, scene, res=65, angle=0):
    project = c.write(work / (tag + ".json"), scene)
    out = work / (tag + ".png")
    report = c.rozz(bin_, ["render", "--scene", project, "--backend", "gpu",
                           "--shadow-angle", angle, "--width", res, "--height", res, "--out", out], True)
    assert (report["backend"], report["adapter_is_software"], report["samples_per_pixel"]) == ("wgpu", True, 4), report
    assert "llvmpipe" in report["adapter"].lower() and "(Gl," in report["adapter"], report
    assert report["shadow_filter"] == ("contact_hardening" if angle else "fixed_pcf"), report
    return c.rgb("ffmpeg", out, 3 * res * res)


def mask_only(scene):
    d = copy.deepcopy(scene)
    for o in d["objects"]:
        o.pop("normal_texture", None)
    return d


def opaque(scene):
    d = copy.deepcopy(scene)
    for o in d["objects"]:
        if "base_color_texture" in o:
            o["base_color_texture"].pop("alpha_cutoff", None)
    return d


def geometry_oracle(native, rear, mirror, alias, wrong=None):
    """Remove holes by construction, bake normal; keep the proven OPAQUE base view."""
    d = c.tiles(1., .5, c.CLIP, c.AMBIENT, alias, mirror, rear=rear, wrong=wrong)
    authored = native["objects"][0]["material"]["base_color"]
    d["images"] = [native["images"][0]]
    for obj in d["objects"][1:]:
        i = int(obj["id"].rsplit("-", 1)[1])
        uv = [(i % 2 + .5) / 2., (i // 2 + .5) / 2.]
        obj["geometry"]["uv"] = [uv] * 4
        obj["base_color_texture"] = {"image": 0, "alpha_factor": 1}
        obj["material"]["base_color"] = authored
    return d


def projected_chart_edges(d, mirror):
    """Reference projection of original triangle edges and the UV half-grid."""
    eye, look = c.CLIP["eye"], c.CLIP["target"]
    forward = n.norm([v - u for u, v in zip(eye, look)])
    right = [-forward[2], 0., forward[0]]
    radius = math.tan(math.radians(c.CLIP["fov_y_deg"] / 2.))
    projection = []
    def dot(a, b):
        return sum(x * y for x, y in zip(a, b))
    def view(world):
        p = [v - u for u, v in zip(eye, world)]
        return [dot(p, right), p[1], dot(p, forward)]
    def emit(a, b):
        a, b = view(a), view(b)
        if b[2] < a[2]:
            a, b = b, a
        if b[2] < .02:
            return
        if a[2] < .02:
            w = (.02 - a[2]) / (b[2] - a[2])
            a = [u + (v - u) * w for u, v in zip(a, b)]
        projection.append(tuple((32.5 * (1. + p[0] / (p[2] * radius)),
                                 32.5 * (1. - p[1] / (p[2] * radius))) for p in (a,b)))
    for o in d["objects"]:
        mesh = o["geometry"]
        pos, indices = mesh["positions"], mesh["indices"]
        for i in range(0, len(indices), 3):
            v = [pos[j] for j in indices[i:i+3]]
            for j in range(3):
                emit(v[j], v[(j + 1) % 3])
    sx, sy = (2., .75) if mirror else (1., 1.)
    for x in (-.5 * sx, .5 * sx):
        emit([x, -sy, 0.], [x, sy, 0.])
    emit([-sx, 0., 0.], [sx, 0., 0.])
    return projection


def crosses_pixel(edge, x, y):
    """Closed pixel square intersected by a projected line segment."""
    a, b = edge
    lo, hi = 0., 1.
    for k, p in enumerate((x, y)):
        q = b[k] - a[k]
        if q == 0.:
            if not p <= a[k] <= p+1.:
                return False
            continue
        entry, exit_ = sorted(((p - a[k]) / q, (p + 1. - a[k]) / q))
        lo, hi = max(entry, lo), min(exit_, hi)
    return lo <= hi


def compare_order(bin_, work, tag, src, image, reverse, mirror):
    flipped = frame(bin_, work, tag + "-rear-first", reverse)
    delta = [(x, y) for y in range(65) for x in range(65)
             if c.probe(image, 65, x, y) != c.probe(flipped, 65, x, y)]
    if not delta:
        return flipped
    # The old 4x GL renderer has one-code centroid/resolve variation when
    # the rear triangle arrives first at a projected foreground edge. It
    # must not turn any interior into a hole or change shading away from a
    # real edge; the same coordinate must exhibit the preexisting variation.
    op_a = frame(bin_, work, tag + "-prior-opaque-order-a", opaque(src))
    op_b = frame(bin_, work, tag + "-prior-opaque-order-b", opaque(reverse))
    mask_a = frame(bin_, work, tag + "-prior-mask-order-a", mask_only(src))
    mask_b = frame(bin_, work, tag + "-prior-mask-order-b", mask_only(reverse))
    edges = projected_chart_edges(src, mirror)
    for x, y in delta:
        here = [c.probe(im, 65, x, y) for im in (image, flipped, op_a, op_b, mask_a, mask_b)]
        edge = any(crosses_pixel(e, x, y) for e in edges)
        assert edge and max(abs(a-b) for a,b in zip(here[0], here[1])) <= 1, (tag, x, y, here)
        # At raw normal edges, require the exact pair obtained by the old
        # OPAQUE-normal route. At alpha half-grid boundaries, the old MASK
        # control must show the same one-code resolve sensitivity.
        assert here[:2] == here[2:4] or max(abs(a-b) for a,b in zip(here[4], here[5])) == 1, (tag, x, y, here)
    print(tag, len(delta), "one-code differences confined to independently projected previous-GL MSAA edges")
    return flipped


def near_oracles(bin_, work, calibrate):
    for mirror, alias in ((False, False), (True, True)):
        tag = "mirror-alias" if mirror else "clip-distinct"
        p = work / (tag + ".glb")
        original, raw = c.asset(p, 1., .5, mirror, alias)
        native = c.load(bin_, p)
        rear = c.receiver(20.)
        cover = c.clipped(mirror)
        lit = [xy for xy, keep in cover if keep]
        holes = [xy for xy, keep in cover if not keep]
        candidate = c.scene(native, c.CLIP, c.AMBIENT, rear)
        actual = frame(bin_, work, tag, opaque(candidate) if calibrate else candidate)
        control = geometry_oracle(native, rear, mirror, alias)
        geometric = frame(bin_, work, tag + "-geometric", control)
        error = c.diff(actual, geometric, 65, lit if calibrate else lit + holes)
        assert max(error) <= AMBIENT_ERROR, (tag, error)
        flat = copy.deepcopy(control)
        for obj in flat["objects"][1:]:
            obj["geometry"]["normals"] = [[0., 0., 1.]] * 4
        assert max(c.diff(actual, frame(bin_, work, tag + "-flat", flat), 65, lit)) >= 9, tag
        bad = geometry_oracle(native, rear, mirror, alias, wrong="gamma")
        assert max(c.diff(actual, frame(bin_, work, tag + "-wrong-gamma", bad), 65, lit)) >= 7, tag
        if alias:
            # Independent scalar sRGB path as well as the zero-copy raw-normal role.
            scalar = c.tiles(1., .5, c.CLIP, c.AMBIENT, alias, mirror, rear=rear)
            assert max(c.diff(actual, frame(bin_, work, tag + "-scalar-srgb", scalar), 65, lit)) <= AMBIENT_ERROR
        if not calibrate:
            reverse = c.scene(native, c.CLIP, c.AMBIENT, rear, True)
            rear_first = compare_order(bin_, work, tag, candidate, actual, reverse, mirror)
            assert c.diff(actual, rear_first, 65, lit + holes) == [0] * len(cover)
            clear = frame(bin_, work, tag + "-true-rear",
                          c.tiles(1., 1.25, c.CLIP, c.AMBIENT, rear=rear))
            assert all(c.probe(actual, 65, *xy) == c.probe(rear_first, 65, *xy)
                       == c.probe(clear, 65, *xy) for xy in holes)
            for ext in ("glb", "gltf"):
                out = work / (tag + "-round." + ext)
                c.rozz(bin_, ["export", "--scene", p.with_suffix(".json"), "--out", out], True)
                c.certify(out, original, raw, alias, (1., .5), mirror, c.SCALE)
                other = c.load(bin_, out, tag + "-again-" + ext + ".json")
                assert frame(bin_, work, tag + "-render-" + ext, c.scene(other, c.CLIP, c.AMBIENT, rear)) == actual
        print(tag, len(error), "independent ambient probes; max RGB", max(error),
              "exact holes and both draw orders" if not calibrate else "baseline control calibration")


def direct_oracles(bin_, work, native, calibrate):
    src = copy.deepcopy(native)
    src["objects"][0]["normal_texture"]["scale"] = 1.
    src["camera"] = n.CAM
    for angle in (0, 4):
        errors = []
        for sign in (-1, 1):
            actual, ref = n.tilted_pair(src, 0, 0, sign)
            rgb = frame(bin_, work, f"direct-{angle}-{sign}", opaque(actual) if calibrate else actual, angle=angle)
            oracle = frame(bin_, work, f"direct-reference-{angle}-{sign}", ref, angle=angle)
            error = c.diff(rgb, oracle, 65, [(32, 32)])[0]
            assert error <= ACTIVE_ERROR, (angle, sign, c.probe(rgb, 65, 32, 32), c.probe(oracle, 65, 32, 32))
            errors.append(error)
        print(angle, "two directly illuminated geometric-normal controls; max RGB", max(errors))


def floor_oracles(bin_, work, native, calibrate):
    d = copy.deepcopy(native)
    o = d["objects"][0]
    d["images"] = [n.encode(n.png(1, 1, bytes(pixel), True)) for pixel in (WHITE, NEUTRAL)]
    o["geometry"] = {
        "kind": "mesh", "positions": [[-1, -1, 0], [1, -1, 0], [0, 1, 0]],
        "normals": [[0, 0, 1]] * 3, "indices": [0, 1, 2], "uv": [[.5, .5]] * 3,
    }
    o["normal_texture"]["tangents_f32le"] = n.encode(struct.pack("<4f", 1., 0., 0., 1.) * 3)
    o["material"].update(base_color=[.31, .24, .19], metallic=0.)
    d["camera"] = n.CAM
    # Reflect the center eye ray about the independently decoded direction
    # to keep the faint GGX half-vector aligned with the active normal.
    tilt = o["normal_texture"]["scale"] / 255.
    axis = n.norm([tilt, tilt, 1.])
    emitter = [2. * axis[2] * v - float(i == 2) for i, v in enumerate(axis)]
    d["light"] = {"direction": emitter, "color": [1, 1, 1], "intensity": .0002}
    if calibrate:
        d = opaque(d)
    for angle in (0, 4):
        values = []
        for rough in (.040, .044, .065):
            state = copy.deepcopy(d)
            state["objects"][0]["material"]["roughness"] = rough
            values.append(frame(bin_, work, f"floor-{angle}-{rough}", state, angle=angle))
        assert values[0] == values[1]
        a, b = (c.probe(x, 65, 32, 32) for x in (values[0], values[2]))
        assert max(a) < 230 and max(abs(x - y) for x, y in zip(a, b)) >= 12, (angle, a, b)
        print("faint roughness .040/.044 exact; .065 distinguishable", angle, a, b)


def receiver_oracles(bin_, work, calibrate):
    rear = c.receiver()
    marks = c.regular_probes()[8:]
    equality = []
    for angle in (0, 4):
        for tag, factor, cutoff in (("equal", .5, .5), ("default", 1., None),
                                    ("all", 1., 0.), ("none", 1., 1.25)):
            path = work / (f"receiver-{angle}-{tag}.glb")
            c.asset(path, factor, cutoff)
            native = c.load(bin_, path)
            d = c.scene(native, c.CAM, c.SUN, rear)
            old = mask_only(d)
            color = frame(bin_, work, f"mask-only-{angle}-{tag}", old, 161, angle)
            geom = c.tiles(factor, .5 if cutoff is None else cutoff, c.CAM, c.SUN, shaded=0., rear=rear)
            reference = frame(bin_, work, f"holes-physical-{angle}-{tag}", geom, 161, angle)
            delta = c.diff(color, reference, 161, marks)
            assert max(delta) <= 3, (angle, tag, delta)
            if not calibrate:
                with_normal = frame(bin_, work, f"mask-normal-{angle}-{tag}", d, 161, angle)
                assert c.diff(color, with_normal, 161, marks) == [0] * len(marks)
                neutral = copy.deepcopy(d)
                neutral["objects"][0]["normal_texture"]["scale"] = 0.
                assert frame(bin_, work, f"mask-neutral-{angle}-{tag}", neutral, 161, angle) == color
                if tag == "equal":
                    equality.append(with_normal)
                    twin_file = work / f"normal-alpha-{angle}.glb"
                    c.asset(twin_file, factor, cutoff, opposite_alpha=True)
                    twin = c.scene(c.load(bin_, twin_file), c.CAM, c.SUN, rear)
                    assert frame(bin_, work, f"normal-alpha-twin-{angle}", twin, 161, angle) == with_normal
            if tag == "all":
                closed = color
            if tag == "none":
                assert min(c.diff(closed, color, 161, marks)) > 20
        print(angle, "actual receiver probes preserve exact cutoff and existing shadow semantics")
    if not calibrate:
        assert len(equality) == 2
        # Projected UV mask shadow falls to the left of the caster. Changed
        # pixels at that receiver edge prove soft shading is not a label.
        receiver_edge = [(x,y) for y in range(60,101) for x in range(4,42)]
        signal = c.diff(*equality, 161, receiver_edge)
        assert max(signal) >= 3, signal
        print("contact shadow differs at the off-caster receiver edge by", max(signal), "RGB codes")


def typed_and_budget(bin_, work, source):
    hold = work / "prior.png"
    def refuse(tag, d, needle):
        f = c.write(work / (tag + ".json"), d)
        return m.refuse(bin_, ["render", "--scene", f, "--backend", "gpu", "--out", hold], hold,
                        needle=needle, code="unsupported_texture_backend", no_adapter=True)
    reject = copy.deepcopy(source)
    reject["objects"][0]["geometry"]["uv"][0] = [129., 0.]
    refuse("bad-uv-before-adapter", reject, "uv0")
    budget = copy.deepcopy(source)
    original = source["objects"][0]
    budget["objects"] = []
    budget["images"] = [n.encode(n.png(512, 512, bytes((b, 128, 220, 255)) * (512 * 512), True))
                        for b in (110, 111)]
    for i in range(2):
        obj = copy.deepcopy(original)
        obj["id"] = f"alias-{i}"
        obj["base_color_texture"]["image"] = i
        obj["normal_texture"]["image"] = i
        obj["position"] = [i * 2., 0., 0.]
        budget["objects"].append(obj)
    frame(bin_, work, "exact-four-mib", budget)
    reject = copy.deepcopy(budget)
    reject["images"].append(n.encode(n.png(1, 1, bytes(WHITE), True)))
    extra = copy.deepcopy(budget["objects"][0])
    extra["id"] = "extra-texel"
    extra.pop("normal_texture")
    extra["base_color_texture"]["image"] = 2
    reject["objects"].append(extra)
    refuse("one-texel-above-role-budget", reject, "budget")
    project = c.write(work / "bench-combined.json", source)
    stats = c.rozz(bin_, ["bench", "--scene", project, "--backend", "gpu", "--width", 32,
                          "--height", 32, "--warmup", 0, "--frames", 1], True)
    assert (stats["backend"], stats["adapter_is_software"], stats["samples_per_pixel"], stats["frames"]) == ("wgpu", True, 1, 1)
    print("exact 4 MiB roles accepted; +1 texel and UV rejected before adapter/output; actual 1× bench")


def prior_bytes(bin_, previous, work, source):
    """Old camera classes replay on both separately frozen engines."""
    no_map = mask_only(source)
    no_map["objects"][0].pop("base_color_texture")
    single_normal = opaque(source)
    single_normal["objects"][0].pop("base_color_texture")
    dual = opaque(source)
    mixed = mask_only(source)
    other_normal = copy.deepcopy(single_normal["objects"][0])
    other_normal["id"] = "separate-normal"
    other_normal["position"] = [0., 1.5, -.1]
    mixed["objects"].append(other_normal)
    triple = copy.deepcopy(dual)
    triple["objects"][0]["metallic_roughness_texture"] = {"image": 1}
    last = copy.deepcopy(triple)
    last["objects"][0].pop("normal_texture")
    modes = {
        "plain": no_map,
        "opaque-color": opaque(mask_only(source)),
        "mask-only": mask_only(source),
        "normal-only": single_normal,
        "opaque-normal-color": dual,
        "separate-mask-and-normal": mixed,
        "opaque-metallic-color": last,
        "opaque-metallic-normal-color": triple,
    }
    for angle in (0, 4):
        for tag, d in modes.items():
            d = {**copy.deepcopy(d), "camera": n.CAM, "light": n.SUN}
            d["objects"].append(c.receiver())
            a, b = (f"prior-{tag}-{angle}-{stem}" for stem in ("old", "new"))
            wanted = frame(previous, work, a, d, angle=angle)
            actual = frame(bin_, work, b, d, angle=angle)
            assert actual == wanted, (angle, tag, "decoded RGB changed")
            assert (work / (a + ".png")).read_bytes() == (work / (b + ".png")).read_bytes(), (angle, tag)
    print("16 historical GPU PNG outputs byte-identical on the pinned previous engine")


def run(bin_, work, mode, previous=None):
    p = work / "valid-static-dual.glb"
    c.asset(p)
    source = c.load(bin_, p)
    if previous is not None:
        prior_bytes(bin_, previous, work, source)
        return
    if mode == "expect_refusal":
        out = work / "keep-prior.png"
        e = m.refuse(bin_, ["render", "--scene", p.with_suffix(".json"), "--backend", "gpu", "--out", out],
                     out, needle="combined binary mask and authored normal", code="unsupported_texture_backend",
                     no_adapter=True)
        print("R56 RED: legal binary MASK+normal on the same material rejected before GPU/output:", e)
        return
    calibrate = mode == "calibrate_previous"
    if not calibrate:
        frame(bin_, work, "valid-combined", source)
    near_oracles(bin_, work, calibrate)
    direct_oracles(bin_, work, source, calibrate)
    floor_oracles(bin_, work, source, calibrate)
    receiver_oracles(bin_, work, calibrate)
    if not calibrate:
        typed_and_budget(bin_, work, source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--proof-dir", type=Path)
    kind = parser.add_mutually_exclusive_group()
    kind.add_argument("--expect-refusal", action="store_const", dest="mode", const="expect_refusal")
    kind.add_argument("--calibrate-previous", action="store_const", dest="mode", const="calibrate_previous")
    kind.add_argument("--compare-previous", type=lambda path: Path(path).resolve())
    args = parser.parse_args()
    if args.proof_dir is not None:
        args.proof_dir.mkdir(parents=True, exist_ok=True)
        run(args.binary.resolve(), args.proof_dir.resolve(), args.mode, args.compare_previous)
    else:
        with tempfile.TemporaryDirectory(prefix="rozz-gpu-mask-normal-") as work:
            run(args.binary.resolve(), Path(work), args.mode, args.compare_previous)
