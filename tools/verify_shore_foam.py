#!/usr/bin/env python3
"""Verify Island shoreline contact with independent glTF rays and FFmpeg float RGB."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np  # proof tool only

W, H, SPP, SEED = 240, 160, 24, 641
ROIS = (
    {"shore": (104, 132), "independent_shallow": (119, 153), "deep": (235, 158), "dry": (117, 70)},
    {"shore": (191, 127), "independent_shallow": (227, 104), "deep": (215, 147), "dry": (92, 74)},
)
SIDES = np.array([[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]],
                 dtype=np.float64)
OFFSETS = 0.40 * SIDES / np.linalg.norm(SIDES, axis=1)[:, None]
MASK64 = (1 << 64) - 1


def call(exe, work, *args):
    proc = subprocess.run([exe, *args], cwd=work, capture_output=True, text=True)
    assert proc.returncode == 0, (args, proc.stderr)
    return json.loads(proc.stdout)


def file_hash(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def grid(points, n):
    x, z = np.unique(points[:, 0]), np.unique(points[:, 2])
    assert (len(x), len(z)) == (n + 1, n + 1)
    y = np.full((n + 1, n + 1), np.nan)
    indices = np.searchsorted(z, points[:, 2]), np.searchsorted(x, points[:, 0])
    y[indices] = points[:, 1]
    assert np.isfinite(y).all() and np.array_equal(y[indices], points[:, 1])

    def height(q):
        u, v = q
        if not (x[0] <= u <= x[-1] and z[0] <= v <= z[-1]):
            return None
        i, k = min(n - 1, x.searchsorted(u, "right") - 1), min(n - 1, z.searchsorted(v, "right") - 1)
        s, t = (u - x[i]) / (x[i + 1] - x[i]), (v - z[k]) / (z[k + 1] - z[k])
        if s + t <= 1.0:
            return (1 - s - t) * y[k, i] + s * y[k, i + 1] + t * y[k + 1, i]
        return (s + t - 1) * y[k + 1, i + 1] + (1 - t) * y[k, i + 1] + (1 - s) * y[k + 1, i]

    return height


def decode_geometry(p):
    raw = p.read_bytes()
    magic, version, full = struct.unpack_from("<III", raw)
    assert (magic, version, full) == (0x46546C67, 2, len(raw))
    length, typ = struct.unpack_from("<II", raw, 12)
    assert typ == 0x4E4F534A
    document = json.loads(raw[20:20 + length])
    assert document["nodes"] == [{"mesh": i} for i in range(8)]
    def acc(i):
        a = document["accessors"][i]
        v = document["bufferViews"][a["bufferView"]]
        dtype = {5126: "<f4", 5125: "<u4", 5123: "<u2"}[a["componentType"]]
        rows, cols = a["count"], {"SCALAR": 1, "VEC3": 3}[a["type"]]
        n = np.dtype(dtype).itemsize
        pos = 28 + length + a.get("byteOffset", 0) + v.get("byteOffset", 0)
        return np.ndarray((rows, cols), dtype, raw, pos, (v.get("byteStride", n * cols), n))
    positions, triangles, labels = [], [], []
    for k, m in enumerate(document["meshes"]):
        prim, = m["primitives"]
        pos = acc(prim["attributes"]["POSITION"]).astype(np.float64)
        tri = pos[acc(prim["indices"]).reshape(-1, 3)]
        positions.append(pos)
        triangles.append(tri)
        labels.extend([k] * len(tri))
    assert sum(map(len, triangles[:4])) == 2 * 132 * 132
    assert len(positions[-1]) == 105 ** 2 and len(labels) == 63536
    return (np.concatenate(triangles), np.array(labels),
            grid(np.concatenate(positions[:4]), 132), grid(positions[-1], 104))


def unit(v):
    return v / np.linalg.norm(v)


class RayOracle:
    def __init__(self, camera, triangles, labels):
        self.eye = np.array(camera["eye"])
        self.f = unit(np.array(camera["target"]) - self.eye)
        self.right = unit(np.cross(self.f, [0, 1, 0]))
        self.down = np.cross(self.f, self.right)
        self.step = 2 * math.tan(math.radians(camera["fov_y_deg"]) / 2) / H
        self.a = triangles[:, 0]
        self.e1, self.e2 = triangles[:, 1] - self.a, triangles[:, 2] - self.a
        self.labels = labels
        delta = triangles - self.eye
        depth = delta @ self.f
        self.front = (depth > 1e-6).all(axis=1)
        self.partial = (depth > 1e-6).any(axis=1) & ~self.front
        depth = np.where(abs(depth) < 1e-6, 1.0, depth)
        px, py = (delta @ self.right) / depth / self.step + W / 2, (delta @ self.down) / depth / self.step + H / 2
        self.minx, self.maxx = px.min(axis=1), px.max(axis=1)
        self.miny, self.maxy = py.min(axis=1), py.max(axis=1)

    def nearest(self, x, y):
        # A projection bound saves work; actual hits use an independent
        # double-precision Moller-Trumbore intersection of exported triangles.
        keep = self.partial | (self.front & (self.minx <= x + 1e-8) & (self.maxx >= x - 1e-8)
                               & (self.miny <= y + 1e-8) & (self.maxy >= y - 1e-8))
        d = unit(self.f + self.right * ((x - W / 2) * self.step) + self.down * ((y - H / 2) * self.step))
        which = np.flatnonzero(keep)
        p = np.cross(d, self.e2[which])
        det = (self.e1[which] * p).sum(axis=1)
        valid = abs(det) > 1e-14
        which, p, inv = which[valid], p[valid], 1 / det[valid]
        from_a = self.eye - self.a[which]
        q = np.cross(from_a, self.e1[which])
        u, v, t = (from_a * p).sum(axis=1) * inv, (q @ d) * inv, (self.e2[which] * q).sum(axis=1) * inv
        hits = np.flatnonzero((u >= -1e-8) & (v >= -1e-8) & (u + v <= 1 + 1e-8) & (t > 1e-6))
        i = hits[t[hits].argmin()]
        tri = which[i]
        facing = float(unit(np.cross(self.e1[tri], self.e2[tri])) @ d)
        return self.labels[tri], self.eye + d * t[i], facing


def jitter(index):
    x = (SEED + index * 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    state = x ^ (x >> 31)
    phase = []
    for _ in range(2):
        b = (((state >> 18) ^ state) >> 27) & 0xFFFFFFFF
        r = state >> 59
        b = ((b >> r) | (b << (32 - r))) & 0xFFFFFFFF
        phase.append(np.float32((b >> 8) * 2. ** -24))
        state = (state * 6364136223846793005 + 1442695040888963407) & MASK64
    def phase_at(v, i, step):
        value = np.float32(v + np.float32(step) * np.float32(i))
        return float(value - np.floor(value))
    return [(phase_at(phase[0], i, 0.7548777), phase_at(phase[1], i, 0.5698403)) for i in range(SPP)]


def region(x, y):
    return [(i, j) for j in range(y - 1, y + 2) for i in range(x - 1, x + 2)]


def limits(values):
    return [round(min(values), 7), round(max(values), 7)]


def check_geometry(glb, camera, rois):
    triangles, labels, ground, water = decode_geometry(glb)
    view = RayOracle(camera, triangles, labels)
    results = {}
    for name, center in rois.items():
        depths, dry = [], []
        for x, y in region(*center):
            for dx, dy in jitter(y * W + x):
                mesh, p, facing = view.nearest(x + dx, y + dy)
                if name != "dry":
                    assert facing < 0.0
                q = p[[0, 2]]
                depth = water(q) - ground(q)
                samples = [(water(q + step), ground(q + step)) for step in OFFSETS]
                nearest = min((w - g for w, g in samples if w is not None and g is not None), default=1.0)
                if name == "dry":
                    assert mesh in (0, 1, 2, 3) and depth < -0.15
                else:
                    assert mesh == 7
                    assert {
                        "shore": 0.019 < depth < 0.078 and nearest < -0.02,
                        "independent_shallow": 0.019 < depth < 0.10 and nearest > 0.02,
                        "deep": depth > 0.25,
                    }[name], (name, center, depth, nearest)
                depths.append(depth)
                dry.append(nearest)
        results[name] = dict(center=center, primary_hits=len(depths),
                             vertical_depth=limits(depths), minimum_neighbor=limits(dry))
    return results


def linear(p, w, h):
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-threads", "1", "-i", str(p),
                                    "-pix_fmt", "gbrpf32le", "-f", "rawvideo",
                                    "-threads:v", "1", "pipe:1"])
    gbr = np.frombuffer(raw, dtype="<f4").reshape(3, h, w)
    rgb = gbr[[2, 0, 1]].transpose(1, 2, 0)
    assert np.isfinite(rgb).all() and np.min(rgb) >= 0
    return rgb


def trace(exe, work, scene, dest, profile, w=W, h=H, spp=SPP, extra=()):
    return call(exe, work, "trace", "--scene", scene, "--width", str(w), "--height", str(h),
                "--samples", str(spp), "--seed", str(SEED), "--exr", "--out", dest, *profile, *extra)


def backface_control(exe, work):
    source = Path(__file__).resolve().parent.parent / "examples/island.scene.json"
    scene = json.loads(source.read_text())
    scene["objects"][1]["geometry"].update(size=8.0, amplitude=0.39)
    scene["camera"] = dict(eye=[-4.75, 0.374182754, -3.6],
                           target=[-3.948718, 0.048360, -2.410256], fov_y_deg=8.0)
    (work / "backface.json").write_text(json.dumps(scene))
    call(exe, work, "export", "--scene", "backface.json", "--out", "backface.glb")
    triangles, labels, ground, water = decode_geometry(work / "backface.glb")
    assert scene["camera"]["eye"][1] > triangles[labels == 7, :, 1].max()
    view = RayOracle(scene["camera"], triangles, labels)
    # Camera is above the highest vertex, but the rays enter from outside
    # the finite patch and hit its back. Depth and neighbor alone falsely
    # allow a coating on this real, explicitly open boundary.
    facing, depths, dry = [], [], []
    center = W // 2, H // 2
    count = 8
    for x, y in region(*center):
        for dx, dy in jitter(y * W + x)[:count]:
            mesh, p, side = view.nearest(x + dx, y + dy)
            q = p[[0, 2]]
            d = water(q) - ground(q)
            probes = [(water(q + step), ground(q + step)) for step in OFFSETS]
            n = min(w - g for w, g in probes if w is not None and g is not None)
            assert mesh == 7 and side > .50 and .006 < d < .12 and n < -.01, (mesh, side, d, n)
            facing.append(side)
            depths.append(d)
            dry.append(n)
    profile = ("--water-optics", "ocean")
    trace(exe, work, "backface.json", "backface-clear.exr", profile, spp=count)
    trace(exe, work, "backface.json", "backface-foam.exr", (*profile, "--shore-foam", "island"), spp=count)
    a = linear(work / "backface-clear.exr", W, H)
    b = linear(work / "backface-foam.exr", W, H)
    changed = sum(a[y, x].tobytes() != b[y, x].tobytes() for x, y in region(*center))
    assert changed == 0, f"coating visible on the air-to-back transition: {changed}/9 pixels"
    return dict(center=center, primary_hits=len(facing), facing=limits(facing),
                vertical_depth=limits(depths), minimum_neighbor=limits(dry), unchanged_pixels=9)


def run(exe, baseline, work):
    source = Path(__file__).resolve().parent.parent / "examples/island.scene.json"
    scene = json.loads(source.read_text())
    clear = ("--water-optics", "ocean")
    foam = (*clear, "--shore-foam", "island")
    results = {}
    for i in range(2):
        if i:
            scene["camera"]["eye"] = [8.3, 6.1, -9.2]
        name = f"view-{i}"
        baked = f"{name}.glb"
        path = f"{name}.json"
        (work / path).write_text(json.dumps(scene))
        # On RED the actual new path must fail before geometry/Python checks.
        new = trace(exe, work, path, f"{name}-foam.exr", foam)
        old = trace(exe, work, path, f"{name}-clear.exr", clear)
        assert "shore_foam" not in old
        assert new["shore_foam"]["island"] == "island"
        assert new["water_optics"] == old["water_optics"] and new["geometry"] == old["geometry"]
        assert new["traced_samples"] == old["traced_samples"] == W * H * SPP
        assert 116760 <= new["tracer_bytes"] - old["tracer_bytes"] < 120000
        call(exe, work, "export", "--scene", path, "--out", baked)
        info = check_geometry(work / baked, scene["camera"], ROIS[i])
        a = linear(work / f"{name}-clear.exr", W, H)
        b = linear(work / f"{name}-foam.exr", W, H)
        for control, center in ROIS[i].items():
            pair = [(a[y, x], b[y, x]) for x, y in region(*center)]
            if control == "shore":
                delta = np.mean([r - l for l, r in pair], axis=0)
                assert float(delta @ np.array([.2126, .7152, .0722])) > 0.035, (i, delta)
                info[control]["rgb_delta"] = delta.tolist()
            else:
                assert all(l.tobytes() == r.tobytes() for l, r in pair), (i, control)
                info[control]["unchanged_pixels"] = 9
        if baseline:
            trace(baseline, work, path, f"{name}-prior.exr", clear)
            assert (work / f"{name}-prior.exr").read_bytes() == (work / f"{name}-clear.exr").read_bytes()
        results[name] = dict(camera=scene["camera"], rois=info, extra_owned_bytes=new["tracer_bytes"]-old["tracer_bytes"])

    scene["light"]["intensity"] = 0
    (work / "dark.json").write_text(json.dumps(scene))
    trace(exe, work, "dark.json", "dark.exr", foam, 48, 32, 4, ("--sky-strength", "0"))
    assert not linear(work / "dark.exr", 48, 32).any(), "foam must not emit light"
    scene["light"]["intensity"] = 4.15
    scene["objects"][0]["position"][1] = -6.0
    (work / "submerged.json").write_text(json.dumps(scene))
    trace(exe, work, "submerged.json", "submerged-clear.exr", clear, 48, 32, 5)
    trace(exe, work, "submerged.json", "submerged-foam.exr", foam, 48, 32, 5)
    assert (work / "submerged-clear.exr").read_bytes() == (work / "submerged-foam.exr").read_bytes()
    results["open_edge_backface_negative"] = backface_control(exe, work)
    # Full regular no-optics/native parity in addition to the two optical EXRs.
    if baseline:
        for op, ext, extra in [
            ("render", "png", ["--width","39","--height","27"]),
            ("trace", "png", ["--width","39","--height","27","--samples","4","--seed","61"]),
            ("export", "glb", []), ("export", "obj", []),
        ]:
            cur, prior = f"base-{op}.{ext}", f"prior-{op}.{ext}"
            call(exe, work, op, "--preset", "island", *extra, "--out", cur)
            call(baseline, work, op, "--preset", "island", *extra, "--out", prior)
            assert (work / cur).read_bytes() == (work / prior).read_bytes(), (op, ext)
            results[cur] = file_hash(work / cur)
    print(json.dumps(results, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exe", type=lambda s: Path(s).resolve())
    p.add_argument("--baseline", type=lambda s: Path(s).resolve())
    p.add_argument("--proof-dir", type=lambda s: Path(s).resolve())
    a = p.parse_args()
    if a.proof_dir:
        a.proof_dir.mkdir(parents=True, exist_ok=True)
        run(a.exe, a.baseline, a.proof_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="rozz-shore-check-") as d:
            run(a.exe, a.baseline, Path(d))


if __name__ == "__main__":
    main()
