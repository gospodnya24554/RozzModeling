#!/usr/bin/env python3
"""Emit the fixed-seed, dependency-free Dense Forest native reference to stdout."""
import json
import math
import random
import sys


SEED = 0x7A10_2016
Z0, STEP, ROWS = -32.0, 2.0, 24
LEFT, RIGHT = 15, 14
MARGIN = 23.0
STRIDE = LEFT + RIGHT + 2


def point(x, y, z):
    return [round(v, 6) for v in (x, y, z)]


def path_center(z):
    return 1.25 * math.sin(z * .117 + .45) + .42 * math.sin(z * .29 - .28)


def half_width(z):
    return 1.03 + .11 * math.sin(z * .16)


def height(x, z):
    return (.54 * math.sin(.14 * x + .09 * z) + .49 * math.cos(.15 * z - .056 * x)
            + .23 * math.sin(.31 * x - .24 * z)
            + 1.15 * math.exp(-((x + 10.) / 12.) ** 2 - ((z + 17.) / 14.) ** 2)
            + .59 * math.exp(-((x - 15.) / 11.) ** 2 - ((z + 6.) / 10.) ** 2))


def triangulate_grid():
    positions, forest, trail = [], [], []
    for j in range(ROWS + 1):
        z = Z0 + STEP * j
        left, right = path_center(z) - half_width(z), path_center(z) + half_width(z)
        banks = [-MARGIN + (left + MARGIN) * i / LEFT for i in range(LEFT + 1)]
        banks += [right + (MARGIN - right) * i / RIGHT for i in range(RIGHT + 1)]
        for x in banks:
            positions.append(point(x, height(x, z), z))
    for j in range(ROWS):
        for i in range(STRIDE - 1):
            a = j * STRIDE + i
            b, c, d = a + 1, a + STRIDE, a + STRIDE + 1
            (trail if i == LEFT else forest).extend((a, c, b, b, c, d))
    return positions, forest, trail


def sample_ground(positions, x, z):
    """Root against the quantized triangle mesh, not its continuous height recipe."""
    j = max(0, min(ROWS - 1, math.floor((z - Z0) / STEP)))
    for i in range(STRIDE - 1):
        a = j * STRIDE + i
        for ids in ((a, a + STRIDE, a + 1), (a + 1, a + STRIDE, a + STRIDE + 1)):
            p, q, r = (positions[k] for k in ids)
            det = (q[0] - p[0]) * (r[2] - p[2]) - (q[2] - p[2]) * (r[0] - p[0])
            v = ((x - p[0]) * (r[2] - p[2]) - (z - p[2]) * (r[0] - p[0])) / det
            w = ((q[0] - p[0]) * (z - p[2]) - (q[2] - p[2]) * (x - p[0])) / det
            if min(v, w, 1 - v - w) >= -1e-7:
                return p[1] + v * (q[1] - p[1]) + w * (r[1] - p[1])
    raise ValueError(f"({x}, {z}) is outside the authored ground")


def normal_field(positions, indices):
    acc = [[0., 0., 0.] for _ in positions]
    for i in range(0, len(indices), 3):
        a, b, c = indices[i:i + 3]
        ux, uy, uz = (positions[b][k] - positions[a][k] for k in range(3))
        vx, vy, vz = (positions[c][k] - positions[a][k] for k in range(3))
        n = (uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx)
        for j in (a, b, c):
            for k in range(3):
                acc[j][k] += n[k]
    return [point(*(v / math.hypot(*n) for v in n)) for n in acc]


def subset(positions, indices, normals):
    used = sorted(set(indices))
    rename = {u: i for i, u in enumerate(used)}
    return ([positions[u] for u in used], [rename[u] for u in indices], [normals[u] for u in used])


def loft(sides, rings, base, tip):
    """Closed vertical loft whose given rings wind from +X towards +Z."""
    positions = [p for ring in rings for p in ring] + [base, tip]
    bottom, top = len(positions) - 2, len(positions) - 1
    ix = []
    for s in range(sides):
        nxt = (s + 1) % sides
        ix.extend((bottom, s, nxt))
        for r in range(len(rings) - 1):
            a, b = r * sides + s, r * sides + nxt
            ix.extend((a, a + sides, b + sides, a, b + sides, b))
        last = (len(rings) - 1) * sides
        ix.extend((top, last + nxt, last + s))
    return positions, ix


def object_mesh(name, position, shade, mesh, roughness=.88, normals=None):
    g = {"kind": "mesh", "positions": mesh[0], "indices": mesh[1]}
    if normals is not None:
        g["normals"] = normals
    return {"id": name, "position": position, "geometry": g,
            "material": {"base_color": shade, "roughness": roughness, "metallic": 0.0}}


def color(rgb, scale):
    return [round(c * scale, 5) for c in rgb]


def tree_shape(species, rng):
    if species == "pine":
        height_ = rng.uniform(6.4, 11.7)
        spread = rng.uniform(.145, .225) * height_
        profile = ((.445, .25), (.49, .61), (.55, .88), (.62, .58), (.685, 1.),
                   (.75, .92), (.825, .81), (.895, .60), (.956, .31))
        green = (.072, .190, .101)
    else:
        height_ = rng.uniform(6.8, 12.1)
        spread = rng.uniform(.142, .202) * height_
        profile = ((.155, .27), (.192, 1.), (.267, .68), (.361, .87), (.443, .56),
                   (.536, .64), (.615, .39), (.748, .38), (.922, .12))
        green = (.054, .145, .081)
    phase, tilt = (rng.uniform(0., math.tau) for _ in range(2))
    lean_x, lean_z = rng.uniform(-.065, .065) * height_, rng.uniform(-.062, .062) * height_
    radius = height_ * rng.uniform(.017, .028)
    flair = rng.uniform(.78, 1.17)
    floor_shift = rng.uniform(-.023, .032)

    def stem(t):
        return lean_x * t**1.45, height_ * t, lean_z * t**1.42

    def ring(sides, t, rad, phase_, jagged):
        x, y, z = stem(t)
        rows = []
        for j in range(sides):
            angle = phase_ + math.tau * j / sides
            flutter = 1.0 + jagged * (.45 * math.sin(5. * angle + tilt) + .38 * math.sin(3. * angle + phase)
                                      + rng.uniform(-.48, .48))
            dy = (math.cos(2. * angle + tilt) * .00525 + rng.uniform(-.0048, .0048)) * height_ if jagged > .3 else 0.
            rows.append(point(x + math.cos(angle) * rad * flutter * flair, y + dy,
                              z + math.sin(angle) * rad * flutter / flair))
        return rows

    trunk = loft(8, [ring(8, t, radius * taper, phase, .11) for t, taper in
                     ((0., 1.27), (.10, .92), (.34, .71), (.64, .46), (.96, .15))],
                 point(0., -.025, 0.), point(*stem(.985)))
    crown_rings = [ring(12, t + floor_shift * (1 - t), spread * r * rng.uniform(.89, 1.09),
                        phase + .15 * math.sin(i * .91 + tilt), .46) for i, (t, r) in enumerate(profile)]
    crown = loft(12, crown_rings, point(*stem(profile[0][0] - .049 + floor_shift)), point(*stem(1.015)))
    bark = (.162, .091, .054) if species == "pine" else (.125, .085, .063)
    return trunk, crown, color(bark, rng.uniform(.69, 1.26)), color(green, rng.uniform(.69, 1.35))


def trees(ground, rng):
    types = ["pine"] * 40 + ["spruce"] * 40
    rng.shuffle(types)
    places = []
    result = []
    for row in range(8):
        for sign in (-1, 1):
            for col in range(5):
                for _ in range(48):
                    z = -28. + 5.15 * row + .70 * math.sin(col * .89 + row * .45) + rng.uniform(-1.43, 1.43)
                    x = path_center(z) + sign * (2.87 + 3.87 * col + .46 * math.sin(row * .69 + col)
                                                  + rng.uniform(-1.06, 1.06))
                    if all(math.hypot(x - a, z - b) >= 1.75 for a, b in places):
                        break
                else:
                    raise RuntimeError("fixed cell failed the minimum trunk spacing")
                index = len(places)
                places.append((x, z))
                species = types[index]
                loc = point(x, sample_ground(ground, x, z) - rng.uniform(.068, .098), z)
                trunk, crown, brown, green = tree_shape(species, rng)
                stem = f"tree-{index + 1:03d}-{species}"
                result.append(object_mesh(stem + "-trunk", loc, brown, trunk, .94))
                result.append(object_mesh(stem + "-crown", loc, green, crown))
    return result


def scatter(ground, rng, kind, count, palette):
    positions, indices = [], []
    sides = 6
    for _ in range(count):
        z = rng.uniform(-23., 13.8)
        x = path_center(z) + rng.choice((-1., 1.)) * (half_width(z) + rng.uniform(.20, 4.8))
        y = sample_ground(ground, x, z) - .043
        phase = rng.uniform(0., math.tau)
        scale = rng.uniform(.12, .51) if kind == "stones" else rng.uniform(.28, .72)
        profile = ((.012, .65), (.17, .92), (.40, .71)) if kind == "stones" else ((.02, .55), (.28, 1.0), (.67, .63))
        ring_rows = []
        for h, rad in profile:
            row = []
            for j in range(sides):
                a = phase + j * math.tau / sides
                wobble = rng.uniform(.82, 1.13)
                row.append(point(x + scale * math.cos(a) * rad * wobble, y + h * scale,
                                 z + scale * math.sin(a) * rad * wobble))
            ring_rows.append(row)
        verts, tris = loft(sides, ring_rows, point(x, y, z), point(x, y + scale * (profile[-1][0] + .08), z))
        indices.extend(i + len(positions) for i in tris)
        positions.extend(verts)
    return object_mesh("forest-" + kind, [0, 0, 0], palette, (positions, indices), .97)


def scene():
    rng = random.Random(SEED)
    coords, floor, path = triangulate_grid()
    norms = normal_field(coords, floor + path)
    ground = []
    for name, palette, surface in (("forest-floor", (.118, .135, .069), floor),
                                   ("forest-path", (.226, .155, .088), path)):
        p, ix, nn = subset(coords, surface, norms)
        ground.append(object_mesh(name, [0, 0, 0], palette, (p, ix), .96, nn))
    z = 13.4
    x = path_center(z) + .13
    target_z, target_x = -11.2, path_center(-11.2) - .29
    eye = point(x, sample_ground(coords, x, z) + 1.65, z)
    aim = point(target_x, sample_ground(coords, target_x, target_z) + 2.36, target_z)
    objects = ground + trees(coords, rng)
    objects.append(scatter(coords, rng, "stones", 27, (.208, .194, .158)))
    objects.append(scatter(coords, rng, "understory", 36, (.097, .208, .083)))
    return {"version": 1, "camera": {"eye": eye, "target": aim, "fov_y_deg": 51.0},
            "light": {"direction": [-.66, .55, -.50], "color": [1., .91, .76], "intensity": 4.45},
            "objects": objects}


if __name__ == "__main__":
    sys.stdout.write(json.dumps(scene(), separators=(",", ":"), allow_nan=False) + "\n")
