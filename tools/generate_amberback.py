#!/usr/bin/env python3
"""Emit one original fixed creature study; not a creature-generation API."""
import json
import math
import sys

# Scene metres, Y up. The creature faces +Z. All surfaces are fixed authored
# sections; there is deliberately no random input, asset loader, or runtime rig.
JADE = ((.071, .245, .211), .46, 0.)
JADE_LIGHT = ((.116, .322, .272), .48, 0.)
UNDER = ((.033, .081, .075), .60, 0.)
DARK = ((.047, .123, .113), .54, 0.)
AMBER_PORT = ((.67, .27, .064), .43, 0.)
AMBER_NEAR = ((.76, .34, .079), .42, 0.)
BRONZE = ((.285, .084, .023), .48, 0.)
IVORY = ((.55, .435, .257), .44, 0.)
MINT = ((.278, .716, .519), .26, 0.)
MINT_LIGHT = ((.42, .825, .644), .24, 0.)
STONE = ((.106, .133, .142), .91, 0.)


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def mul(a, v):
    return tuple(x * v for x in a)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def norm(a):
    n = math.hypot(*a)
    if n < 1e-12:
        raise ValueError("vanishing authored direction")
    return mul(a, 1 / n)


def rounded(p):
    return tuple(0. if abs(v) < .0000005 else round(v, 6) for v in p)


def knots(*source):
    return [(p[:3], p[3], p[4]) for p in source]


def cat(a, b, c, d, t):
    return tuple(.5 * (2 * j + (k - i) * t + (2 * i - 5 * j + 4 * k - l) * t*t
                       + (-i + 3 * j - 3 * k + l) * t*t*t)
                 for i, j, k, l in zip(a, b, c, d))


def loft(profiles, sides, ref=(1., 0., 0.), refine=2, poles=None):
    centers, radii = [], []
    n = len(profiles)
    for i in range(n - 1):
        a, b, c, d = (profiles[min(n - 1, max(0, j))][0] for j in (i - 1, i, i + 1, i + 2))
        for j in range(refine):
            t = j / refine
            centers.append(cat(a, b, c, d, t))
            radii.append(tuple((1 - t) * x + t * y for x, y in zip(profiles[i][1:], profiles[i + 1][1:])))
    centers.append(profiles[-1][0])
    radii.append(profiles[-1][1:])
    pts, ix = [], []
    radial_u = ref
    for k, (c, radii_) in enumerate(zip(centers, radii)):
        t = norm(sub(centers[min(len(centers) - 1, k + 1)], centers[max(0, k - 1)]))
        u = sub(radial_u, mul(t, dot(radial_u, t)))
        if math.hypot(*u) < .10:
            axis = min(((1., 0, 0), (0, 1., 0), (0, 0, 1.)), key=lambda a: abs(dot(a, t)))
            u = sub(axis, mul(t, dot(axis, t)))
        radial_u = norm(u)
        v = cross(t, radial_u)
        ru, rv = radii_
        assert ru > 0 and rv > 0
        for s in range(sides):
            th = 2 * math.pi * s / sides
            pts.append(add(c, add(mul(radial_u, ru * math.cos(th)), mul(v, rv * math.sin(th)))))
    bottom, top = len(pts), len(pts) + 1
    pts.extend(poles if poles is not None else (centers[0], centers[-1]))
    extent = len(centers)
    last = (extent - 1) * sides
    for s in range(sides):
        b = (s + 1) % sides
        ix.extend((bottom, b, s))
        ix.extend((top, last + s, last + b))
        for k in range(extent - 1):
            a, c = k * sides + s, k * sides + b
            ix.extend((a, c, a + sides, c, c + sides, a + sides))
    return pts, ix, centers


def spheroid(center, size, sides=12, rings=6):
    x, y, z = center
    rx, ry, rz = size
    profile = []
    for k in range(1, rings + 1):
        a = math.pi * (k / (rings + 1.) - .5)
        profile.append(((x, y + ry * math.sin(a), z), rx * math.cos(a), rz * math.cos(a)))
    return loft(profile, sides, (1., 0., 0.), 1, ((x, y - ry, z), (x, y + ry, z)))


def mesh_obj(name, part, material, anchor):
    base, rough, metal = material
    pos, ix, _ = part
    local = [rounded(sub(p, anchor)) for p in pos]
    normals = [(0., 0., 0.) for _ in local]
    for i in range(0, len(ix), 3):
        ai, bi, ci = ix[i:i + 3]
        a, b, c = local[ai], local[bi], local[ci]
        face = cross(sub(b, a), sub(c, a))
        if math.hypot(*face) < 1e-9:
            raise ValueError(f"collapsed triangle in {name}")
        for k in (ai, bi, ci):
            normals[k] = add(normals[k], face)
    return {
        "id": name, "position": rounded(anchor),
        "geometry": {"kind": "mesh", "positions": local, "indices": ix,
                     "normals": [rounded(norm(n)) for n in normals]},
        "material": {"base_color": base, "roughness": rough, "metallic": metal},
    }


def amberback():
    objects = []

    def place(name, anchor, profiles, material, sides=14, ref=(1., 0., 0.), refine=2):
        part = loft(profiles, sides, ref, refine)
        objects.append(mesh_obj(name, part, material, anchor))
        return part

    place("thorax", (0., .99, .07), knots(
        (.02, .91, -1.18, .125, .12), (.01, .95, -.96, .39, .27),
        (-.01, .99, -.67, .62, .35), (-.015, 1.01, -.28, .76, .40),
        (.005, 1.01, .09, .78, .395), (.024, 1.03, .43, .70, .35),
        (.03, 1.06, .75, .56, .30), (.018, 1.08, 1.01, .38, .255),
        (.012, 1.1, 1.21, .15, .14)), JADE, 22)
    place("keel", (0., .77, -.11), knots(
        (0, .86, -1.08, .13, .10), (-.01, .78, -.66, .48, .22),
        (0, .75, -.12, .64, .245), (.02, .79, .42, .57, .25),
        (.02, .91, .94, .27, .15)), UNDER, 14)
    for i, (z, y, w, length) in enumerate([
        (.62, 1.298, .43, .245), (.18, 1.355, .475, .255),
        (-.26, 1.356, .43, .25), (-.67, 1.31, .34, .229),
    ]):
        place(f"axial-scute-{i + 1}", (0., y, z), knots(
            (0., y-.035, z-length, .29*w, .05),
            (0., y, z-length*.42, .85*w, .105),
            (0., y+.01, z+length*.32, w, .106),
            (0., y-.012, z+length, .35*w, .059)), JADE_LIGHT if i != 2 else JADE, 12)

    place("head", (.02, 1.14, 1.40), knots(
        (.016, 1.108, .96, .18, .146), (.019, 1.14, 1.18, .318, .24),
        (.025, 1.145, 1.44, .422, .252), (.031, 1.114, 1.64, .391, .217),
        (.03, 1.06, 1.826, .287, .161), (.035, 1.034, 2.0, .16, .115),
        (.034, 1.044, 2.086, .085, .078)), DARK, 18)
    for s in (-1, 1):
        k = "port" if s < 0 else "star"
        place(f"mandible-{k}", (s*.195, .99, 1.77), knots(
            (s*.23, .95, 1.46, .144, .092), (s*.286, .937, 1.69, .118, .083),
            (s*.238, .926, 1.92, .084, .065), (s*.137, .955, 2.095, .032, .034)), UNDER, 12)
        place(f"antenna-horn-{k}", (s*.265, 1.23, 1.58), knots(
            (s*.252, 1.232, 1.57, .117, .11),
            (s*.337, 1.333 if s < 0 else 1.375, 1.708, .088, .078),
            (s*.46, 1.44 if s < 0 else 1.488, 1.89, .061, .053),
            (s*.59, 1.52 if s < 0 else 1.59, 2.08, .039, .032),
            (s*(.628 if s < 0 else .65), 1.59 if s < 0 else 1.67, 2.25, .021, .021),
            (s*(.623 if s < 0 else .646), 1.612 if s < 0 else 1.705, 2.30, .010, .010)),
            IVORY, 10)
        for eye, (x, y, z, size) in enumerate([
            (.383, 1.164, 1.547, (.086, .072, .092)),
            (.326, 1.141, 1.705, (.070, .053, .063)),
        ]):
            c = (s*x + .026, y, z)
            objects.append(mesh_obj(f"eye-{k}-{eye+1}", spheroid(c, size, 10, 5),
                                    MINT if eye else MINT_LIGHT, c))

    wings = {
        "port": knots(
            (-.255, 1.255, .383, .245, .097), (-.444, 1.475, .196, .558, .099),
            (-.733, 1.724, -.013, .702, .088), (-1.036, 1.908, -.327, .643, .072),
            (-1.299, 2.002, -.661, .463, .056), (-1.493, 2.044, -.897, .232, .042),
            (-1.56, 2.05, -1.107, .053, .023)),
        "star": knots(
            (.261, 1.267, .432, .256, .102), (.467, 1.554, .199, .579, .105),
            (.752, 1.819, -.055, .733, .096), (1.017, 2.036, -.394, .665, .075),
            (1.281, 2.164, -.721, .486, .059), (1.444, 2.207, -.985, .229, .038),
            (1.497, 2.193, -1.211, .055, .023)),
    }
    for k, p in wings.items():
        blade = place(f"dorsal-blade-{k}", p[0][0], p,
                      AMBER_PORT if k == "port" else AMBER_NEAR, 18, (0., 0., 1.))
        pts, _, centers = blade
        # The exterior ridges use the shell's own ring points, sunk by
        # a small amount instead of drawn as a detached decorative line.
        for j, ring_angle in enumerate(([3, 7] if k == "port" else [11, 15])):
            curve = []
            for ring in range(1, len(centers)-1):
                q = pts[ring*18 + ring_angle]
                inset = add(mul(q, .988), mul(centers[ring], .012))
                radius = .035 - .018 * ring / len(centers)
                curve.append((inset, radius, radius))
            place(f"raised-seam-{k}-{j+1}", curve[0][0], curve, BRONZE, 6, (0., 1., 0.), 1)

    gait = {
        "port-fore": ((-.445,.91,.68),(-.94,1.055,.99),(-1.27,.80,1.15),(-1.41,.37,1.44),(-1.365,.085,1.565),(-1.37,.065,1.65)),
        "port-middle": ((-.60,.89,.08),(-1.09,.932,.19),(-1.49,.722,.16),(-1.63,.29,.138),(-1.651,.088,.115),(-1.65,.065,.197)),
        "port-hind": ((-.482,.852,-.668),(-.884,.932,-.9),(-1.19,.703,-1.144),(-1.31,.27,-1.42),(-1.355,.084,-1.49),(-1.349,.065,-1.414)),
        "star-fore": ((.462,.935,.69),(.923,1.087,.907),(1.286,.776,1.021),(1.439,.352,1.209),(1.405,.083,1.274),(1.393,.065,1.361)),
        "star-middle": ((.619,.893,.03),(1.133,.936,.10),(1.535,.724,.06),(1.686,.278,-.032),(1.672,.088,-.004),(1.662,.065,.087)),
        "star-hind": ((.49,.867,-.656),(.935,.907,-.902),(1.224,.634,-1.179),(1.327,.300,-1.433),(1.323,.120,-1.493),(1.315,.065,-1.503)),
    }
    radii = ((.226,.208),(.182,.168),(.166,.133),(.101,.084),(.084,.071),(.049,.052))
    for key, walk in gait.items():
        place(f"leg-{key}", walk[0], [(p, a, b) for p, (a,b) in zip(walk, radii)], JADE, 12,
              (0., 0., 1.))
        x, _, z = walk[-1]
        foot = (x,.065,z)
        objects.append(mesh_obj(f"foot-{key}", spheroid(foot, (.104,.065,.156), 10, 5), UNDER, foot))
        place(f"hook-{key}", foot, knots(
            (x,.071,z+.046,.082,.073), (x,.079,z+.124,.063,.061),
            (x*.994,.069,z+.193,.043,.047), (x*.986,.041,z+.235,.020,.024)),
            IVORY, 10, (1.,0.,0.))

    place("tail-stem", (.023,.924,-.935), knots(
        (.012,.945,-.903,.265,.212), (.036,.916,-1.226,.251,.200),
        (.055,.807,-1.626,.211,.156), (.012,.719,-1.985,.168,.134),
        (0.,.728,-2.278,.129,.108)), DARK, 16)
    for s in (-1, 1):
        k = "port" if s < 0 else "star"
        place(f"tail-fork-{k}", (s*.03,.732,-2.172), knots(
            (s*.044,.735,-2.136,.146,.136), (s*.148,.762,-2.421,.119,.103),
            (s*.343,.85,-2.67,.087,.083), (s*.489,.971 if s < 0 else 1.042,-2.891,.05,.055),
            (s*.589,1.06 if s < 0 else 1.17,-3.04,.025,.03),
            (s*.605,1.075 if s < 0 else 1.21,-3.113,.014,.014)), JADE_LIGHT, 14)
        place(f"tail-emblem-{k}", (s*.49,.98,-2.85), knots(
            (s*.401,.94 if s < 0 else .99,-2.77,.047,.042),
            (s*.514,1.005 if s < 0 else 1.092,-2.928,.036,.039),
            (s*.601,1.080 if s < 0 else 1.201,-3.089,.024,.021),
            (s*.617,1.08 if s < 0 else 1.222,-3.148,.010,.010)), IVORY, 10)

    place("stone-plinth", (0.,0.,-.30), knots(
        (0.,-.24,-.3,4.17,4.28),(0.,-.203,-.3,4.29,4.42),
        (0.,-.032,-.3,4.29,4.42),(0.,0.,-.3,4.17,4.28)), STONE, 32, refine=1)
    scene = {
        "version": 1,
        "camera": {"eye": [6., 3.45, 6.8], "target": [0., .9, -.35], "fov_y_deg": 27.0},
        "light": {"direction": [-.42,.76,.56], "color": [1.,.91,.78], "intensity": 3.3},
        "objects": objects,
    }
    return scene


def main():
    scene = amberback()
    meshes = [o["geometry"] for o in scene["objects"]]
    assert len(meshes) <= 48 and sum(len(g["positions"]) for g in meshes) <= 5000
    assert sum(len(g["indices"]) // 3 for g in meshes) <= 9500
    encoded = json.dumps(scene, separators=(",", ":"), ensure_ascii=True, allow_nan=False) + "\n"
    assert len(encoded) <= 512 * 1024
    sys.stdout.write(encoded)


if __name__ == "__main__":
    main()
