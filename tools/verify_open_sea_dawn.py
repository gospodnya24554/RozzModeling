#!/usr/bin/env python3
"""Read actual GLB wave facets and independently check CPU solar reflections."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile


SOURCE = Path(__file__).resolve().parents[1] / "examples" / "open-sea-dawn.scene.json"
REVERSE = {"eye": [-22.0, 2.35, -57.0], "target": [-18.0, -0.2, -90.0], "fov_y_deg": 31.0}
ID = "open-sea"
N = 80
W, H, SPP, SEED = 160, 96, 64, 641
SUN = 1.2  # radius in degrees; deliberately artistic, not radiometric calibration
TECH_SUN_INTENSITY = .18
MASK64 = (1 << 64) - 1
AIR_WATER_IOR = 1.333
MARGIN = .075
UP = (0., 1., 0.)


def call(*args):
    c = subprocess.run([str(x) for x in args], capture_output=True, timeout=120)
    if c.returncode:
        raise RuntimeError(f"{args[0]} exited {c.returncode}: {c.stderr[-3000:].decode(errors='replace')}")
    return c.stdout


def sha(data):
    return hashlib.sha256(data).hexdigest()


def emit(path, value):
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n", encoding="utf-8")
    return path


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def mul(a, k):
    return tuple(x*k for x in a)


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])


def unit(a):
    return mul(a, 1./math.hypot(*a))


def angle_deg(a, b):
    return math.degrees(math.atan2(math.hypot(*cross(a, b)), dot(a, b)))


def read_native():
    assert SOURCE.is_file(), "the separate open-sea reference is missing"
    s = json.loads(SOURCE.read_bytes())
    assert s.keys() == {"version", "camera", "light", "objects"} and s["version"] == 1
    o, = s["objects"]
    assert o.keys() == {"id", "geometry", "position", "material"} and o["id"] == ID
    assert o["geometry"] == {"kind": "water", "size": 288., "resolution": N, "amplitude": .72}
    assert o["position"] == [0., 0., -104.] and s["light"]["intensity"] == .006
    assert math.dist(s["camera"]["eye"], REVERSE["eye"]) > 50.
    sun = unit(s["light"]["direction"])
    front = [unit(sub(v["target"], v["eye"])) for v in (s["camera"], REVERSE)]
    assert angle_deg(*front) > 12. and dot(cross(front[0], sun), UP) * dot(cross(front[1], sun), UP) < 0.
    return s


def load_glb(raw):
    magic, version, length, jlen, jtag = struct.unpack_from("<IIIII", raw)
    assert (magic, version, length, jtag) == (0x46546c67, 2, len(raw), 0x4e4f534a)
    j = json.loads(raw[20:20+jlen])
    blen, btag = struct.unpack_from("<II", raw, 20+jlen)
    bottom = 28 + jlen
    assert btag == 0x004e4942 and bottom + blen == len(raw)
    assert j["nodes"] == [{"mesh": 0}] and len(j["meshes"]) == 1
    assert not any(k in j for k in ("images", "textures", "skins", "animations", "cameras", "extensions"))
    p, = j["meshes"][0]["primitives"]
    assert p.get("mode", 4) == 4 and set(p["attributes"]) == {"NORMAL", "POSITION"}

    def access(i, typ, fmts):
        a = j["accessors"][i]
        v = j["bufferViews"][a["bufferView"]]
        assert a["type"] == typ and v.get("buffer", 0) == 0 and a.get("normalized", False) is False
        layout = struct.Struct(fmts[a["componentType"]])
        stride = v.get("byteStride", layout.size)
        offset = a.get("byteOffset", 0)
        start = bottom + v.get("byteOffset", 0) + offset
        assert offset + (a["count"] - 1) * stride + layout.size <= v["byteLength"]
        assert start + (a["count"] - 1) * stride + layout.size <= len(raw)
        return [layout.unpack_from(raw, start + row*stride) for row in range(a["count"])]

    points = access(p["attributes"]["POSITION"], "VEC3", {5126: "<fff"})
    normals = access(p["attributes"]["NORMAL"], "VEC3", {5126: "<fff"})
    index = [v for v, in access(p["indices"], "SCALAR", {5123: "<H", 5125: "<I"})]
    assert len(points) == len(normals) == (N+1)**2 and len(index) == 6*N*N and set(index) == set(range(len(points)))
    assert all(all(map(math.isfinite, p)) for p in points)
    assert all(abs(math.hypot(*n)-1.) < 2e-6 and n[1] > .90 for n in normals)
    return points, list(zip(index[::3], index[1::3], index[2::3]))


class Sheet:
    """Intersection of the actual exported triangles, in their verified finite XZ cells."""
    def __init__(self, raw, is_flat):
        points, indices = self.geometry = load_glb(raw)
        self.x, self.z = (sorted({p[k] for p in points}) for k in (0, 2))
        self.y = (min(p[1] for p in points), max(p[1] for p in points))
        assert len(self.x) == len(self.z) == N + 1
        assert (self.x[0], self.x[-1], self.z[0], self.z[-1]) == (-144., 144., -248., 40.)
        if is_flat:
            assert self.y == (0., 0.)
        else:
            assert -.72 <= self.y[0] < -.60 < .60 < self.y[1] <= .72
        xi = {v:i for i,v in enumerate(self.x)}
        zi = {v:i for i,v in enumerate(self.z)}
        assert len({(p[0], p[2]) for p in points}) == len(points)
        self.cells = defaultdict(list)
        self.tris = []
        edges = Counter()
        tilt = 0
        for a, b, c in indices:
            p, q, r = points[a], points[b], points[c]
            xx, zz = {xi[v[0]] for v in (p, q, r)}, {zi[v[2]] for v in (p, q, r)}
            assert len(xx) == len(zz) == 2 and max(xx)-min(xx) == max(zz)-min(zz) == 1
            u, v = sub(q, p), sub(r, p)
            n = unit(cross(u, v))
            assert n[1] > .90
            tilt += angle_deg(n, UP) > 1.
            tri = (p, u, v, n)
            self.tris.append(tri)
            self.cells[min(xx), min(zz)].append(tri)
            edges.update(((a, b), (b, c), (c, a)))
        assert len(self.cells) == N*N and all(len(v) == 2 for v in self.cells.values())
        assert all(v == 1 for v in edges.values())
        boundary = [(a,b) for a,b in edges if (b,a) not in edges]
        assert len(boundary) == 4*N
        for a,b in boundary:
            p,q = points[a],points[b]
            assert p[0] == q[0] in (self.x[0],self.x[-1]) or p[2] == q[2] in (self.z[0],self.z[-1])
        assert (tilt == 0) if is_flat else (tilt > N*N)
        self.info = {"vertices": len(points), "triangles": len(indices), "tilt_over_one_deg": tilt,
                     "boundary_edges": len(boundary), "heights": self.y,
                     "sha256": sha(raw)}

    @staticmethod
    def tri_hit(tri, o, d, lo=0., hi=math.inf):
        p, u, v, n = tri
        dd = cross(d, v)
        det = dot(u, dd)
        if abs(det) < 1e-13:
            return None
        w = sub(o, p)
        p0 = dot(w, dd)/det
        q0 = dot(d, cross(w, u))/det
        edgemargin = min(p0, q0, 1.-p0-q0)
        t = dot(v, cross(w, u))/det
        if edgemargin >= -1e-9 and t > 1e-7 and lo-1e-8 <= t <= hi+1e-8:
            return (t, n, edgemargin)
        return None

    def nearest(self, o, d):
        lo, hi = 1e-7, math.inf
        for p, q, (a,b) in zip(o, d, ((self.x[0],self.x[-1]), self.y, (self.z[0],self.z[-1]))):
            if abs(q) < 1e-13:
                if not a <= p <= b:
                    return None
            else:
                t, s = sorted(((a-p)/q, (b-p)/q))
                lo, hi = max(lo,t), min(hi,s)
        if lo > hi + 1e-9:
            return None
        near = add(o, mul(d, lo + 1e-9))
        x, z = [min(N-1, max(0,bisect_right(axis, near[k])-1))
                for axis,k in ((self.x,0),(self.z,2))]
        dx, dz = (1 if d[k] > 0 else -1 for k in (0,2))
        for _ in range(2*N + 1):
            if not (0 <= x < N and 0 <= z < N):
                return None
            tx = (self.x[x+(dx>0)]-o[0])/d[0] if abs(d[0]) > 1e-13 else math.inf
            tz = (self.z[z+(dz>0)]-o[2])/d[2] if abs(d[2]) > 1e-13 else math.inf
            depart = min(hi,tx,tz)
            hits = [h for tri in self.cells[x,z] if (h := self.tri_hit(tri,o,d,lo,depart)) is not None]
            if hits:
                return min(hits,key=lambda h:h[0])
            if depart >= hi:
                return None
            if tx <= tz + 1e-10:
                x += dx
            if tz <= tx + 1e-10:
                z += dz
            lo = depart
        raise AssertionError("ray exceeded the complete finite grid traversal")


class View:
    def __init__(self, camera):
        self.eye = camera["eye"]
        self.f = unit(sub(camera["target"], self.eye))
        self.x = unit(cross(self.f, UP))
        self.y = cross(self.f, self.x)
        self.scale = 2*math.tan(math.radians(camera["fov_y_deg"])/2)/H

    def ray(self, p, q):
        return unit(add(add(self.f, mul(self.x,(p-W/2)*self.scale)),mul(self.y,(q-H/2)*self.scale)))

    def project(self, v):
        return (W/2 + dot(v,self.x)/dot(v,self.f)/self.scale,
                H/2 + dot(v,self.y)/dot(v,self.f)/self.scale)

    def horizontal_row(self):
        return H/2 - self.f[1]/self.y[1]/self.scale


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def primary_samples(px, py):
    # Independent reproduction of sample *positions* and branch draws only.
    # Geometry and the Fresnel law below are not copied from the Rust code.
    x = (SEED + (py*W+px)*0x9e3779b97f4a7c15) & MASK64
    x = ((x ^ (x>>30))*0xbf58476d1ce4e5b9) & MASK64
    x = ((x ^ (x>>27))*0x94d049bb133111eb) & MASK64
    x ^= x>>31

    def draw():
        nonlocal x
        bits = (((x>>18)^x)>>27) & 0xffffffff
        rot = x>>59
        rotated = ((bits>>rot)|(bits<<((32-rot)%32))) & 0xffffffff
        x = (x*6364136223846793005 + 1442695040888963407) & MASK64
        return (rotated>>8)*2**-24

    rx, ry = draw(), draw()
    for i in range(SPP):
        u = f32(rx + f32(f32(.7548777)*i))
        v = f32(ry + f32(f32(.5698403)*i))
        yield (u % 1., v % 1., draw())


def wave_test(sheet, eye, d, sun, u):
    h = sheet.nearest(eye,d)
    if h is None:
        return None
    t, n, edge = h
    ci = -dot(d,n)
    if ci <= 0. or edge < 1e-5:
        return None
    point = add(eye,mul(d,t))
    # Geometric law of reflection and textbook s/p Fresnel angle terms,
    # independent of the engine's normal-vector implementation.
    i = math.acos(min(1., ci))
    snell = math.asin(math.sin(i)/AIR_WATER_IOR)
    if i <= 1e-7:
        return None
    tangent = unit(add(d,mul(n,ci)))
    reflect = add(mul(tangent,math.sin(i)),mul(n,math.cos(i)))
    refract = sub(mul(tangent,math.sin(snell)),mul(n,math.cos(snell)))
    separation = angle_deg(reflect,sun)
    if abs(separation-SUN) < MARGIN:
        return None
    ss = math.sin(i-snell)/math.sin(i+snell)
    pp = ss*math.cos(i+snell)/math.cos(i-snell)
    fr = .5*(ss*ss+pp*pp)
    if abs(u-fr) < 1e-5:
        return None
    # A candidate cannot count if either continuation meets a second facet;
    # then membership of the *first* reflection's solar disk is insufficient.
    if sheet.nearest(add(point,mul(n,1e-6)),reflect) is not None:
        return None
    if sheet.nearest(sub(point,mul(n,1e-6)),refract) is not None:
        return None
    return (separation < SUN, fr, u < fr, separation, ci, point)


def probes(scene, wave, flat):
    view = View(scene["camera"])
    sun = unit(scene["light"]["direction"])
    assert view.eye[1] > wave.y[1] + .8
    sx, sy = map(round,view.project(sun))
    py0 = math.floor(view.horizontal_row())
    data = {}
    # Windows depend on geometry/camera only; EXRs are not read to choose pixels.
    # Four spaced points per control, each with every real 64-sample ray admissible.
    targets = {"wave_only": (True,False), "flat_only": (False,True), "both_dark": (False,False)}
    cells = {k: [] for k in targets}

    def classify(px,py,loc):
        dx,dy,u = loc
        d = view.ray(px+dx,py+dy)
        if angle_deg(d,sun) < SUN + MARGIN:
            return None
        a,b = [wave_test(sheet,view.eye,d,sun,u) for sheet in (wave,flat)]
        if a is None or b is None:
            return None
        return a,b

    for py in range(py0+4,py0+39):
        for px in range(sx-12,sx+13):
            m = classify(px,py,(.5,.5,.3))
            if m is None:
                continue
            hits = (m[0][0],m[1][0])
            key = next((k for k, want in targets.items() if want == hits), None)
            if key is None or len(cells[key]) == 4 or key == "both_dark" and abs(px-sx) < 6:
                continue
            safe = []
            for loc in primary_samples(px,py):
                p = classify(px,py,loc)
                if p is None or (p[0][0],p[1][0]) != hits:
                    break
                safe.append(p)
            if len(safe) == SPP:
                cells[key].append((px,py,safe))
        if all(len(v) == 4 for v in cells.values()):
            break
    for tag,points in cells.items():
        assert len(points) >= 2, (tag, "insufficient independently admissible pixels", len(points))
        stats = []
        for i in range(2):
            tests = [w[i] for _,_,samples in points for w in samples]
            values = [x[1] for x in tests] if targets[tag][i] else [0.]*len(tests)
            v = sum(values)/len(values)
            tolerance = 5.0*math.sqrt(sum(p*(1.-p) for p in values))/len(values)
            counts = [sum(x[i][2] and x[i][0] for x in samples) for _,_,samples in points]
            measured_estimator = sum(counts)/len(tests)
            assert abs(measured_estimator-v) <= tolerance + 1e-9, (tag,i,v,counts)
            stats.append({"separation_deg": [min(t[3] for t in tests),max(t[3] for t in tests)],
                          "expectation": v, "reflecting_paths": counts,
                          "min_hit_normal_cos": min(t[4] for t in tests)})
        data[tag] = {"coords": [[x,y] for x,y,_ in points], "ray_pairs": len(points)*SPP,
                     "wave": stats[0],"flat": stats[1]}

    direct = []
    for y in range(sy-1,sy+2):
        for x in range(sx-1,sx+2):
            rays = [view.ray(x+dx,y+dy) for dx,dy,_ in primary_samples(x,y)]
            if all(angle_deg(d,sun) < SUN-MARGIN and wave.nearest(view.eye,d) is None
                   and flat.nearest(view.eye,d) is None for d in rays):
                direct.append([x,y])
    assert len(direct) >= 4
    data["direct_sun"] = {"coords": direct,"ray_pairs": len(direct)*SPP}
    # Independent exhaustive fallback checks the finite-cell search on four
    # qualitatively different center rays per view, not just static topology.
    for x,y in (d["coords"][0] for d in data.values()):
        d = view.ray(x+.5,y+.5)
        for sheet in (wave,flat):
            hits = [h for tri in sheet.tris if (h := sheet.tri_hit(tri,view.eye,d)) is not None]
            nearest = sheet.nearest(view.eye,d)
            assert (nearest is None) == (not hits)
            if hits:
                assert abs(nearest[0] - min(q[0] for q in hits)) < 1e-8
    return data


def trace(exe, path, out, width, height, spp, *args):
    report = json.loads(call(exe,"trace","--scene",path,"--out",out,"--width",width,"--height",height,
                             "--samples",spp,"--seed",SEED,"--sun-angle",SUN,"--water-optics",ID,*args))
    assert report["backend"] == "path_trace_cpu" and report["traced_samples"] == width*height*spp
    assert report["water_optics"]["object"] == ID and not report["denoise"]
    return report["tracer_bytes"]


def exr(ffmpeg, path, w, h):
    raw = call(ffmpeg,"-v","error","-threads","1","-i",path,"-pix_fmt","gbrpf32le",
               "-f","rawvideo","-threads:v","1","pipe:1")
    v = struct.unpack(f"<{w*h*3}f",raw)
    assert all(math.isfinite(q) and q>=0 for q in v)
    size = w*h*4
    return v, sha(raw[2*size:]+raw[:2*size])  # planar R, G, B, float32 little-endian


def compare_exr(ffmpeg, scene, path, model, prediction):
    v, digest = exr(ffmpeg,path,W,H)
    radius = math.radians(SUN)
    solid_angle = 2*math.pi*(1.-math.cos(radius))
    normal_mean = .5*(1.+math.cos(radius))
    radiance = [c*scene["light"]["intensity"]/(solid_angle*normal_mean) for c in scene["light"]["color"]]
    observed = {}
    for tag,p in prediction.items():
        counts = [SPP]*len(p["coords"]) if tag == "direct_sun" else p[model]["reflecting_paths"]
        red = []
        for (x,y),amount in zip(p["coords"],counts,strict=True):
            rgb = [v[k*W*H+y*W+x] for k in (2,0,1)]
            for q, solar in zip(rgb,radiance,strict=True):
                assert abs(q - solar*amount/SPP) <= 2e-5*solar, (model,tag,x,y,rgb,amount,radiance)
                if amount == 0:
                    assert q == 0.
            red.append(rgb[0]/radiance[0])
        observed[tag] = sum(red)/len(red)
        if tag == f"{model}_only":
            assert observed[tag] > .35
    return {"normalized_red": observed, "linear_rgb_planar_f32le_sha256": digest}


def finish(exe, ffmpeg, path, work, label):
    width,height,spp = (360,216,56) if label == "hero" else (320,192,32)
    files = [work/f"{label}.png",work/f"{label}-repeat.png"]
    for out in files:
        trace(exe,path,out,width,height,spp,"--sky-strength",".83","--exposure",".28")
    assert files[0].read_bytes() == files[1].read_bytes()
    rgbs = [call(ffmpeg,"-v","error","-threads","1","-i",p,"-pix_fmt","rgb24",
                 "-f","rawvideo","-threads:v","1","pipe:1") for p in files]
    assert len(rgbs[0]) == width*height*3 and rgbs[0] == rgbs[1]
    assert len(set(zip(rgbs[0][::3],rgbs[0][1::3],rgbs[0][2::3]))) > 500
    return dict(size=[width,height], spp=spp, rays_per_frame=width*height*spp,
                png_sha256=sha(files[0].read_bytes()), rgb_sha256=sha(rgbs[0]))


def verify(exe, ffmpeg, work, phase):
    authored = read_native()
    data = {"seed": SEED, "sun_angle_deg": SUN, "views": {}}
    if phase == "preview":
        reverse = deepcopy(authored)
        reverse["camera"] = REVERSE
        reverse_path = emit(work/"reverse.scene.json",reverse)
        data["presentation_sun_intensity"] = authored["light"]["intensity"]
        for label,path in (("hero",SOURCE),("reverse",reverse_path)):
            data["views"][label] = finish(exe,ffmpeg,path,work,label)
        return data

    quality = json.loads(call(exe,"quality","--scene",SOURCE))
    assessment = quality["assessment"]
    summary = assessment["summary"]
    assert assessment["status"] == "clean" and summary["valid_faces"] == 2*N*N
    assert summary["welded_boundary_edges"] == 4*N and summary["closed_welded_meshes"] == 0
    data["generated_geometry_bytes"] = quality["geometry"]["buffer_bytes"]
    data["control_size"],data["control_spp"] = [W,H],SPP
    data["technical_sun_intensity"] = TECH_SUN_INTENSITY
    # Do not couple the solar-control scale to the presentation's tone.
    scene = deepcopy(authored)
    scene["light"]["intensity"] = TECH_SUN_INTENSITY
    wave_path = emit(work/"hero-solar.scene.json",scene)
    flat_scene = deepcopy(scene)
    flat_scene["objects"][0]["geometry"]["amplitude"] = 0.
    flat_path = emit(work/"hero-flat.scene.json",flat_scene)
    reverse = deepcopy(scene)
    reverse["camera"] = REVERSE
    reverse_path = emit(work/"reverse.scene.json",reverse)
    reverse_flat = deepcopy(reverse)
    reverse_flat["objects"][0]["geometry"]["amplitude"] = 0.
    reverse_flat_path = emit(work/"reverse-flat.scene.json",reverse_flat)
    configurations = (("hero",scene,wave_path,flat_path),("reverse",reverse,reverse_path,reverse_flat_path))
    geometry_hashes = {}
    for label,shot,path,flat_shot in configurations:
        products = []
        for s, model in ((path, "wave"),(flat_shot,"flat")):
            out = work/f"{label}-{model}.glb"
            export_source = SOURCE if (label,model) == ("hero","wave") else s
            call(exe,"export","--scene",export_source,"--out",out)
            raw = out.read_bytes()
            assert len(raw) < 350_000
            if label == "hero":
                geometry_hashes[model] = sha(raw)
            else:
                assert geometry_hashes[model] == sha(raw)
            products.append(Sheet(raw,model == "flat"))
        wave,flat = products
        assert wave.geometry[1] == flat.geometry[1]
        assert [p[::2] for p in wave.geometry[0]] == [p[::2] for p in flat.geometry[0]]
        prediction = probes(shot,wave,flat)
        data["views"][label] = {"wave_glb": wave.info, "flat_glb": flat.info, "rays": prediction}
        if phase == "geometry":
            continue
        for src, model in ((path,"wave"),(flat_shot,"flat")):
            name = work/f"{label}-{model}.exr"
            counted_bytes = trace(exe,src,name,W,H,SPP,"--sky-strength","0","--exr")
            values = compare_exr(ffmpeg,shot,name,model,prediction)
            data["views"][label][model] = {"tracer_capacity_bytes": counted_bytes, **values}
    if phase == "proof":
        dark = deepcopy(scene)
        dark["light"]["intensity"] = 0.
        path = emit(work/"hero-dark.scene.json",dark)
        out = work/"hero-dark.exr"
        trace(exe,path,out,W,H,4,"--sky-strength","0","--exr")
        value, digest = exr(ffmpeg,out,W,H)
        assert max(value) == 0.
        data["no_light"] = {"max_linear_rgb": 0., "linear_rgb_planar_f32le_sha256": digest}
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine",type=lambda s: Path(s).resolve())
    p.add_argument("--ffmpeg",default="ffmpeg")
    p.add_argument("--phase",choices=("geometry","proof","preview"),default="proof")
    p.add_argument("--proof-dir",type=lambda s: Path(s).resolve())
    a = p.parse_args()
    if a.proof_dir:
        a.proof_dir.mkdir(parents=True,exist_ok=True)
        result = verify(a.engine,a.ffmpeg,a.proof_dir,a.phase)
    else:
        with tempfile.TemporaryDirectory(prefix="rozz-open-sea-") as work:
            result = verify(a.engine,a.ffmpeg,Path(work),a.phase)
    print(json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True))
