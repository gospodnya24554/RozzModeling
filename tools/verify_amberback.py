#!/usr/bin/env python3
"""Check the original static Amberback artifact, real CPU renders, and GLB."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


BASE = Path(__file__).resolve().parents[1]
SOURCE = BASE / "examples" / "amberback.scene.json"
W, H = 640, 360
REAR = {"eye": [6.2, 3.2, -7.2], "target": [0., .9, -.45], "fov_y_deg": 27.0}
LEGS = {f"{side}-{foot}" for side in ("port", "star") for foot in ("fore", "middle", "hind")}


def call(args):
    proc = subprocess.run([str(x) for x in args], capture_output=True, timeout=90)
    if proc.returncode:
        raise RuntimeError(f"{args[0]} exit {proc.returncode}: {proc.stderr[-3500:].decode(errors='replace')}")
    return proc.stdout


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def unit(a):
    m = math.hypot(*a)
    assert m > 0
    return tuple(x / m for x in a)


def triangles(ix):
    return zip(ix[0::3], ix[1::3], ix[2::3])


def bounds(vertices):
    lo, hi = zip(*[(min(c), max(c)) for c in zip(*vertices)])
    return [list(lo), list(hi)]


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def check_closed(positions, ix, label):
    assert set(ix) == set(range(len(positions))) and len(ix) % 3 == 0, label
    edges = Counter()
    volume = 0.
    for a, b, c in triangles(ix):
        p, q, r = positions[a], positions[b], positions[c]
        assert math.hypot(*cross(sub(q, p), sub(r, p))) > 1e-9, label
        edges.update(((a, b), (b, c), (c, a)))
        volume += dot(p, cross(q, r))
    assert volume > 0 and all(n == edges[(b, a)] == 1 for (a, b), n in edges.items()), label
    return volume / 6.


def check_native(data):
    s = json.loads(data)
    assert s["version"] == 1 and not s.get("images") and len(data) <= 512 * 1024
    ids = [x["id"] for x in s["objects"]]
    assert len(ids) == len(set(ids)) <= 48
    assert {x.removeprefix("leg-") for x in ids if x.startswith("leg-")} == LEGS
    assert {x.removeprefix("foot-") for x in ids if x.startswith("foot-")} == LEGS
    assert len([x for x in ids if x.startswith("eye-")]) == 4
    for part in ("dorsal-blade", "tail-fork", "antenna-horn"):
        assert {f"{part}-port", f"{part}-star"} <= set(ids)
    for o in s["objects"]:
        assert o.keys() == {"id", "position", "geometry", "material"}
        g = o["geometry"]
        assert g.keys() == {"kind", "positions", "indices", "normals"} and g["kind"] == "mesh"
        assert len(g["normals"]) == len(g["positions"])
        assert all(all(math.isfinite(v) for v in p) for p in g["positions"])
        assert all(abs(math.hypot(*n)-1) < 2e-6 for n in g["normals"])
        check_closed(g["positions"], g["indices"], o["id"])
    counts = {"meshes": len(ids),
              "vertices": sum(len(o["geometry"]["positions"]) for o in s["objects"]),
              "triangles": sum(len(o["geometry"]["indices"]) // 3 for o in s["objects"])}
    assert counts["vertices"] <= 5000 and counts["triangles"] <= 9500
    return s, counts


def glb_geometry(raw, scene):
    ident, version, length, jlen, jtag = struct.unpack_from("<IIIII", raw)
    assert (ident, version, length, jtag) == (0x46546c67, 2, len(raw), 0x4e4f534a)
    j = json.loads(raw[20:20+jlen])
    blen, btag = struct.unpack_from("<II", raw, 20+jlen)
    assert btag == 0x004e4942 and 28+jlen+blen == len(raw)
    assert not any(k in j for k in ("images", "textures", "skins", "animations"))
    assert j["nodes"] == [{"mesh": i} for i in range(len(scene["objects"]))]
    def read(i):
        a = j["accessors"][i]
        v = j["bufferViews"][a["bufferView"]]
        fmt = {5123: "H", 5125: "I", 5126: "f"}[a["componentType"]]
        k = {"VEC3": 3, "SCALAR": 1}[a["type"]]
        pack = struct.Struct("<" + fmt*k)
        stride = v.get("byteStride", pack.size)
        start = 28+jlen+v.get("byteOffset", 0)+a.get("byteOffset", 0)
        return [pack.unpack_from(raw, start+r*stride) for r in range(a["count"])]
    out = {}
    for i, (obj, m) in enumerate(zip(scene["objects"], j["meshes"], strict=True)):
        name = obj["id"]
        g = obj["geometry"]
        p, = m["primitives"]
        points = read(p["attributes"]["POSITION"])
        normals = read(p["attributes"]["NORMAL"])
        ix = [a[0] for a in read(p["indices"])]
        expected = [tuple(f32(f32(x)+f32(y)) for x,y in zip(P,obj["position"])) for P in g["positions"]]
        assert points == expected and ix == g["indices"], (i, name, "point/index parity")
        assert all(abs(math.hypot(*n)-1) < 3e-6 and dot(n, want) > .99998
                   for n,want in zip(normals,g["normals"],strict=True)), name
        mat = j["materials"][p["material"]]["pbrMetallicRoughness"]
        assert all(abs(a-b) < 1e-6 for a,b in zip(mat["baseColorFactor"][:3],obj["material"]["base_color"],strict=True))
        assert abs(mat["roughnessFactor"]-obj["material"]["roughness"]) < 1e-6
        assert abs(mat["metallicFactor"]-obj["material"]["metallic"]) < 1e-6
        check_closed(points, ix, name)
        out[name] = (points, ix)
    return out


def ray_distances(o, v, mesh):
    verts, ix = mesh
    hits = []
    for a, b, c in triangles(ix):
        p, q, r = verts[a], verts[b], verts[c]
        e1, e2 = sub(q,p), sub(r,p)
        u = cross(v,e2)
        det = dot(e1,u)
        if abs(det) < 1e-12:
            continue
        inv = 1/det
        off = sub(o,p)
        alpha = dot(off,u)*inv
        w = cross(off,e1)
        beta = dot(v,w)*inv
        t = dot(e2,w)*inv
        if alpha >= -1e-8 and beta >= -1e-8 and alpha+beta <= 1+1e-8 and t > 1e-6:
            if not any(abs(t-x) < 1e-7 for x in hits):
                hits.append(t)
    return hits


def check_contacts(scene, glb):
    parts = {o["id"]: o for o in scene["objects"]}
    eye_vector = unit((.387, .554, .736))
    depth = {}
    for k in sorted(LEGS):
        local = parts["leg-"+k]["position"]
        inside = ray_distances(local, eye_vector, glb["thorax"])
        assert len(inside) % 2 == 1, (k, "limb root detached")
        x, _, z = parts["foot-"+k]["position"]
        drop = min(ray_distances((x,2.,z),(0.,-1.,0.),glb["stone-plinth"]))
        assert abs(drop-2) < 1e-7, k
        toe = min(p[1] for p in glb["foot-"+k][0])
        assert abs(toe - (2-drop)) < .006, (k, toe, drop)
        depth[k] = round(toe-(2-drop),6)
    for k in ("port","star"):
        root = parts["dorsal-blade-"+k]["position"]
        assert len(ray_distances(root,eye_vector,glb["thorax"])) % 2 == 1, (k,"wing detached")
        junction = parts["tail-fork-"+k]["position"]
        assert len(ray_distances(junction,eye_vector,glb["tail-stem"])) % 2 == 1, (k,"tail detached")
    return depth


def project_silhouette(meshes, camera):
    """Independent triangle and reciprocal depth control, not color matching."""
    w, h = 160, 90
    eye = camera["eye"]
    f = unit(sub(camera["target"],eye))
    r = unit(cross(f,(0.,1.,0.)))
    down = cross(f,r)
    s = 2*math.tan(math.radians(camera["fov_y_deg"])/2)/h
    depth = [0.]*(w*h)
    hit = [""]*(w*h)
    def edge(a,b,x,y):
        return (b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0])
    for name,(points,ix) in meshes.items():
        screen=[]
        for p in points:
            rel=sub(p,eye)
            z=dot(f,rel)
            assert z>0.01
            screen.append((w*.5+dot(r,rel)/(s*z),h*.5+dot(down,rel)/(s*z),1./z))
        for a,b,c in triangles(ix):
            p,q,rp=screen[a],screen[b],screen[c]
            orient=edge(p,q,rp[0],rp[1])
            if abs(orient)<1e-10:
                continue
            for y in range(max(0,math.floor(min(p[1],q[1],rp[1]))),
                           min(h,math.ceil(max(p[1],q[1],rp[1])))):
                for x in range(max(0,math.floor(min(p[0],q[0],rp[0]))),
                               min(w,math.ceil(max(p[0],q[0],rp[0])))):
                    u=edge(q,rp,x+.5,y+.5)/orient
                    v=edge(rp,p,x+.5,y+.5)/orient
                    t=1-u-v
                    if min(u,v,t)<-1e-8:
                        continue
                    j=y*w+x
                    z=u*p[2]+v*q[2]+t*rp[2]
                    if z>depth[j]:
                        depth[j],hit[j]=z,name
    pix=[(i%w,i//w) for i,t in enumerate(hit) if t and t!="stone-plinth"]
    bounds_=(min(x for x,y in pix),min(y for x,y in pix),max(x for x,y in pix),max(y for x,y in pix))
    assert len(pix)>1300 and all((bounds_[0]>=8,bounds_[1]>=6,bounds_[2]<w-8,bounds_[3]<h-6))
    return Counter(t for t in hit if t and t!="stone-plinth"), bounds_


BLENDER = r'''
import bmesh, bpy, json, sys
from mathutils import Vector
from mathutils.bvhtree import BVHTree
source=json.load(open(sys.argv[-1]))
startup_images = {(i.name, i.source) for i in bpy.data.images}
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
bpy.ops.import_scene.gltf(filepath=sys.argv[-2])
meshes=[o for o in bpy.context.scene.objects if o.type=="MESH"]
assert len(meshes)==len(source["objects"])
assert {(i.name, i.source) for i in bpy.data.images} == startup_images
roots={o["id"]: o["position"] for o in source["objects"] if o["id"].startswith("foot-")}
all_verts, parts, polygons=[], [], 0
for o in meshes:
    verts=[o.matrix_world@v.co for v in o.data.vertices]
    xyz=[(p.x,p.z,-p.y) for p in verts]
    all_verts.extend(xyz)
    faces=[tuple(p.vertices) for p in o.data.polygons]
    assert len(faces)>0 and all(len(f)==3 for f in faces)
    polygons+=len(faces)
    b=bmesh.new()
    b.from_mesh(o.data)
    assert all(e.is_manifold for e in b.edges) and b.calc_volume(signed=True)>0
    b.free()
    parts.append((xyz,verts,faces))
ground,ground_v,ground_f=max(parts,key=lambda m:max(p[0] for p in m[0])-min(p[0] for p in m[0]))
floor=BVHTree.FromPolygons(ground_v,ground_f,all_triangles=True)
contacts={}
for key,(x,y,z) in roots.items():
    dst,_,_=min(parts,key=lambda a:sum((q-(min(p[k] for p in a[0])+max(p[k] for p in a[0]))*.5)**2
                for k,q in enumerate((x,y,z))))
    hit,*_=floor.ray_cast(Vector((x,-z,2.)),Vector((0.,0.,-1.)))
    assert hit is not None
    diff=min(p[1] for p in dst)-hit.z
    assert abs(diff)<.006
    contacts[key]=round(diff,6)
print("AMBERBACK_WITNESS "+json.dumps(dict(meshes=len(meshes),vertices=len(all_verts),triangles=polygons,
    closed_meshes=len(parts),bounds=[[min(p[i] for p in all_verts) for i in range(3)],
    [max(p[i] for p in all_verts) for i in range(3)]],contacts=contacts)))
'''


def verify(exe, ffmpeg, blender, work):
    native = SOURCE.read_bytes()
    new = [call((sys.executable,"-B",BASE/"tools/generate_amberback.py")) for _ in range(2)]
    assert new[0]==new[1]==native
    scene, counts = check_native(native)
    quality=json.loads(call((exe,"quality","--scene",SOURCE)))["assessment"]
    assert quality["status"]=="clean" and quality["rating"]["failed_triangles"]==0
    assert quality["summary"]["closed_welded_meshes"]==counts["meshes"]
    result=dict(asset_sha256=sha(native),native_bytes=len(native),counts=counts,quality=quality["summary"])
    tagged={}
    exports=[]
    for key,camera in [("hero",scene["camera"]),("rear",REAR)]:
        variant=dict(scene,camera=camera)
        source=work/(key+".scene.json")
        source.write_text(json.dumps(variant,separators=(",",":"))+"\n")
        floor_only=work/(key+"-floor.scene.json")
        floor_only.write_text(json.dumps(dict(variant,objects=[o for o in scene["objects"] if o["id"]=="stone-plinth"])))
        glb=work/(key+".glb")
        call((exe,"export","--scene",source,"--out",glb))
        exports.append(glb.read_bytes())
        model=glb_geometry(exports[-1],scene)
        if key=="hero":
            result["contacts_metres"]=check_contacts(scene,model)
        pix,box=project_silhouette(model,camera)
        assert all(pix[f"dorsal-blade-{side}"]>25 for side in ("port","star")), (key,pix)
        foot_silhouettes=sum(pix["foot-"+k]+pix["hook-"+k]>2 for k in LEGS)
        assert foot_silhouettes>=3
        if key=="hero":
            assert pix["head"]>45 and pix["antenna-horn-port"]+pix["antenna-horn-star"]>14
        else:
            assert all(pix[f"tail-fork-{side}"]+pix[f"tail-emblem-{side}"]>9 for side in ("port","star")), pix
        def render(s,p):
            args=(exe,"render","--backend","cpu","--scene",s,"--width",W,"--height",H,"--out",p)
            info=json.loads(call(args))
            assert info["backend"]=="software"
            return call((ffmpeg,"-v","error","-threads","1","-i",p,"-pix_fmt","rgb24","-f","rawvideo","-threads:v","1","pipe:1"))
        a=work/(key+".png")
        b=work/(key+"-repeat.png")
        first,second=render(source,a),render(source,b)
        assert len(first)==W*H*3 and first==second and a.read_bytes()==b.read_bytes()
        floor=render(floor_only,work/(key+"-floor.png"))
        changed=sum(first[i:i+3]!=floor[i:i+3] for i in range(0,len(first),3))
        assert 18000<changed<135000, changed
        tagged[key]=dict(camera=camera,glb_sha256=sha(exports[-1]),png_sha256=sha(a.read_bytes()),
                         decoded_rgb_sha256=sha(first),silhouette_box_at_160x90=box,
                         visible_geometric_pixels=sum(pix.values()),visible_contact_groups=foot_silhouettes,
                         changed_pixels_vs_floor=changed,geometric_parts=dict(pix))
    assert exports[0]==exports[1]
    assert tagged["hero"]["png_sha256"]!=tagged["rear"]["png_sha256"]
    result["views"]=tagged
    script=work/"blender_check.py"
    script.write_text(BLENDER)
    output=call((blender,"-b","--factory-startup","--disable-autoexec","-t","1","--python-exit-code","2",
                 "--python",script,"--",work/"hero.glb",SOURCE)).decode("utf-8",errors="replace")
    (work/"blender.log").write_text(output)
    witness,=[line.removeprefix("AMBERBACK_WITNESS ") for line in output.splitlines() if line.startswith("AMBERBACK_WITNESS ")]
    result["blender"]=json.loads(witness)
    for k in counts:
        assert result["blender"][k]==counts[k]
    assert all(abs(v)<.006 for v in result["blender"]["contacts"].values())
    print(json.dumps(result,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("exe",type=lambda s: Path(s).resolve())
    p.add_argument("--ffmpeg",default="ffmpeg")
    p.add_argument("--blender",default="blender")
    p.add_argument("--proof-dir",type=lambda s: Path(s).resolve())
    a=p.parse_args()
    if a.proof_dir:
        a.proof_dir.mkdir(parents=True,exist_ok=True)
        verify(a.exe,a.ffmpeg,a.blender,a.proof_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="rozz-amberback-") as d:
            verify(a.exe,a.ffmpeg,a.blender,Path(d))


if __name__=="__main__":
    main()
