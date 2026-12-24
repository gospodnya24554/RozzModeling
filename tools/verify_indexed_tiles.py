#!/usr/bin/env python3
"""Native references, real indexed route and independent positioned-read/PNG checks."""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import zlib

MAGIC = b"RZIMT1\0\0"
HEADER = struct.Struct("<8sIIIIQQI16sI")
RECORD = struct.Struct("<IIIIQII5f12x")
OUT = (640, 360)
LIGHT = {"direction": [-.65, .85, .48], "color": [1., .95, .87], "intensity": 3.45}
VIEWS = [
    {"eye": [3.85, 2.43, 6.1], "target": [0., .82, 0.], "fov_y_deg": 36.},
    {"eye": [-3.85, 3.08, 6.2], "target": [0., .77, .03], "fov_y_deg": 37.},
    {"eye": [3.08, 2.05, 6.4], "target": [0., .78, .04], "fov_y_deg": 34.},
]
VISITS = [(0, 1), (0, 2), (0, 3)]
SENTINEL = b"held destination survives a rejected indexed request\n"
UP, X, Z = (0., 1., 0.), (1., 0., 0.), (0., 0., 1.)


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def mul(a, b):
    return tuple(x * b for x in a)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def f32(v):
    return struct.unpack("<f", struct.pack("<f", v))[0]


def vec32(v):
    return tuple(map(f32, v))


def crc(b):
    return zlib.crc32(b) & 0xffffffff


def digest(b):
    return hashlib.sha256(b).hexdigest()


def material(color, rough, metal=0.):
    return (tuple(color), rough, metal)


def cuboid(center, dim):
    positions, normals, faces = [], [], []
    for n, u, v in [
        (X, UP, Z), (mul(X,-1),Z,UP), (UP,Z,X), (mul(UP,-1),X,Z), (Z,X,UP), (mul(Z,-1),UP,X),
    ]:
        a = len(positions)
        for du, dv in [(-1.,-1.),(1.,-1.),(1.,1.),(-1.,1.)]:
            q = add(n,add(mul(u,du),mul(v,dv)))
            positions.append(vec32(add(center,tuple(s*d*.5 for s,d in zip(q,dim)))))
            normals.append(n)
        faces.extend([(a,a+1,a+2),(a,a+2,a+3)])
    return positions,normals,faces


def torus(around, tube, major, minor, x, z, yaw):
    positions, normals, faces = [], [], []
    y = major+minor-.025
    sy, cy = math.sin(yaw), math.cos(yaw)

    def rotate(v):
        return (cy*v[0]+sy*v[2],v[1],-sy*v[0]+cy*v[2])

    for i in range(around):
        u = i*math.tau/around
        for j in range(tube):
            v = j*math.tau/tube
            ca, sa, cb, sb = math.cos(u), math.sin(u), math.cos(v), math.sin(v)
            r = major+minor*cb
            position = (r*ca,r*sa,minor*sb)
            normal = (ca*cb,sa*cb,sb)
            positions.append(vec32(add(rotate(position),(x,y,z))))
            normals.append(vec32(rotate(normal)))
            a,b,c,d=i*tube+j,((i+1)%around)*tube+j,((i+1)%around)*tube+(j+1)%tube,i*tube+(j+1)%tube
            faces.extend([(a,b,c),(a,c,d)])
    return positions,normals,faces


def inspect_mesh(mesh):
    points,normals,faces=mesh
    vertices, ids = {}, []
    edges = Counter()
    assert len(points) == len(normals) <= 1024 and len(faces) <= 2048
    for p,n in zip(points,normals,strict=True):
        assert all(math.isfinite(x) and abs(x)<=8192 for x in p)
        assert abs(dot(n,n)-1.)<1e-6
        ids.append(vertices.setdefault(p,len(vertices)))
    volume = 0.
    for a,b,c in faces:
        n = cross(sub(points[b],points[a]),sub(points[c],points[a]))
        assert dot(n,n)>1e-12 and min(dot(n,normals[i]) for i in (a,b,c))>0.
        volume += dot(points[a],cross(points[b],points[c]))/6.
        x,y,z = (ids[k] for k in (a,b,c))
        edges.update(((x,y),(y,z),(z,x)))
    assert volume>0 and all(n==edges[b,a]==1 for (a,b),n in edges.items())
    assert set(i for tri in faces for i in tri)==set(range(len(points)))
    return dict(vertices=len(points), triangles=len(faces), welded=len(vertices),
                volume_m3=volume, euler=len(vertices)-len(edges)//2+len(faces))


def archive(tiles):
    data, directory = bytearray(),bytearray()
    offset = HEADER.size + len(tiles)*RECORD.size
    expected = []
    for tid, (mesh, mat) in enumerate(tiles):
        points,normals,faces = mesh
        payload = b"".join(struct.pack("<6f",*p,*n) for p,n in zip(points,normals,strict=True))
        payload += b"".join(struct.pack("<3I",*f) for f in faces)
        directory += RECORD.pack(tid,len(points),len(faces),crc(payload),offset,len(payload),0,*mat[0],*mat[1:])
        data += payload
        expected.append((offset,len(payload)))
        offset += len(payload)
    header = HEADER.pack(MAGIC,64,0,len(tiles),64,64,offset,crc(directory),bytes(16),0)
    header = header[:-4]+struct.pack("<I",crc(header[:-4]))
    return bytes(header+directory+data), expected


def changed_directory(buf):
    count = struct.unpack_from("<I",buf,16)[0]
    struct.pack_into("<I",buf,40,crc(buf[64:64*(count+1)]))
    struct.pack_into("<I",buf,60,crc(buf[:60]))


def changed_record(buf, tile, table):
    start,length=table[tile]
    struct.pack_into("<I",buf,64*(tile+1)+12,crc(buf[start:start+length]))
    changed_directory(buf)


def variants(base, table, tiles):
    b = bytearray(base)
    b[60] ^= 1
    yield "header-crc", bytes(b)
    b = bytearray(base)
    b[64+0] ^= 1
    yield "directory-crc", bytes(b)
    b = bytearray(base)
    struct.pack_into("<Q",b,64*(2+1)+16,table[1][0])
    changed_directory(b)
    yield "offset-alias-valid-crcs", bytes(b)
    b = bytearray(base)
    struct.pack_into("<I",b,64*(2+1)+4,1025)
    changed_directory(b)
    yield "vertex-cap-valid-crcs", bytes(b)
    b = bytearray(base)
    b[table[3][0]] ^= 1
    yield "payload-crc-active", bytes(b)
    b = bytearray(base)
    n = len(tiles[3][0][0])
    first_triangle = table[3][0]+24*n
    struct.pack_into("<I",b,first_triangle,n)
    changed_record(b,3,table)
    yield "index-out-of-range-valid-crcs", bytes(b)
    b = bytearray(base)
    struct.pack_into("<3f",b,table[3][0]+12,0.,0.,0.)
    changed_record(b,3,table)
    yield "zero-normal-valid-crcs", bytes(b)
    b = bytearray(base)
    b[table[7][0]] ^= 1
    yield "unselected-payload-crc", bytes(b)
    yield "truncated", base[:-1]


def write_json(p, obj):
    p.write_text(json.dumps(obj,separators=(",",":"))+"\n",encoding="utf-8")


def native(camera,tile_ids,tiles):
    objects=[]
    for k in tile_ids:
        m, mat = tiles[k]
        points,normals,faces=m
        objects.append({
            "id":f"t{k:04}", "position":[0.,0.,0.],
            "geometry":{"kind":"mesh","positions":points,"normals":normals,
                        "indices":[i for tr in faces for i in tr]},
            "material":{"base_color":mat[0],"roughness":mat[1],"metallic":mat[2]},
        })
    return {"version":1,"camera":camera,"light":LIGHT,"objects":objects}


def call(exe, *argv):
    return subprocess.run([str(exe),*(str(x) for x in argv)],capture_output=True,timeout=30)


def decoded(ffmpeg,path):
    p = subprocess.run([ffmpeg,"-v","error","-threads","1","-i",str(path),"-pix_fmt","rgb24","-f","rawvideo",
                        "-threads:v","1","pipe:1"],capture_output=True,check=True,timeout=30)
    assert len(p.stdout)==OUT[0]*OUT[1]*3
    assert len(set(zip(p.stdout[::3],p.stdout[1::3],p.stdout[2::3])))>300
    return p.stdout


def checked(r):
    assert r.returncode==0,r.stderr.decode()
    return json.loads(r.stdout)


def prepare(engine, terrain, ffmpeg, root):
    tiles=[
        (cuboid((0.,-.115,-.1),(6.4,.18,5.6)), material((.19,.205,.23),.83)),
        (torus(24,13,.83,.20,-.61,-.25,-.32), material((.70,.19,.065),.42,.16)),
        (torus(28,12,.72,.21,.34,-.05,.55), material((.071,.23,.73),.33,.09)),
        (torus(32,14,.80,.18,-.22,.35,-.57), material((.064,.56,.27),.38,.13)),
        (torus(20,10,.73,.15,-1.,.31,.4), material((.34,.078,.18),.52)),
        (torus(24,10,.78,.20,.26,-.47,-.6), material((.56,.45,.06),.37,.24)),
        (torus(28,12,.76,.19,.19,.29,.13), material((.15,.28,.43),.35,.45)),
        (torus(24,15,.91,.13,-.36,-.48,.22), material((.28,.46,.16),.58)),
    ]
    structures=[inspect_mesh(m) for m,_ in tiles]
    assert [t["euler"] for t in structures] == [2]+[0]*7
    raw,table=archive(tiles)
    archive_path=root/"eight-tiles.rzim"
    archive_path.write_bytes(raw)
    negatives=root/"variants"
    negatives.mkdir()
    for name,b in variants(raw,table,tiles):
        (negatives/f"{name}.rzim").write_bytes(b)
    route=root/"three-visits.json"
    write_json(route,{"version":1,"light":LIGHT,"visits":[{"camera":c,"tiles":t} for c,t in zip(VIEWS,VISITS,strict=True)]})
    shots=[]
    prior=[]
    for i,(c,t) in enumerate(zip(VIEWS,VISITS,strict=True)):
        fixture=root/f"direct-{i}.scene.json"
        write_json(fixture,native(c,t,tiles))
        first=root/f"direct-{i}.png"
        repeat=root/f"direct-{i}-repeat.png"
        ob=checked(call(engine,"quality","--scene",fixture))
        assert ob["assessment"]["status"]=="clean" and ob["geometry"]["meshes"]==2
        assert ob["geometry"]["triangles"]==sum(structures[k]["triangles"] for k in t)
        for path in (first,repeat):
            checked(call(engine,"render","--backend","cpu","--scene",fixture,"--out",path,
                         "--width",OUT[0],"--height",OUT[1]))
        assert first.read_bytes()==repeat.read_bytes()
        rgb=decoded(ffmpeg,first)
        assert rgb==decoded(ffmpeg,repeat)
        prior.append(rgb)
        shots.append(dict(visit=i,tile_ids=t,scene_sha256=digest(fixture.read_bytes()),
                          png_sha256=digest(first.read_bytes()),rgb_sha256=digest(rgb),triangles=ob["geometry"]["triangles"]))
    assert len({digest(p) for p in prior})==3
    out=root/"held.png"
    out.write_bytes(SENTINEL)
    misses=root/"unwritten.png"
    for output in (out,misses):
        red=call(engine,"render-indexed","--atlas",archive_path,"--route",route,"--out",output)
        assert red.returncode!=0 and not red.stdout
        e=json.loads(red.stderr)["error"]
        assert e["code"]=="usage" and e["path"]=="render-indexed",e
        (root/f"red-{output.stem}.json").write_bytes(red.stderr)
    assert out.read_bytes()==SENTINEL and not misses.exists()
    cross=call(engine,"render","--scene",terrain,"--height-atlas",archive_path,"--out",out)
    assert cross.returncode!=0 and not cross.stdout
    assert json.loads(cross.stderr)["error"]["code"]=="atlas_format"
    assert out.read_bytes()==SENTINEL
    (root/"red-cross-format.json").write_bytes(cross.stderr)
    assert not list(root.rglob(".rozz-*.tmp"))
    return {
        "magic_hex":MAGIC.hex(), "archive_bytes":len(raw), "archive_sha256":digest(raw),
        "tile_payloads":table,"directory_bytes":8*64,"visits":VISITS,"tiles":structures,
        "expected": {"tile_misses":[0,1,2,3],"tile_hits":[0,0],"lru_evictions":[1,2],
                     "logical_requests":6,"logical_bytes":64+8*64+sum(table[k][1] for k in (0,1,2,3)),
                     "two_possible_overlap_intervals":[[0,2],[1,3]]},
        "baseline_rgb_repeats":shots,"direct_png_size":OUT,
        "red_new_endpoint_existing_and_absent":True,"red_height_atlas_cross_use":True,
    }



def rgba(ffmpeg, path):
    p = subprocess.run([ffmpeg,"-v","error","-threads","1","-i",str(path),"-pix_fmt","rgba","-f","rawvideo",
                        "-threads:v","1","pipe:1"],capture_output=True,check=True,timeout=30)
    assert len(p.stdout)==OUT[0]*OUT[1]*4 and p.stdout[3::4]==b"\xff"*(OUT[0]*OUT[1])
    return p.stdout


def verify(engine, baseline, terrain, ffmpeg, root, strace):
    red_root=root/"fixture"
    red_root.mkdir(parents=True)
    control=prepare(baseline,terrain,ffmpeg,red_root)
    fixture=red_root/"eight-tiles.rzim"
    route=red_root/"three-visits.json"
    final=root/"routed.png"
    final.write_bytes(SENTINEL)
    common=["render-indexed","--atlas",fixture,"--route",route,"--out",final]
    p=call(engine,*common)
    if p.returncode:
        assert final.read_bytes()==SENTINEL and not list(root.rglob(".rozz-*.tmp"))
    result=checked(p)
    assert result["command"]=="render-indexed" and result["backend"]=="cpu"
    reads=result["atlas"]
    assert reads["file_bytes"]==control["archive_bytes"]
    assert reads["logical_reads"]==reads["positioned_read_calls"]==control["expected"]["logical_requests"]
    assert reads["logical_bytes"]==reads["positioned_bytes"]==control["expected"]["logical_bytes"]
    assert reads["tile_misses"]==control["expected"]["tile_misses"]
    assert reads["tile_hits"]==control["expected"]["tile_hits"]
    assert reads["lru_evictions"]==control["expected"]["lru_evictions"]
    ranges=[[0,64],[64,512],*[list(r) for r in control["tile_payloads"][:4]]]
    assert reads["read_ranges"]==ranges,(reads["read_ranges"], ranges)
    assert reads["directory_staging_bytes"]==512 and 0<reads["directory_retained_bytes"]<=512
    assert result["route_positioned_read_calls"]==1
    assert reads["peak_raw_cache_bytes"]==22224 and reads["staging_capacity_bytes"]==21504
    assert final.read_bytes()==(red_root/"direct-2.png").read_bytes()
    data=[]
    for i,vis in enumerate(VISITS):
        expected=rgba(ffmpeg,red_root/f"direct-{i}.png")
        assert result["frames"][i]["tiles"]==list(vis)
        assert result["frames"][i]["rgba_crc32"]==crc(expected)
        single=root/f"single-{i}.json"
        write_json(single,{"version":1,"light":LIGHT,"visits":[{"camera":VIEWS[i],"tiles":vis}]})
        authored=root/f"indexed-single-{i}.png"
        checked(call(engine,"render-indexed","--atlas",fixture,"--route",single,"--out",authored))
        assert authored.read_bytes()==(red_root/f"direct-{i}.png").read_bytes()
        assert rgba(ffmpeg,authored)==expected
        data.append(dict(visit=i,rgba_sha256=digest(expected),png_sha256=digest(authored.read_bytes())))
    assert rgba(ffmpeg,final)==rgba(ffmpeg,red_root/"direct-2.png")

    failures={
        "header-crc":"indexed_checksum", "directory-crc":"indexed_checksum",
        "offset-alias-valid-crcs":"indexed_format", "vertex-cap-valid-crcs":"indexed_format",
        "payload-crc-active":"indexed_checksum", "index-out-of-range-valid-crcs":"indexed_geometry",
        "zero-normal-valid-crcs":"indexed_geometry", "truncated":"indexed_format",
    }
    for stem,code in failures.items():
        for prior in (False, True):
            path=root/f"{stem}-{prior}.png"
            if prior:
                path.write_bytes(SENTINEL)
            r=call(engine,"render-indexed","--atlas",red_root/"variants"/f"{stem}.rzim",
                   "--route",route,"--out",path)
            assert r.returncode and not r.stdout and json.loads(r.stderr)["error"]["code"]==code,(stem,r.stderr)
            if prior:
                assert path.read_bytes()==SENTINEL
            else:
                assert not path.exists()
    selected=root/"ignored-cold.png"
    got=checked(call(engine,"render-indexed","--atlas",red_root/"variants/unselected-payload-crc.rzim",
                     "--route",route,"--out",selected))
    assert got["atlas"]==reads and selected.read_bytes()==final.read_bytes()
    assert not list(root.rglob(".rozz-*.tmp"))

    observed=None
    if strace:
        import re
        raw=root/"positioned.log"
        traced=root/"syscall.png"
        cli=common[:-1]+[traced]
        p=subprocess.run([strace,"-f","-yy","-e","trace=pread64","-o",str(raw),str(engine),
                          *(str(q) for q in cli)],capture_output=True,timeout=40)
        checked(p)
        observed=[]
        for line in raw.read_text().splitlines():
            if "<"+str(fixture)+">" not in line:
                continue
            m=re.search(r", (\d+), (\d+)\)\s+= (\d+)\s*$",line)
            assert m,line
            size,off,n=map(int,m.groups())
            assert n==size
            observed.append([off,n])
        assert observed==ranges,observed
        assert traced.read_bytes()==final.read_bytes()
    return {"fixture":control["archive_sha256"],"stages":data,"receipt":reads,
            "negative_attempts":len(failures)*2,"unselected_bad_crc_not_read":True,
            "independent_positioned_ranges":observed,"sync_only":True}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine",type=lambda s:Path(s).resolve())
    p.add_argument("--baseline",type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--terrain",type=lambda s:Path(s).resolve(),default=Path(__file__).resolve().parents[1]/"examples/terrain.scene.json")
    p.add_argument("--out",type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--ffmpeg",default="ffmpeg")
    p.add_argument("--strace")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    print(json.dumps(verify(a.engine,a.baseline,a.terrain,a.ffmpeg,a.out,a.strace),indent=2,sort_keys=True))
