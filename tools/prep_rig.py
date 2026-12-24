#!/usr/bin/env python3
"""Build the portable skin data from the pinned CC0 MakeHuman body and rig."""
from argparse import ArgumentParser
from pathlib import Path
from struct import pack, unpack_from
import hashlib
import json
import math

p = ArgumentParser()
for name in ("obj","skeleton","weights","body","output"):
    p.add_argument(name, type=Path)
a = p.parse_args()
vertices, triangles, group = [], [], ""
for line in a.obj.read_text().splitlines():
    parts = line.split()
    if not parts:
        continue
    if parts[0] == "v":
        vertices.append(tuple(map(float, parts[1:4])))
    elif parts[0] == "g":
        group = " ".join(parts[1:])
    elif parts[0] == "f" and group == "body":
        ids = [int(f.split("/")[0])-1 for f in parts[1:]]
        triangles.extend((ids[0], ids[j-1], ids[j]) for j in range(2,len(ids)))
initial = sorted({i for tri in triangles for i in tri})
lo = [min(vertices[i][j] for i in initial) for j in range(3)]
hi = [max(vertices[i][j] for i in initial) for j in range(3)]
origin = ((lo[0]+hi[0])*0.5, lo[1], (lo[2]+hi[2])*0.5)
height = hi[1]-lo[1]
def normalize(v):
    return tuple((u-o)/height for u,o in zip(v,origin))
def fixed(v):
    return tuple(round((u-o)*32767/height) for u,o in zip(v,origin))
coords = {i:fixed(vertices[i]) for i in initial}
def nondegenerate(t):
    a,b,c = (coords[i] for i in t)
    x=[b[i]-a[i] for i in range(3)]
    y=[c[i]-a[i] for i in range(3)]
    return any(x[(i+1)%3]*y[(i+2)%3]!=x[(i+2)%3]*y[(i+1)%3] for i in range(3))
valid = [t for t in triangles if nondegenerate(t)]
used = sorted({i for tri in valid for i in tri})
body=a.body.read_bytes()
assert unpack_from("<4sII",body)==(b"RZM1",len(used),len(valid))
assert body[12:12+len(used)*6] == b"".join(pack("<hhh",*coords[i]) for i in used)
meta = json.loads(a.skeleton.read_text())
source = json.loads(a.weights.read_text())
assert meta["license"] == source["license"] == "CC0"
bones = meta["bones"]
roots = [name for name,bone in bones.items() if not bone["parent"]]
assert roots == ["root"] and len(bones) < 256
ordered=[]
def append(n):
    ordered.append(n)
    for k in sorted(k for k,v in bones.items() if v["parent"] == n):
        append(k)
append(roots[0])
assert len(ordered)==len(bones)
indices={k:i for i,k in enumerate(ordered)}
def joint_center(k):
    group=meta["joints"][k]
    return normalize(tuple(sum(vertices[i][j] for i in group)/len(group) for j in range(3)))
data=bytearray(pack("<4sHI",b"RZG1",len(ordered),len(used)))
for name in ordered:
    n=name.encode("ascii")
    bone=bones[name]
    head=joint_center(bone["head"])
    tail=joint_center(bone["tail"])
    data.extend(pack("<Bh6f",len(n),indices.get(bone["parent"],-1),*head,*tail)+n)
    if name in ("root","spine01","head","upperarm01.L","lowerarm01.L","wrist.L","upperleg01.L","lowerleg01.L","foot.L"):
        print(name,bone["parent"],head,tail)
per_vertex={i:[] for i in used}
for name, items in source["weights"].items():
    idx=indices[name]
    for vertex, weight in items:
        if vertex in per_vertex and math.isfinite(weight) and weight > 0:
            per_vertex[vertex].append((weight,idx))
fallback=0
for i in used:
    top=sorted(per_vertex[i],key=lambda v:(-v[0],v[1]))[:4]
    if not top:
        fallback+=1
        top=[(1.0,0)]
    ws=[w*65535/sum(u for u,_ in top) for w,_ in top]
    rounded=[math.floor(x) for x in ws]
    largest=sorted(range(len(ws)), key=lambda k:(-(ws[k]-rounded[k]),k))
    for k in largest[:65535-sum(rounded)]:
        rounded[k]+=1
    js=[j for _,j in top]
    data.extend(pack("<4B4H",*(js+[0]*(4-len(js))),*(rounded+[0]*(4-len(rounded)))))
assert fallback == 0
a.output.write_bytes(data)
print(len(ordered),"joints",len(used),"weighted vertices",len(data),"bytes",hashlib.sha256(data).hexdigest())
