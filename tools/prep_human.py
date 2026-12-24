#!/usr/bin/env python3
"""Compile the CC0 MakeHuman OBJ body group to a validated, compact body template."""
from pathlib import Path
import argparse, array, hashlib, struct, sys

p = argparse.ArgumentParser()
p.add_argument('obj', type=Path)
p.add_argument('output', type=Path)
args = p.parse_args()
vertices, triangles = [], []
group = ''
for line in args.obj.read_text().splitlines():
    tokens = line.split()
    if not tokens:
        continue
    if tokens[0] == 'v' and len(tokens) >= 4:
        vertices.append(tuple(map(float, tokens[1:4])))
    elif tokens[0] == 'g':
        group = ' '.join(tokens[1:])
    elif tokens[0] == 'f' and group == 'body':
        ids = [int(field.split('/')[0]) - 1 for field in tokens[1:]]
        assert len(ids) in (3, 4)
        triangles.extend((ids[0], ids[j-1], ids[j]) for j in range(2, len(ids)))
assert triangles and vertices
used = sorted({i for t in triangles for i in t})
mins = [min(vertices[i][j] for i in used) for j in range(3)]
maxs = [max(vertices[i][j] for i in used) for j in range(3)]
offset = ((mins[0]+maxs[0])/2, mins[1], (mins[2]+maxs[2])/2)
height = maxs[1]-mins[1]
quant = {i: tuple(round((x-o)*32767/height) for x,o in zip(vertices[i],offset)) for i in used}
def valid(t):
    a,b,c = (quant[i] for i in t)
    x=[b[j]-a[j] for j in range(3)]
    y=[c[j]-a[j] for j in range(3)]
    return any(x[(k+1)%3]*y[(k+2)%3] != x[(k+2)%3]*y[(k+1)%3] for k in range(3))
triangles = [t for t in triangles if valid(t)]
used = sorted({i for t in triangles for i in t})
ids = {old:new for new,old in enumerate(used)}
assert 0 < len(used) <= 65535 and triangles
xyz = array.array('h', (c for i in used for c in quant[i]))
indexes = array.array('H', (ids[i] for tri in triangles for i in tri))
if sys.byteorder == 'big':
    xyz.byteswap()
    indexes.byteswap()
data = struct.pack('<4sII', b'RZM1', len(used), len(triangles))+xyz.tobytes()+indexes.tobytes()
args.output.write_bytes(data)
print(f'{len(used)} vertices, {len(triangles)} triangles, {len(data)} bytes, {hashlib.sha256(data).hexdigest()}')
