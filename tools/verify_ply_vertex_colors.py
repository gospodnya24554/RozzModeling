#!/usr/bin/env python3
"""Independent R134 PLY sRGB8 literal-wire/geometry oracle, exact issued RED and candidate replay."""
import argparse
import base64
import hashlib
import json
from decimal import Decimal as D, localcontext
import ctypes
import os
from pathlib import Path
import select
import struct
import subprocess
import zipfile

from reference_scene_png import decoded_reference_rgb

FLAG = '--preserve-ply-vertex-colors'
BASE = 'da4da466c7376f8712e191d0f90796e67c62ec14514ac6c02a0039936f9e8f60'
BASE_RED_PLY = '1c56059d59fe7ade10be6018982c82c3df78a9c7f724059bcedce65056955c2c'
CANONICAL = b'comment color_space sRGB8'
HEADER_FORMAT = b'format binary_little_endian 1.0'
P_NAMES = (b'x', b'y', b'z')
N_NAMES = (b'nx', b'ny', b'nz')
C_NAMES = (b'red', b'green', b'blue')
FACE = b'property list uchar int vertex_indices'
SCENE_CAP = 2 * 1024 * 1024
SENTINEL = b'R134 competing writer keeps these bytes\0\xff\n'
CAMERAS = (
    {'eye': [0.35, -0.18, 3.65], 'target': [0.09, 0.21, 0.0], 'fov_y_deg': 37.5},
    {'eye': [-0.60, 0.51, 3.1], 'target': [0.12, 0.24, 0.0], 'fov_y_deg': 41.},
)
LIGHT = {'color':[0.98, 1., 0.91], 'direction':[0.15, 0.34, 1.], 'intensity':2.}
RESOLUTION = (193, 149)
DEFAULT = {'base_color':[1.,1.,1.], 'roughness':.8, 'metallic':0.}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, separators=(',', ':'), allow_nan=False))


def digest(path):
    return sha(path.read_bytes())


def fword(x):
    return struct.pack('<f', x)


def precision_table():
    words = []
    with localcontext() as ctx:
        ctx.prec = 100
        for code in range(256):
            c = D(code) / 255
            exact = c / D('12.92') if c <= D('.04045') else ((c + D('.055')) / D('1.055')) ** D('2.4')
            word, = struct.unpack('<I', fword(float(exact)))
            if code not in (0, 255):
                def to_dec(bits):
                    return D.from_float(struct.unpack('<f', struct.pack('<I', bits))[0])
                # Check both neighboring IEEE-754 words, avoiding reliance on
                # an unverified double-round through Python float.
                residual = abs(exact - to_dec(word))
                assert residual < abs(exact - to_dec(word - 1))
                assert residual < abs(exact - to_dec(word + 1))
            words.append(word)
    assert words[0] == 0 and words[-1] == 0x3f800000 and words == sorted(set(words))
    return words


def color_bytes(codes, words):
    return b''.join(struct.pack('<I', words[c]) for row in codes for c in row)


def grid(w, h, cap=False):
    points = []
    norms = []
    rgb = []
    for row in range(h):
        for col in range(w):
            i = row*w + col
            if cap:
                p = (col / 128, row / 128, ((col + 7 * row) % 17) / 8192)
            else:
                p = (
                    (col - 7) * .109375 + (row % 3) * .01171875,
                    (row - 6) * .09375 + ((col * 3 + row) % 5) * .00390625,
                    (((col * 11 + row * 7) % 29)-14)*.001953125,
                )
            if i == 0:
                p = (*p[:2], -0.)
            elif i == 1:
                p = (*p[:2], 0.)
            points.append(p)
            norms.append((-0. if i%2 else 0., 0. if i%3 else -0., 1.))
            rgb.append((i%256, (73*i+11)%256, (255-119*i)%256))
    t = []
    for row in range(0, h-1, 2 if cap else 1):
        for col in range(w-1):
            a = row*w + col
            b,c = a+1,a+w
            d = c+1
            t.extend(((a,b,d),(a,d,c)))
    if cap:
        # 64×510 disconnected rows cover all vertices; bridge 128 faces
        # along distinct previously open edges without duplicate triangles.
        for col in range(128):
            a = w+col
            t.append((a,a+1,a+1+w))
        assert (len(points),len(t)) == (32768,32768)
    assert set(k for tri in t for k in tri) == set(range(len(points)))
    return points,norms,rgb,t


def chart():
    return grid(16, 16)


def ply_fixture(fixture, order=None, end='<', comment=True):
    pp, nn, cc, faces = fixture
    fields = (*P_NAMES,*N_NAMES,*C_NAMES)
    order = fields if order is None else order
    labels = dict(zip(fields, (b'float',)*6 + (b'uchar',)*3, strict=True))
    mode = b'binary_little_endian' if end == '<' else b'binary_big_endian'
    head = [b'ply', b'format '+mode+b' 1.0']
    if comment:
        head.append(CANONICAL)
    head.extend([f'element vertex {len(pp)}'.encode(),
                 *(b'property '+labels[x]+b' '+x for x in order),
                 f'element face {len(faces)}'.encode(), FACE, b'end_header'])
    rows = bytearray(b'\n'.join(head)+b'\n')
    for p,n,c in zip(pp,nn,cc,strict=True):
        values = dict(zip(fields, (*p,*n,*c), strict=True))
        for name in order:
            rows.extend(struct.pack(end+('B' if name in C_NAMES else 'f'), values[name]))
    for tri in faces:
        rows.extend(struct.pack(end+'Biii', 3, *tri))
    return bytes(rows)


def expected_pni(fixture):
    p,n,_c,faces=fixture
    p,n = (b''.join(struct.pack('<3f',*v) for v in rows) for rows in (p,n))
    ix = b''.join(struct.pack('<3I',*v) for v in faces)
    return p,n,ix


def frozen_mini_bytes():
    fixture=([(-1.,-1.,0.),(1.,-1.,0.),(0.,1.,0.)], [(0.,0.,1.)]*3,
             [(0,12,255),(128,180,9),(234,40,100)], [(0,1,2)])
    raw=ply_fixture(fixture,comment=False)
    assert sha(raw)==BASE_RED_PLY
    return raw


def stage_mini(room, selected):
    raw=selected.read_bytes() if selected else frozen_mini_bytes()
    assert sha(raw)==BASE_RED_PLY
    (room/'frozen-mini.ply').write_bytes(raw)


def native_control(fixture, words, camera, wrong_encoded=False):
    p,n,_ix=expected_pni(fixture)
    _,_,rgb,tri=fixture
    c = b''.join(fword(k/255.) for row in rgb for k in row) if wrong_encoded else color_bytes(rgb, words)
    ix = 'u16le:' + base64.b64encode(b''.join(struct.pack('<3H',*f) for f in tri)).decode()
    def has_neg_zero(raw, k):
        a = list(struct.iter_unpack('<3I', raw))
        return any(v[k] == 0x80000000 for v in a)
    return {'version':1, 'camera':camera, 'light':LIGHT,
            'objects':[{'id':'import-ply-rgb','position':[-0. if has_neg_zero(p,k) else 0. for k in range(3)],
                        'material':dict(DEFAULT),'geometry':{'kind':'mesh_compact_rgb','positions':base64.b64encode(p).decode(),
                      'normals':base64.b64encode(n).decode(), 'rgb_f32le':base64.b64encode(c).decode(), 'indices':ix}}]}


def native_words(doc):
    assert doc['version']==1 and len(doc['objects'])==1 and not doc.get('images') and not doc.get('stock_athletic_top')
    [obj] = doc['objects']
    assert obj['material']==DEFAULT and not obj.get('double_sided')
    assert not any(obj.get(k) for k in ('base_color_texture','normal_texture','metallic_roughness_texture'))
    m = obj['geometry']
    assert m['kind']=='mesh_compact_rgb' and not m.get('uv')
    p0,n,c=(base64.b64decode(m[key], validate=True) for key in ('positions','normals','rgb_f32le'))
    position = obj['position']
    p = b''.join(struct.pack('<3f', *(x+y for x,y in zip(row,position,strict=True))) for row in struct.iter_unpack('<3f',p0))
    k,raw = m['indices'].split(':')
    assert k=='u16le'
    ix = b''.join(struct.pack('<I',i) for i, in struct.iter_unpack('<H',base64.b64decode(raw,validate=True)))
    return p,n,ix,c


def canonical_readback(raw):
    header, data = raw.split(b'end_header\n',1)
    lines = header.splitlines()
    assert lines[:2]==[b'ply',HEADER_FORMAT] and CANONICAL in lines
    tokens = [x for x in lines[2:] if not x.startswith(b'comment ')]
    assert tokens[0].startswith(b'element vertex ') and tokens[10].startswith(b'element face ')
    v, f = (int(t.split()[-1]) for t in (tokens[0],tokens[10]))
    assert tokens[1:10]==[*(b'property float '+k for k in (*P_NAMES,*N_NAMES)),*(b'property uchar '+k for k in C_NAMES)]
    assert tokens[11:] == [FACE] and len(data)==27*v+13*f
    p,n,ix,c = bytearray(),bytearray(),bytearray(),bytearray()
    for i in range(v):
        row = data[i*27:i*27+27]
        p.extend(row[:12]); n.extend(row[12:24]); c.extend(row[24:])
    for i in range(f):
        row = data[27*v+13*i:27*v+13*(i+1)]
        assert row[0]==3
        assert all(0<=j<v for j in struct.unpack('<3i',row[1:]))
        ix.extend(row[1:])
    return tuple(map(bytes,(p,n,ix,c)))


def glb_words(raw):
    magic, version, count, json_n, kind = struct.unpack_from('<4sIII4s', raw)
    assert (magic, version, count, kind)==(b'glTF',2,len(raw),b'JSON')
    desc=json.loads(raw[20:20+json_n])
    size, tag=struct.unpack_from('<I4s',raw,20+json_n)
    data=raw[28+json_n:]
    assert tag==b'BIN\0' and size==len(data)
    [mesh]=desc['meshes']; [prim]=mesh['primitives']
    def read(id_):
        spec=desc['accessors'][id_]; view=desc['bufferViews'][spec['bufferView']]
        k={'VEC3':3,'SCALAR':1}[spec['type']]
        n={5123:2,5125:4,5126:4}[spec['componentType']]
        start=view.get('byteOffset',0)+spec.get('byteOffset',0)
        stride=view.get('byteStride',k*n)
        assert k*n<=stride and spec['count'] and start+(spec['count']-1)*stride+k*n<=view.get('byteOffset',0)+view['byteLength']
        rows=b''.join(data[start+j*stride:start+j*stride+k*n] for j in range(spec['count']))
        if spec['componentType']==5123:
            return b''.join(struct.pack('<I',i) for i, in struct.iter_unpack('<H',rows))
        return rows
    attrs=prim['attributes']
    assert {'POSITION','NORMAL','COLOR_0'} == set(attrs)
    return read(attrs['POSITION']),read(attrs['NORMAL']),read(prim['indices']),read(attrs['COLOR_0'])


def execute(exe, work, *argv, err=None):
    cmd = [exe,*map(str,argv)]
    out = subprocess.run(cmd,cwd=work,capture_output=True,timeout=45)
    if err is None:
        assert out.returncode==0 and not out.stderr, (argv,out.returncode,out.stderr[:350])
        j = json.loads(out.stdout)
        assert j['ok'] is True
        return j
    assert out.returncode!=0 and not out.stdout, (argv,out.stdout[:350])
    j = json.loads(out.stderr)
    assert j['ok'] is False
    e=j['error']
    assert (e['code'],e['path'])==err, (argv,e,err)
    return e


def rgb_at(exe, room, source, output):
    w,h=RESOLUTION
    execute(exe,room,'render','--scene',source,'--backend','cpu','--width',w,'--height',h,'--out',output)
    return digest(room/output)


def receipt(path, obj):
    with path.open('x') as out:
        json.dump(obj,out,indent=2,allow_nan=False)
        out.write('\n')


def packed_scene_input(path, obj):
    write_json(path,obj)
    assert path.stat().st_size < SCENE_CAP


def frozen_legacy(exe, room):
    out={}
    plain_points=[(-1.,-.875,0.),(1.,-.625,0.),(.375,.875,0.)]
    attrs = [(*p,0.,-0.,1.,s,t) for p,(s,t) in zip(plain_points,[(.125,.375),(.875,.625),(.5,.75)],strict=True)]
    hdr=('ply\nformat {}\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n'
         'property float nx\nproperty float ny\nproperty float nz\nproperty float s\nproperty float t\n'
         'element face 1\nproperty list uchar int vertex_indices\nend_header\n')
    for label,flag,enc in (('le','binary_little_endian 1.0','<'),('be','binary_big_endian 1.0','>'),('ascii','ascii 1.0',None)):
        inp=f'plain-{label}.ply'; a=room/inp
        if enc:
            raw=hdr.format(flag).encode()+b''.join(struct.pack(enc+'8f',*q) for q in attrs)+struct.pack(enc+'Biii',3,0,1,2)
        else:
            raw=hdr.format(flag).encode()+''.join(' '.join(map(str,row))+'\n' for row in attrs).encode()+b'3 0 1 2\n'
        a.write_bytes(raw)
        j=execute(exe,room,'import','--asset',inp,'--out',f'{label}.json')
        rep=execute(exe,room,'export','--scene',f'{label}.json','--out',f'{label}-back.ply')
        assert rep['format']=='ply' and rep['scope']=='geometry_only' and rep['warnings']
        out[label]={'input':digest(a),'native':digest(room/f'{label}.json'),'geometry':j['geometry'],
                    'report':j['import'],'export':digest(room/f'{label}-back.ply')}
    assert len({x['native'] for x in out.values()})==1 and len({x['export'] for x in out.values()})==1
    execute(exe,room,'export-ply-pieces','--scene','le.json','--out','plain.ply.zip')
    with zipfile.ZipFile(room/'plain.ply.zip') as z:
        assert z.testzip() is None
        out['pieces_members']={name:sha(z.read(name)) for name in z.namelist()}
    return out


def alternate_color_formats(exe, room):
    out={}
    execute(exe,room,'export','--scene','oracle-0.json','--out','oracle-rgb.glb')
    execute(exe,room,'export','--scene','oracle-0.json','--out','oracle-rgb.usda','--preserve-usda-vertex-colors')
    j=execute(exe,room,'import','--asset','oracle-rgb.glb','--out','glb-imported.json','--preserve-vertex-colors')
    assert j['vertex_color_rows']==256
    _=execute(exe,room,'import','--asset','oracle-rgb.usda','--out','usda-imported.json')
    for f in ('oracle-rgb.glb','oracle-rgb.usda','glb-imported.json','usda-imported.json'):
        out[f]=digest(room/f)
    return out


def fixture_files(room):
    fixture=chart()
    p,n,c,idx=fixture
    words=precision_table()
    rc=ply_fixture(fixture,comment=False)
    (room/'wide-rgb8.ply').write_bytes(rc)
    shuffled=(b'blue',b'z',b'nx',b'red',b'x',b'nz',b'green',b'y',b'ny')
    (room/'reordered-rgb8.ply').write_bytes(ply_fixture(fixture,order=shuffled))
    for k,camera in enumerate(CAMERAS):
        packed_scene_input(room/f'oracle-{k}.json',native_control(fixture, words, camera))
        packed_scene_input(room/f'incorrect-linear-{k}.json',native_control(fixture, words, camera, wrong_encoded=True))
    p,n,i=expected_pni(fixture)
    rgb=color_bytes(c,words)
    assert native_words(json.loads((room/'oracle-0.json').read_bytes()))==(p,n,i,rgb)
    return fixture, words, {'P':sha(p),'N':sha(n),'indices':sha(i),'RGBf32':sha(rgb),
                'raw_rgb8':sha(bytes(k for row in c for k in row)),
                'srgb_256_f32le_sha256':sha(struct.pack('<256I',*words)),
                'srgb_anchors_exact_hex':{str(k):f'0x{words[k]:08x}' for k in (0,9,10,11,128,255)}}


def freeze(exe, room, mini):
    assert digest(exe)==BASE
    f,w,a = fixture_files(room)
    stage_mini(room,mini)
    red={}
    for i in ('frozen-mini.ply','wide-rgb8.ply','reordered-rgb8.ply'):
        for extra, tag, expect in [((), 'legacy', ('unsupported_ply','ply.header.vertex')),((FLAG,), 'opt-in', ('usage',FLAG))]:
            dst=i+tag+'.json'
            red[i+':'+tag]=execute(exe,room,'import','--asset',i,*extra,'--out',dst,err=expect)
            assert not (room/dst).exists()
    red['explicit export'] = execute(exe,room,'export','--scene','oracle-0.json',FLAG,'--out','absent.ply',err=('usage',FLAG))
    assert not (room/'absent.ply').exists()
    red['legacy color backend'] = execute(exe,room,'export','--scene','oracle-0.json','--out','unsupported.ply',err=('unsupported_vertex_color_backend','--out'))
    png={}
    for k,a_ in enumerate(CAMERAS):
        ok=rgb_at(exe,room,f'oracle-{k}.json',f'oracle-{k}.png')
        wrong=rgb_at(exe,room,f'incorrect-linear-{k}.json',f'incorrect-linear-{k}.png')
        assert ok!=wrong
        png[str(k)]={'linear_srgb_decode':ok,'bad_direct_byte_as_linear':wrong}
    res={'issued_release_sha256':BASE,'independent_word_oracle':a,'exact_red':red,
         'real_cpu_renders':png,'existing_color_exports':alternate_color_formats(exe,room),'plain_legacy':frozen_legacy(exe,room),
         'inputs_sha256':{i:digest(room/i) for i in ['frozen-mini.ply','wide-rgb8.ply','reordered-rgb8.ply','oracle-0.json','oracle-1.json']}}
    return res



def import_cmd(src,dst):
    return ['import','--asset',src,FLAG,'--out',dst]


def export_cmd(src,dst):
    return ['export','--scene',src,FLAG,'--out',dst]


def refuse_pair(exe, room, args, suffix, expected):
    end=room/f'refused.{suffix}'
    before={n.name for n in room.iterdir()}
    assert end.name not in before
    e=execute(exe,room,*args,'--out',end.name,err=expected)
    assert {n.name for n in room.iterdir()}==before
    end.write_bytes(SENTINEL)
    # This first error is known to precede opening the output.
    c=execute(exe,room,*args,'--out',end.name,err=expected)
    assert c==e and end.read_bytes()==SENTINEL
    assert {n.name for n in room.iterdir()}==before|{end.name}
    end.unlink()
    return e


def malformed(exe, room, valid, native, expected, fixture):
    head, body=valid.split(b'end_header\n',1)
    marked=head.replace(b'element vertex',CANONICAL+b'\nelement vertex',1)
    paths = {}
    prefix=room/'malformed.ply'
    too_big_prefix=room/'input-limit.ply'
    wrong_header_cases={
      'ascii':(head.replace(HEADER_FORMAT,b'format ascii 1.0'),('unsupported_ply','ply.header')),
      'big-endian':(head.replace(HEADER_FORMAT,b'format binary_big_endian 1.0'),('unsupported_ply','ply.header')),
      'different-version':(head.replace(b'binary_little_endian 1.0',b'binary_little_endian 2.0'),('unsupported_ply','ply.header')),
      'duplicate-field':(head.replace(b'property uchar blue\n',b'property uchar red\nproperty uchar blue\n'),('invalid_ply','ply.header.vertex')),
      'missing-channel':(head.replace(b'property uchar green\n',b''),('invalid_ply','ply.header.vertex')),
      'missing-normal':(head.replace(b'property float nz\n',b''),('invalid_ply','ply.header.vertex')),
      'unsupported-color-type':(head.replace(b'property uchar red\n',b'property float red\n'),('unsupported_ply','ply.header.vertex')),
      'wrong-coordinate-type':(head.replace(b'property float x\n',b'property double x\n'),('unsupported_ply','ply.header.vertex')),
      'alpha':(head.replace(b'property uchar green\n',b'property uchar alpha\nproperty uchar green\n'),('unsupported_ply','ply.header.vertex')),
      'UV':(head.replace(b'property float nx\n',b'property float s\nproperty float nx\n'),('unsupported_ply','ply.header.vertex')),
      'duplicate-face-list':(head+FACE+b'\n',('invalid_ply','ply.header.face')),
      'missing-face-list':(head.replace(FACE+b'\n',b''),('invalid_ply','ply.header.face')),
      'multiple-objects':(head+b'element object 1\n',('unsupported_ply','ply.header')),
      'external-material':(head.replace(b'element vertex',b'comment TextureFile sidecar.png\nelement vertex',1),('unsupported_ply','ply.header')),
      'explicit-lossy-linear-convention':(marked.replace(CANONICAL,b'comment color_space linear'),('unsupported_ply','ply.header')),
      'repeated-color-convention':(marked.replace(CANONICAL,CANONICAL+b'\n'+CANONICAL),('unsupported_ply','ply.header')),
      'vertex-cap':(head.replace(b'element vertex 256\n',b'element vertex 32769\n'),('import_limit','ply.header.vertex')),
      'triangle-cap':(head.replace(b'element face 450\n',b'element face 32769\n'),('import_limit','ply.header.face')),
      'header-cap':(head.replace(b'element vertex',b'comment '+b'x'*16384+b'\nelement vertex',1),('import_limit','ply.header')),
    }
    for k,(h,e) in wrong_header_cases.items():
        path=b'end_header\n'
        src=h+path+body
        prefix.write_bytes(src)
        paths[k]=refuse_pair(exe,room,['import','--asset',prefix.name,FLAG],'json',e)
        assert prefix.read_bytes()==src
    prefix.write_bytes(valid)
    for k,s,e in [
        ('trailing-binary',valid+b' ',('invalid_ply','ply.body')),
        ('truncated-last-index',valid[:-1],('invalid_ply','ply.body')),
        ('truncated-vertex-plane',head+b'end_header\n'+body[:24],('invalid_ply','ply.body')),
        ('nonfinite-position',head+b'end_header\n'+struct.pack('<I',0x7f800000)+body[4:],('invalid_ply','ply.vertex')),
        ('nonunit-normal',head+b'end_header\n'+body[:20]+fword(.75)+body[24:],('invalid_ply','ply.vertex.normal')),
        ('out-of-range-index',valid[:-4]+struct.pack('<i',-1),('invalid_ply','ply.face')),
        ('non-triangle',head+b'end_header\n'+body[:27*256]+bytes([4])+body[27*256+1:],('unsupported_ply','ply.face')),
    ]:
        prefix.write_bytes(s)
        paths[k]=refuse_pair(exe,room,['import','--asset',prefix.name,FLAG],'json',e)
        assert prefix.read_bytes()==s
    _=too_big_prefix.open('xb');_.truncate(16*1024*1024+1);_.close()
    paths['input-16-MiB-cap']=refuse_pair(exe,room,['import','--asset',too_big_prefix.name,FLAG],'json',('input_too_large',too_big_prefix.name))
    assert too_big_prefix.stat().st_size==16*1024*1024+1
    too_big_prefix.unlink()

    small=([(1e-8,0.,0.),(8193.,0.,0.),(8192.,1.,0.)], [(0.,0.,1.)]*3, [(0,9,10),(11,128,255),(255,0,9)], [(0,1,2)])
    prefix.write_bytes(ply_fixture(small))
    paths['coordinate-precision']=refuse_pair(exe,room,['import','--asset',prefix.name,FLAG],'json',('unsupported_ply','ply.vertex'))
    prefix.write_bytes(valid)
    paths['mixed-GLB-profile']=refuse_pair(exe,room,['import','--asset',prefix.name,FLAG,'--preserve-vertex-colors'],'json',('usage',FLAG))
    paths['append-scene']=refuse_pair(exe,room,['import','--asset',prefix.name,FLAG,'--scene',native.name],'json',('usage',FLAG))
    paths['import-wrong-suffix']=refuse_pair(exe,room,['import','--asset',prefix.name,FLAG],'glb',('output_format','--out'))
    fake_glb=room/'wrong.glb';fake_glb.write_bytes(valid)
    paths['wrong-input-suffix']=refuse_pair(exe,room,['import','--asset',fake_glb.name,FLAG],'json',('usage',FLAG))
    paths['export-wrong-suffix']=refuse_pair(exe,room,['export','--scene',native.name,FLAG],'glb',('output_format','--out'))
    paths['export-mixed-options']=refuse_pair(exe,room,['export','--scene',native.name,FLAG,'--preserve-usda-vertex-colors'],'ply',('usage',FLAG))

    # Export validates committed f32 values, not the preimage guessed by
    # rounding a byte. Signed zero is valid native but not a native RGB code.
    wrong=room/'reject-native.json'
    for k,raw_bits in [('nonrepresentable-color',0x3f000000),('negative-zero',0x80000000),('subnormal',1)]:
        obj=json.loads(native.read_bytes())
        geo=obj['objects'][0]['geometry']
        rgb=base64.b64decode(geo['rgb_f32le'])
        geo['rgb_f32le']=base64.b64encode(struct.pack('<I',raw_bits)+rgb[4:]).decode()
        write_json(wrong,obj)
        paths[k]=execute(exe,room,*export_cmd(wrong.name,'refused.ply'),err=('nonrepresentable_ply_vertex_color','objects[0].geometry.rgb_f32le[0]'))
        assert not (room/'refused.ply').exists()
    for k,m,field,expected_path in [
        ('nonneutral-material', {'roughness':.75}, 'material', 'objects[0].material'),
        ('negative-zero-metallic', {'metallic':-0.}, 'material', 'objects[0].material'),
        ('double-sided', {'double_sided':True}, 'object','objects[0]'),
    ]:
        obj=json.loads(native.read_bytes())
        if field=='object':
            obj['objects'][0].update(m)
        else:
            obj['objects'][0][field].update(m)
        write_json(wrong,obj)
        paths[k]=execute(exe,room,*export_cmd(wrong.name,'refused.ply'),err=('unsupported_ply_vertex_colors',expected_path))
        assert not (room/'refused.ply').exists()
    write_json(wrong,{'version':1,'camera':CAMERAS[0],'light':LIGHT,'objects':[{'id':'box',
        'position':[0,0,0],'material':DEFAULT,'geometry':{'kind':'box','size':[1,1,1]}}]})
    paths['plain-box-not-color-mesh']=execute(exe,room,*export_cmd(wrong.name,'refused.ply'),err=('unsupported_ply_vertex_colors','objects[0].geometry'))
    assert not (room/'refused.ply').exists()
    return paths


def occupied(exe, room, source, outfile_suffix):
    path=room/('already.'+outfile_suffix)
    sentinel=room/'sentinel-keep'
    sentinel.write_bytes(SENTINEL)
    args=export_cmd if outfile_suffix=='ply' else import_cmd
    outcomes={}
    for mode in ('file','link','dangling'):
        if mode=='file':path.write_bytes(SENTINEL)
        else:path.symlink_to(sentinel.name if mode=='link' else 'should-remain-missing')
        outcomes[mode]=execute(exe,room,*args(source,path.name),err=('output_conflict',path.name))
        assert sentinel.read_bytes()==SENTINEL
        assert path.is_symlink()==(mode!='file')
        if mode=='file':assert path.read_bytes()==SENTINEL
        elif mode=='link':assert os.readlink(path)==sentinel.name
        else:assert os.readlink(path)=='should-remain-missing' and not (room/'should-remain-missing').exists()
        path.unlink()
    sentinel.unlink()
    return outcomes


def race(exe, room, args, target):
    """Observe our new temp leaf through Linux inotify, then create an ordinary competing destination."""
    assert not target.exists()
    libc=ctypes.CDLL(None,use_errno=True)
    fd=libc.inotify_init1(os.O_CLOEXEC|os.O_NONBLOCK); assert fd>=0
    assert libc.inotify_add_watch(fd,os.fsencode(room),0x100)>=0
    poll=select.poll();poll.register(fd,select.POLLIN)
    cpu=min(os.sched_getaffinity(0))
    proc=subprocess.Popen(['taskset','-c',str(cpu),exe,*args],cwd=room,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    created=False
    try:
        for i in range(60):
            if not poll.poll(100) and proc.poll() is not None:break
            try: raw=os.read(fd,65536)
            except BlockingIOError:continue
            at=0
            while at+16<=len(raw):
                _,_,_,n=struct.unpack_from('=iIII',raw,at)
                name=raw[at+16:at+16+n].split(b'\0',1)[0].decode()
                at+=16+n
                if name.startswith(f'.rozz-{proc.pid}-') and name.endswith('.tmp'):
                    with target.open('xb') as f:f.write(SENTINEL)
                    created=True
            if created:break
        so,se=proc.communicate(timeout=20)
        assert created and not so and proc.returncode!=0, (args,proc.returncode,so[:300],se[:350])
        assert target.read_bytes()==SENTINEL
        assert not any(n.name.startswith('.rozz-') for n in room.iterdir())
        e=json.loads(se)['error'];assert (e['code'],e['path'])==('output_conflict',target.name)
        return {'late_writer_before_publish':True,'error':e,'no_temporary_output':True,'sentinel_unmodified':True}
    finally:
        os.close(fd)


def compare(exe, room, baseline, old_dir, mini):
    f,w,a = fixture_files(room)
    assert a==baseline['independent_word_oracle']
    stage_mini(room,mini)
    assert all(digest(room/p)==k for p,k in baseline['inputs_sha256'].items())
    assert frozen_legacy(exe,room)==baseline['plain_legacy']
    assert alternate_color_formats(exe,room)==baseline['existing_color_exports']
    for i in ('frozen-mini.ply','wide-rgb8.ply','reordered-rgb8.ply'):
        new=execute(exe,room,'import','--asset',i,'--out','must-not-write.json',
                    err=('unsupported_ply','ply.header.vertex'))
        assert new==baseline['exact_red'][i+':legacy'] and not (room/'must-not-write.json').exists()
    assert execute(exe,room,'export','--scene','oracle-0.json','--out','must-not-write.ply',err=('unsupported_vertex_color_backend','--out'))==baseline['exact_red']['legacy color backend']
    assert not (room/'must-not-write.ply').exists()

    control_words=(*expected_pni(f),color_bytes(f[2],w))
    neutral_words=[]
    for src,end in [('frozen-mini.ply','mini-native.json'),('wide-rgb8.ply','imported-native.json'),('reordered-rgb8.ply','reordered-native.json')]:
        rec=execute(exe,room,*import_cmd(src,end))
        want=3 if src=='frozen-mini.ply' else 256
        assert (rec['scope'],rec['format'],rec['color_encoding'],rec['vertex_color_rows'])==('static_ply_srgb8_vertex_colors','ply','sRGB8',want)
        if want==256:
            assert native_words(json.loads((room/end).read_bytes()))==control_words
            neutral_words.append(digest(room/end))
    assert len(set(neutral_words))==1

    sourcefree=room/'source-free'
    sourcefree.mkdir()
    original=room/'imported-native.json'
    moved=sourcefree/'moved-native.json'
    original.rename(moved)
    assert not list(sourcefree.glob('*.ply')) and not original.exists()
    original_inputs=('frozen-mini.ply','wide-rgb8.ply','reordered-rgb8.ply')
    held_sources=room/'withheld-wire'
    held_sources.mkdir()
    for i in original_inputs:
        assert digest(room/i)==baseline['inputs_sha256'][i]
        (room/i).rename(held_sources/i)
    assert all(not (room/i).exists() for i in original_inputs)
    assert native_words(json.loads(moved.read_bytes()))==control_words

    canonical=ply_fixture(f)
    for name in ('canonical.ply','canonical-repeat.ply'):
        report=execute(exe,sourcefree,*export_cmd(moved.name,name))
        assert (report['scope'],report['color_encoding'],report['format'],report['vertex_color_rows'])==('static_ply_srgb8_vertex_colors','sRGB8','ply',256)
        raw=(sourcefree/name).read_bytes()
        assert report['output_bytes']==len(raw)
        assert canonical_readback(raw)==(*control_words[:3],bytes(k for row in f[2] for k in row))
        assert raw==canonical, ('canonical chart differs from independent complete wire',len(raw),len(canonical))
    execute(exe,sourcefree,*import_cmd('canonical.ply','again.json'))
    assert native_words(json.loads((sourcefree/'again.json').read_bytes()))==control_words
    draw={}
    for i,camera in enumerate(CAMERAS):
        reopened=json.loads(moved.read_bytes())
        reopened.update(camera=camera,light=LIGHT)
        path=sourcefree/f'reopened-{i}.json'
        write_json(path,reopened)
        actual=rgb_at(exe,sourcefree,path.name,f'reopened-{i}.png')
        expected=baseline['real_cpu_renders'][str(i)]
        old=(old_dir/f'oracle-{i}.png').read_bytes()
        bad=(old_dir/f'incorrect-linear-{i}.png').read_bytes()
        assert actual==sha(old)==expected['linear_srgb_decode'] and sha(bad)==expected['bad_direct_byte_as_linear']
        info,rgb,_=decoded_reference_rgb((sourcefree/f'reopened-{i}.png').read_bytes(), *RESOLUTION)
        _,before,_=decoded_reference_rgb(old,*RESOLUTION)
        _,wrong,_=decoded_reference_rgb(bad,*RESOLUTION)
        assert info['channels']==3 and info['nonuniform'] and rgb==before
        wrong_pixels=sum(rgb[k:k+3]!=wrong[k:k+3] for k in range(0,len(rgb),3))
        assert wrong_pixels>0
        draw[str(i)]={'png':actual,'decoded_rgb':info['pixel_sha256'],'differing_pixels_if_srgb_bytes_treated_as_linear':wrong_pixels}
    execute(exe,sourcefree,'export','--scene','reopened-0.json','--out','reopened-as-glb.glb')
    glb=(sourcefree/'reopened-as-glb.glb').read_bytes()
    assert glb_words(glb)==control_words
    assert sha(glb)==baseline['existing_color_exports']['oracle-rgb.glb']
    assert all(not (room/i).exists() for i in original_inputs)
    for i in original_inputs:
        (held_sources/i).rename(room/i)
        assert digest(room/i)==baseline['inputs_sha256'][i]
    # Check same-volume exact rebase on supported >8192 coordinates, not
    # a blanket drop of translated PLY meshes; counterpart fails above.
    big=([(8192.25,0.,-0.),(8193.,0.,0.),(8192.75,1.,0.)], [(0.,-0.,1.)]*3, [(0,9,10),(11,128,255),(255,0,9)], [(0,1,2)])
    (sourcefree/'exact-rebase.ply').write_bytes(ply_fixture(big))
    execute(exe,sourcefree,*import_cmd('exact-rebase.ply','exact-rebase.json'))
    assert native_words(json.loads((sourcefree/'exact-rebase.json').read_bytes()))==(*expected_pni(big),color_bytes(big[2],w))
    execute(exe,sourcefree,*export_cmd('exact-rebase.json','exact-rebase-back.ply'))
    assert (sourcefree/'exact-rebase-back.ply').read_bytes()==(sourcefree/'exact-rebase.ply').read_bytes()
    malformed_guards=malformed(exe,room,(room/'wide-rgb8.ply').read_bytes(),moved,baseline,f)
    hold={k:occupied(exe,room,str(src),k) for k,src in (('json',(room/'wide-rgb8.ply').name),('ply',moved))}
    cap=grid(256,128,cap=True)
    d=room/'maximum-profile.ply'
    d.write_bytes(ply_fixture(cap))
    cap_rec=execute(exe,room,*import_cmd(d.name,'maximum-profile.json'))
    assert cap_rec['vertex_color_rows']==32768 and cap_rec['import']['triangles']==32768 and cap_rec['output_bytes'] < SCENE_CAP
    big_native=room/'maximum-profile.json'
    inp_digest=digest(d); sn_digest=digest(big_native)
    assert native_words(json.loads(big_native.read_bytes()))==(*expected_pni(cap),color_bytes(cap[2],w))
    execute(exe,room,*export_cmd(big_native.name,'maximum-profile-back.ply'))
    assert (room/'maximum-profile-back.ply').read_bytes()==d.read_bytes()
    ir=race(exe,room,import_cmd(d.name,'racing.json'),room/'racing.json')
    er=race(exe,room,export_cmd(big_native.name,'racing.ply'),room/'racing.ply')
    assert digest(big_native)==sn_digest and digest(d)==inp_digest
    return {'candidate_exe_sha256':digest(exe),'independent_word_oracle':a,'canonical_chart_ply_sha256':sha(canonical),
            'same_exact_clean_legacy_ascii_be_le_and_pieces':True,'same_exact_previous_GLB_and_USDA_controls':True,
            'source_free_render_and_reexport':True,'actual_candidate_cpu_exact_reference_PNGs':draw,
            'exact_GLTF_render_ready_asset_from_PLY_restore':sha(glb),'raw_depth_in_cli':False,
            'valid_nearby_coordinate_exact_rebase_sha256':digest(sourcefree/'exact-rebase-back.ply'),
            'guard_count':len(malformed_guards)+sum(map(len,hold.values()))+2, 'typed_malformed_and_scope_guards':malformed_guards,
            'existing_and_symlink_refusals':hold,'actual_competing_writer_import':ir,'actual_competing_writer_export':er,
            'exact_max_profile':{'vertices':32768,'triangles':32768,'native_bytes':big_native.stat().st_size,
              'ply_sha256':inp_digest,'native_sha256':sn_digest,'import_and_export_equal':True}}


def main():
    if not __debug__:
        raise SystemExit('Run tests without -O')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--binary',type=Path,required=True)
    ap.add_argument('--proof-dir',type=Path,required=True)
    ap.add_argument('--issued-mini',type=Path,help='Optional supplied exact 377 B RED input; it is regenerated when omitted')
    ap.add_argument('--issued-receipt',type=Path,help='Run full new profile verification against this exact previously frozen R132 evidence')
    ap.add_argument('--issued-receipt-sha256')
    ap.add_argument('--candidate-sha256',help='Pin the exact assembled Linux binary before and after an opt-in replay')
    p=ap.parse_args();room=p.proof_dir.resolve(); exe=p.binary.resolve(); mini=p.issued_mini.resolve() if p.issued_mini else None
    room.mkdir(parents=True,exist_ok=False)
    if p.issued_receipt:
        assert digest(p.issued_receipt)==p.issued_receipt_sha256
        candidate_sha=digest(exe)
        if p.candidate_sha256:
            assert candidate_sha==p.candidate_sha256
        binary_stat=exe.stat()
        baseline=json.loads(p.issued_receipt.read_bytes())
        result=compare(exe,room,baseline,p.issued_receipt.resolve().parent,mini)
        binary_after=exe.stat()
        def own_stamp(x):
            return (x.st_dev,x.st_ino,x.st_size,x.st_mtime_ns,x.st_ctime_ns)
        assert own_stamp(binary_stat)==own_stamp(binary_after) and digest(exe)==candidate_sha==result['candidate_exe_sha256']
        result['issued_red_and_control_sha256']=p.issued_receipt_sha256
        receipt(room/'R134-PLY-sRGB8-candidate-replay.json',result)
    else:
        result=freeze(exe,room,mini)
        receipt(room/'R134-PLY-frozen-RED-and-independent-oracle.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
