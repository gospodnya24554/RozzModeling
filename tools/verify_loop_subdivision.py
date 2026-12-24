#!/usr/bin/env python3
"""Independent exact one-step Loop bake and frozen/green actual CLI replay."""

import argparse
import base64
import copy
from decimal import Decimal as D, localcontext
import hashlib
import json
import math
from pathlib import Path
import select
import struct
import subprocess
import tempfile
import zlib

FROZEN = 'da4da466c7376f8712e191d0f90796e67c62ec14514ac6c02a0039936f9e8f60'
TETRA_GLB = 'd7c9ec819a3b05885d168a75f64dec3b11d45f06c1924006b156c0d148aa5db1'
FIXTURE = Path(__file__).resolve().parents[1] / 'tests/fixtures/loop-subdivision-r134.json'
MOD = {'kind': 'loop_subdivide', 'levels': 1}
W, H = 137, 83


def sha(data):
    return hashlib.sha256(data).hexdigest()


def f32(n):
    return struct.unpack('<f', struct.pack('<f', float(n)))[0]


def mesh(positions, indices):
    return {'kind': 'mesh', 'positions': positions, 'indices': indices}


def modified(source, modifiers=None):
    return {'kind': 'modified', 'source': source, 'modifiers': [MOD] if modifiers is None else modifiers}


def specimen(geometry, offset=(0, 0, 0)):
    return {'version': 1, 'camera': {'eye': [1, 1, 5], 'target': [0, 0, 0], 'fov_y_deg': 40},
            'light': {'direction': [.25, 1, .75], 'color': [1, 1, 1], 'intensity': 2},
            'objects': [{'id': 'specimen', 'position': list(offset), 'geometry': geometry,
                         'material': {'base_color': [1, 1, 1], 'roughness': .8, 'metallic': 0}}]}


def substitute(scene, geometry):
    other = copy.deepcopy(scene)
    other['objects'][0]['geometry'] = geometry
    return other


def oracle(geometry):
    """Independent incidence from sets and pair membership; Decimal masks.

    No production order of accumulation, normals, or face discovery is used.
    Only the external ordered P/I contract is shared.
    """
    coords = geometry['positions']
    seq = geometry['indices']
    faces = list(zip(seq[::3], seq[1::3], seq[2::3]))
    opposite = {}
    for tri in faces:
        for apex in tri:
            edge = tuple(sorted(set(tri) - {apex}))
            opposite.setdefault(edge, []).append(apex)
    edges = list(sorted(opposite))
    with localcontext() as ctx:
        ctx.prec = 70
        p = [tuple(D(x) for x in q) for q in coords]
        final = []
        for i, old in enumerate(p):
            nbr = {e[0] + e[1] - i for e in edges if i in e}
            bound = {e[0] + e[1] - i for e in edges if i in e and len(opposite[e]) == 1}
            if bound:
                assert len(bound) == 2
                a, b = bound
                row = [D(3) * q / 4 + (p[a][j] + p[b][j]) / 8 for j, q in enumerate(old)]
            else:
                n = len(nbr)
                # Exact cos(2*pi/n) for the frozen fixture's 3 and 5 valences.
                cosine = {3: -D(1) / 2, 5: (D(5).sqrt() - 1) / 4}[n]
                beta = (D(5) / 8 - (D(3) / 8 + cosine / 4) ** 2) / n
                row = [(1 - n * beta) * old[j] + beta * sum(p[k][j] for k in nbr) for j in range(3)]
            final.append([f32(x) for x in row])
        for a, b in edges:
            incident = opposite[a, b]
            if len(incident) == 2:
                c, d = incident
                final.append([f32((3 * (p[a][j] + p[b][j]) + p[c][j] + p[d][j]) / 8) for j in range(3)])
            else:
                assert len(incident) == 1
                final.append([f32((p[a][j] + p[b][j]) / 2) for j in range(3)])
    e = {key: len(p) + i for i, key in enumerate(edges)}
    def mid(x, y):
        return e[tuple(sorted((x, y)))]
    final_indices = []
    for a, b, c in faces:
        u, v, w = mid(a, b), mid(b, c), mid(c, a)
        final_indices.extend([a, u, w, b, v, u, c, w, v, u, v, w])
    return mesh(final, final_indices)


def frozen_fixtures():
    cases = (
        ('tetra', mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
                       [0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3]), (0, 0, 0), (10, 16)),
        ('open-strip', mesh([[-1, -.625, 0], [.875, -.5, .125], [.625, .875, .375], [-.75, .625, -.25]],
                            [0, 1, 2, 0, 2, 3]), (.3125, -.15625, .21875), (9, 8)),
        ('asymmetric-fan', mesh([[.125, .375, .75], [-1, -.75, 0], [.625, -.875, .125],
                                 [1.25, .25, -.25], [.125, 1.125, .25], [-1, .625, -.125]],
                                [0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 5, 0, 5, 1]),
         (.3125, -.15625, .21875), (16, 20)),
    )
    result = []
    for name, g, offset, counts in cases:
        scene = specimen(g, offset)
        baked = oracle(g)
        assert (len(baked['positions']), len(baked['indices']) // 3) == counts
        assert any(p != q for p, q in zip(g['positions'], baked['positions']))
        if name == 'asymmetric-fan':
            # A common alternative valence weight would move the peak by a visible amount.
            wrong_z = g['positions'][0][2] * (1 - 3 / 8)
            assert abs(baked['positions'][0][2] - wrong_z) > .03
            scene['objects'].append({'id': 'receiver', 'position': [0, -1.05, -.15],
                                     'geometry': {'kind': 'box', 'size': [5, .2, 4]},
                                     'material': {'base_color': [.23, .42, .61], 'roughness': .71, 'metallic': .0625}})
        result.append({'name': name, 'scene': scene, 'baked_geometry': baked})
    return result


def compact(doc):
    return json.dumps(doc, separators=(',', ':'), allow_nan=False).encode()


def write(path, doc):
    path.write_bytes(compact(doc))
    return path


def run(exe, *args, good=True):
    p = subprocess.run([exe, *map(str, args)], capture_output=True, timeout=30)
    assert (p.returncode == 0) == good, (args, p.returncode, p.stdout, p.stderr)
    assert not (p.stderr if good else p.stdout), (args, p.stdout, p.stderr)
    data = json.loads(p.stdout if good else p.stderr)
    assert data['ok'] == good, (args, data)
    return data


def export(exe, src, out, *, good=True):
    return run(exe, 'export', '--scene', src, '--out', out, good=good)


def render(exe, src, out, *extra):
    run(exe, 'render', '--backend', 'cpu', '--scene', src, '--width', W, '--height', H, '--out', out, *extra)
    return out


def glb(path):
    data = path.read_bytes()
    magic, version, total, json_len, tag = struct.unpack_from('<4sIII4s', data)
    assert (magic, version, total, tag) == (b'glTF', 2, len(data), b'JSON')
    doc = json.loads(data[20:20 + json_len]); stride = 20 + json_len
    binary_len, bin_tag = struct.unpack_from('<I4s', data, stride)
    assert bin_tag == b'BIN\0' and stride + 8 + binary_len == len(data)
    def table(k):
        a = doc['accessors'][k]
        b = doc['bufferViews'][a['bufferView']]
        form = struct.Struct('<' + {5123:'H', 5125:'I', 5126:'f'}[a['componentType']] * {'VEC3':3, 'SCALAR':1}[a['type']])
        off = stride + 8 + b.get('byteOffset', 0) + a.get('byteOffset', 0)
        step = b.get('byteStride', form.size)
        return [form.unpack_from(data, off + i * step) for i in range(a['count'])]
    result = []
    for m in doc['meshes']:
        for p in m['primitives']:
            attrs = p['attributes']; assert set(attrs) == {'POSITION', 'NORMAL'} and p.get('mode', 4) == 4
            result.append((table(attrs['POSITION']), table(attrs['NORMAL']), [i for (i,) in table(p['indices'])]))
    assert not any(k in doc for k in ('skins', 'animations', 'images', 'textures'))
    return result


def png_rgb(path):
    src = path.read_bytes()
    assert src[:8] == b'\x89PNG\r\n\x1a\n'
    at, packed = 8, bytearray()
    while at < len(src):
        n, kind = struct.unpack_from('>I4s', src, at)
        block = src[at + 8:at + 8 + n]
        assert zlib.crc32(kind + block) == struct.unpack_from('>I', src, at + 8 + n)[0]
        if kind == b'IHDR':
            assert struct.unpack('>IIBBBBB', block) == (W, H, 8, 2, 0, 0, 0)
        elif kind == b'IDAT':
            packed.extend(block)
        at += n + 12
    stream = zlib.decompress(packed); step = W * 3
    assert len(stream) == (step + 1) * H
    prior, rgb = bytearray(step), bytearray()
    for y in range(H):
        at = y * (step + 1); flt = stream[at]; cur = bytearray()
        assert 0 <= flt <= 4
        for i, datum in enumerate(stream[at + 1:at + 1 + step]):
            a = cur[i - 3] if i >= 3 else 0; b = prior[i]; c = prior[i - 3] if i >= 3 else 0
            if flt == 4:
                dist = [abs(b-c), abs(a-c), abs(a+b-2*c)]
                delta = (a, b, c)[dist.index(min(dist))]
            else:
                delta = (0, a, b, (a+b)//2)[flt]
            cur.append((datum + delta) & 255)
        rgb.extend(cur); prior = cur
    return bytes(rgb)


def words(entries):
    return b''.join(struct.pack('<3f', *row) for row in entries)


def expected_glb(case, actual):
    positions, normals, indices = glb(actual)[0]
    g = case['baked_geometry']; origin = case['scene']['objects'][0]['position']
    want = [tuple(f32(f32(x) + f32(o)) for x, o in zip(row, origin)) for row in g['positions']]
    assert words(positions) == words(want), (case['name'], positions, want)
    assert indices == g['indices']
    sums = [[0., 0., 0.] for _ in want]
    for a, b, c in zip(indices[::3], indices[1::3], indices[2::3]):
        x,y,z = [want[b][i] - want[a][i] for i in range(3)]
        u,v,w = [want[c][i] - want[a][i] for i in range(3)]
        for idx in (a, b, c):
            for i, d in enumerate((y*w-z*v, z*u-x*w, x*v-y*u)):
                sums[idx][i] += d
    err = max(math.dist(n, [x/math.hypot(*v) for x in v]) for n, v in zip(normals, sums))
    assert len(normals) == len(want) and err < 2e-6 and all(abs(math.hypot(*v)-1) < 1e-6 for v in normals), err
    return {'vertices': len(want), 'triangles': len(indices)//3, 'P_sha256': sha(words(positions)),
            'N_sha256': sha(words(normals)), 'I_u32le_sha256': sha(struct.pack(f'<{len(indices)}I', *indices)),
            'f64_normal_max_vector_error': err}


def batch(*operations):
    return {'version': 1, 'commands': operations}


def geometry_edit(geometry):
    return {'op': 'modify_object', 'id': 'specimen', 'geometry': geometry}


def playback(exe, work, case, red):
    scene = case['scene']; coarse_g = scene['objects'][0]['geometry']
    source = write(work/'coarse.json', scene); snap = source.read_bytes()
    wrapped = modified(coarse_g)
    active = write(work/'modified.json', substitute(scene, wrapped))
    baked = write(work/'baked.json', substitute(scene, case['baked_geometry']))
    exported = work/'coarse.glb'; export(exe, source, exported)
    c_png = render(exe, source, work/'coarse.png')
    b_glb = work/'baked.glb'; export(exe, baked, b_glb)
    b_png = render(exe, baked, work/'baked.png')
    expected = expected_glb(case, b_glb)
    rgb0, rgb1 = png_rgb(c_png), png_rgb(b_png)
    changed = sum(a != b for a,b in zip(zip(rgb0[::3],rgb0[1::3],rgb0[2::3]), zip(rgb1[::3],rgb1[1::3],rgb1[2::3])))
    assert changed > 30, (case['name'], changed)
    result = {'coarse_glb_sha256': sha(exported.read_bytes()), 'coarse_png_sha256': sha(c_png.read_bytes()),
              'baked_glb_sha256': sha(b_glb.read_bytes()), 'baked_png_sha256': sha(b_png.read_bytes()),
              'baked_decoded_rgb_sha256': sha(rgb1), 'coarse_to_baked_changed_pixels': changed,
              'independent_geometry': expected}
    if case['name'] == 'tetra':
        assert result['coarse_glb_sha256'] == TETRA_GLB
    out = work/'generated.glb'
    if red:
        refusal = export(exe, active, out, good=False)
        assert refusal['error']['code'] == 'invalid_json' and 'loop_subdivide' in refusal['error']['message']
        assert not out.exists() and source.read_bytes() == snap
        result['frozen_red'] = refusal['error']
        return result
    export(exe, active, out)
    assert expected_glb(case, out) == expected and out.read_bytes() == b_glb.read_bytes()
    wrapped_png = render(exe, active, work/'generated.png')
    assert wrapped_png.read_bytes() == b_png.read_bytes() and png_rgb(wrapped_png) == rgb1
    commands = write(work/'edit.json', batch(geometry_edit(wrapped)))
    script = work/'edit.rozz'
    script.write_text('edit "specimen" { geometry: ' + rozz(wrapped) + ' }\n')
    json_save, script_save = work/'saved.json', work/'from-script.json'
    run(exe, 'apply', '--scene', source, '--commands', commands, '--out', json_save)
    run(exe, 'apply', '--scene', source, '--script', script, '--out', script_save)
    assert json_save.read_bytes() == script_save.read_bytes() and json.loads(json_save.read_bytes()) == substitute(scene, wrapped)
    assert render(exe, source, work/'command-render.png', '--commands', commands).read_bytes() == b_png.read_bytes()
    undo = write(work/'remove.json', batch(geometry_edit(coarse_g)))
    restored = work/'restored.json'
    run(exe, 'apply', '--scene', json_save, '--commands', undo, '--out', restored)
    assert json.loads(restored.read_bytes()) == scene
    restore_glb = work/'restored.glb'; export(exe, restored, restore_glb)
    assert restore_glb.read_bytes() == exported.read_bytes()
    assert render(exe, restored, work/'restored.png').read_bytes() == c_png.read_bytes()
    assert source.read_bytes() == snap and json.loads(active.read_bytes()) == substitute(scene, wrapped)
    moved = work/'empty-reopen'; moved.mkdir(); portable = moved/'only-project.json'; json_save.rename(portable)
    for path in (source, active, baked, script, commands, script_save):
        path.unlink()
    assert [p.name for p in moved.iterdir()] == [portable.name]
    reopened = moved/'reopened.glb'; export(exe, portable, reopened)
    assert reopened.read_bytes() == b_glb.read_bytes()
    assert render(exe, portable, moved/'reopened.png').read_bytes() == b_png.read_bytes()
    result.update({'exact_candidate_to_baked_glb_and_cpu_png': True,
                   'json_script_save_and_source_free_move_reopen_exact': True, 'remove_restores_exact_glb_and_png': True,
                   'saved_source_descriptor_sha256': sha(compact(coarse_g))})
    return result


def rozz(node):
    """Existing script's object syntax, independent of engine serialization."""
    if isinstance(node, dict):
        return '{' + ','.join(k+':'+rozz(v) for k,v in node.items()) + '}'
    if isinstance(node, (list, tuple)):
        return '[' + ','.join(map(rozz, node)) + ']'
    return compact(node).decode()


def texture_image():
    def chunk(tag, b):
        return struct.pack('>I', len(b)) + tag + b + struct.pack('>I', zlib.crc32(tag+b))
    png = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB',1,1,8,2,0,0,0))
           + chunk(b'sRGB', b'\0') + chunk(b'IDAT', zlib.compress(bytes([0,154,66,231]))) + chunk(b'IEND', b''))
    return base64.b64encode(png).decode()


def negative(exe, work, case):
    coarse = case['scene']; g = coarse['objects'][0]['geometry']
    valid = substitute(coarse, modified(g)); checks = {}
    def failure(tag, doc, expected):
        src = write(work/(tag+'.json'), doc)
        fresh = work/(tag+'.missing.glb')
        sentinel = work/(tag+'.sentinel.glb'); sentinel.write_bytes(b'protected old destination\0')
        snapshot = src.read_bytes()
        for out in (fresh, sentinel):
            refusal = export(exe, src, out, good=False)['error']
            assert refusal['code'] == expected, (tag, refusal)
        assert not fresh.exists() and sentinel.read_bytes() == b'protected old destination\0' and src.read_bytes() == snapshot
        checks[tag] = {'code': expected, 'path': refusal['path'], 'no_creation_or_overwrite': True}
    def attached(m):
        return substitute(coarse, m)
    def level(value):
        return attached(modified(g, [dict(MOD, levels=value)]))
    for tag, m in (('null-level', dict(MOD, levels=None)), ('missing-level', {'kind':MOD['kind']}),
                   ('fractional', dict(MOD, levels=1.5)), ('unknown-key', dict(MOD, unknown=0)), ('null-entry', None)):
        failure(tag, attached(modified(g, [m])), 'invalid_json')
    failure('null-modifiers', attached({'kind':'modified','source':g,'modifiers':None}), 'invalid_json')
    for n in (0, 2):
        failure('wrong-level-'+str(n), level(n), 'invalid_range')
    rotate = {'kind':'rotate','degrees':[0,0,0]}
    for tag, stack in (('prefix',[rotate,MOD]), ('suffix',[MOD,rotate]), ('second-subdivision',[MOD,MOD])):
        failure(tag, attached(modified(g, stack)), 'loop_subdivide_scope')
    for tag, x in (('nested', modified(g,[rotate])), ('box', {'kind':'box','size':[1,1,1]}),
                   ('rig', {'kind':'human','height':1.8,'build':0,'shoulder_width':0,'age':30}),
                   ('normals', dict(g,normals=[[0,0,1]]*4)), ('uv', dict(g, uv=[[0,0],[1,0],[0,1],[1,1]]))):
        failure(tag, attached(modified(x)), 'loop_subdivide_scope')
    b64 = lambda b: base64.b64encode(b).decode()
    packed_rgb = {'kind':'mesh_compact_rgb','positions':b64(words(g['positions'])),
                  'indices':'u16le:'+b64(struct.pack('<12H',*g['indices'])),
                  'normals':b64(words([[0,0,1]]*4)), 'rgb_f32le':b64(words([[.2,.3,.4]]*4))}
    failure('vertex-rgb', attached(modified(packed_rgb)), 'loop_subdivide_scope')
    for tag, field, binding in (('double-sided','double_sided',True),
                                ('texture-opaque','base_color_texture',{'image':0,'alpha_factor':1}),
                                ('texture-mask','base_color_texture',{'image':0,'alpha_factor':.75,'alpha_cutoff':.5}),
                                ('texture-roughness','metallic_roughness_texture',{'image':0}),
                                ('texture-normal','normal_texture',{'image':0,'scale':1,'tangents_f32le':b64(struct.pack('<16f',*([1.,0.,0.,1.]*4)))})):
        doc = copy.deepcopy(valid)
        doc['objects'][0][field] = binding
        if tag != 'double-sided':
            doc['images'] = [texture_image()]
        failure(tag, doc, 'loop_subdivide_scope')
    nonmanifold_p = [[-1,0,0],[1,0,0],[0,1,0],[0,-.8,0],[0,.2,1]]
    closed_p = g['positions'] + [[-2,0,0],[0,-1,0],[0,0,-1]]
    topology = (
        ('partial-face', dict(g, indices=[0,1,2,3])),
        ('empty-faces', dict(g, indices=[])),
        ('index-outside', dict(g, indices=[5,*g['indices'][1:]])),
        ('indices-repeated', dict(g, indices=[0,0,*g['indices'][2:]])),
        ('duplicate', mesh(g['positions'][:3], [0,1,2,0,1,2])),
        ('reversed-duplicate', mesh(g['positions'][:3], [0,1,2,0,2,1])),
        ('too-many-incident', mesh(nonmanifold_p,[0,1,2,1,0,3,0,1,4])),
        ('same-edge-orientation', mesh(nonmanifold_p[:4],[0,1,2,0,1,3])),
        ('open-bow-tie', mesh([[0,0,0],[1,0,0],[0,1,0],[-1,0,0],[0,-1,0]],[0,1,2,0,3,4])),
        ('closed-bow-tie', mesh(closed_p,g['indices']+[0,4,5,0,6,4,4,6,5,5,6,0])),
        ('unused', dict(g, positions=g['positions']+[[4,4,4]])),
    )
    # Positive proof these topology-only refusals were not ordinary Mesh schema failures.
    for tag, geometry in topology:
        if tag in ('duplicate','too-many-incident','open-bow-tie','closed-bow-tie','same-edge-orientation'):
            export(exe, write(work/(tag+'.coarse.json'), attached(geometry)), work/(tag+'.coarse.glb'))
        failure(tag, attached(modified(geometry)), 'loop_subdivide_topology')
    failure('collinear', attached(modified(mesh([[0,0,0],[1,0,0],[2,0,0]],[0,1,2]))), 'loop_subdivide_precision')
    # Edge 0-1 midpoint and edge 0-2 interior rule both land at (.5,0,0).
    local_fold = mesh([[0,0,0],[1,0,0],[1,1,0],[0,-3,0]], [0,1,2,0,2,3])
    export(exe, write(work/'local-fold.coarse.json', attached(local_fold)), work/'local-fold.coarse.glb')
    failure('child-collapses-locally', attached(modified(local_fold)), 'loop_subdivide_precision')
    diverse = mesh([[0,0,0],[.0006,0,0],[0,.0006,0]], [0,1,2])
    placed = specimen(diverse, (8192,8192,0))
    export(exe, write(work/'precision.coarse.json', placed), work/'precision.coarse.glb')
    failure('child-collapses-at-placement', substitute(placed, modified(diverse)), 'loop_subdivide_precision')
    failure('over-face-cap', attached(modified(mesh(g['positions'],[0,1,2]*16_385))), 'budget_exceeded')
    source = write(work/'transaction-source.json', coarse); snapshot = source.read_bytes()
    move = {'op':'modify_object','id':'specimen','position':[.25,0,0]}
    invalid = modified(g, [dict(MOD,levels=2)])
    commands = write(work/'two-command.json',batch(move,geometry_edit(invalid)))
    script = work/'two-command.rozz'
    script.write_text('edit "specimen" { position: [.25,0,0] }\nedit "specimen" {geometry: '+rozz(invalid)+'}\n')
    active = work/'prior.json'; active.write_bytes(b'already complete\0')
    absent = work/'no-partial.json'
    for flag, payload in (('--commands',commands), ('--script',script)):
        for out in (source, active, absent):
            err = run(exe,'apply','--scene',source,flag,payload,'--out',out,good=False)['error']
            assert err['code'] == 'invalid_range' and err['path'] == 'commands[1].objects[0].geometry.modifiers[0].levels', err
            assert source.read_bytes() == snapshot and active.read_bytes() == b'already complete\0' and not absent.exists()
        checks[flag+'-failed-batch'] = {'code':err['code'], 'path':err['path'], 'no_creation_or_overwrite':True}
    return checks, mcp_apply(exe, source, coarse, g, move, invalid)


def mcp_apply(exe, source, coarse, g, move, invalid):
    """Actual shared transaction in each stdio frame protocol."""
    results = {}
    for modern in (False, True):
        with subprocess.Popen([exe,'mcp','--scene',source], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) as p:
            serial = 0
            def send(method, params, notification=False):
                nonlocal serial
                serial += 1
                request = {'jsonrpc':'2.0','method':method,'params':params}
                if modern:
                    params['_meta'] = {'io.modelcontextprotocol/protocolVersion':'2026-07-28',
                                       'io.modelcontextprotocol/clientCapabilities':{}}
                if not notification:
                    request['id'] = serial
                p.stdin.write(json.dumps(request)+'\n'); p.stdin.flush()
                if notification:
                    return None
                assert select.select([p.stdout],[],[],10)[0], ('MCP response timeout',method)
                ans = json.loads(p.stdout.readline())
                assert ans['id'] == serial and ans['jsonrpc'] == '2.0' and 'error' not in ans, ans
                result = ans['result']
                if modern:
                    assert result['resultType'] == 'complete', result
                return result
            def tool(name, args, success=True):
                result = send('tools/call', {'name':name,'arguments':args})
                assert result['isError'] == (not success), result
                return result['structuredContent']
            if not modern:
                assert send('initialize', {'protocolVersion':'2025-11-25','capabilities':{},
                            'clientInfo':{'name':'Loop transaction verifier','version':'1'}})['protocolVersion'] == '2025-11-25'
                send('notifications/initialized', {}, notification=True)
            ident = {'scene_id':tool('scene_open',{})['scene_id']}
            before = tool('scene_inspect', dict(ident, full=True))
            assert before['scene'] == coarse and before['revision'] == 0
            late = tool('scene_apply',dict(ident,expected_revision=0,batch=batch(move,geometry_edit(invalid))),False)
            assert late['error']['code'] == 'invalid_range' and late['error']['path'].startswith('commands[1].')
            assert tool('scene_inspect',dict(ident,full=True)) == before
            good = tool('scene_apply',dict(ident,expected_revision=0,batch=batch(geometry_edit(modified(g)))))
            assert good['geometry']['vertices'] == 10 and good['geometry']['triangles'] == 16
            assert (good['revision'],good['undo_depth'],good['redo_depth'],good['changed']) == (1,1,0,True), good
            undone = tool('scene_undo',dict(ident,expected_revision=1))
            assert (undone['revision'],undone['undo_depth'],undone['redo_depth']) == (2,0,1), undone
            assert tool('scene_inspect',dict(ident,full=True))['scene'] == before['scene']
            results['modern' if modern else 'legacy'] = {'failed_batch_preserves_scene_revision_and_history':True,
                'accepted_revision':1,'undo_revision':2,'no_stdout_or_stderr_after_eof':True}
            p.stdin.close()
            assert p.wait(timeout=10) == 0 and not p.stdout.read() and not p.stderr.read()
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('exe', type=Path, nargs='?'); p.add_argument('--red', action='store_true')
    p.add_argument('--write-fixture', action='store_true'); p.add_argument('--receipt', type=Path)
    opts = p.parse_args(); fixtures = frozen_fixtures()
    if opts.write_fixture:
        FIXTURE.write_text(json.dumps(fixtures, indent=2) + '\n')
        return
    assert opts.exe is not None
    fixture_bytes = FIXTURE.read_bytes()
    assert fixtures == json.loads(fixture_bytes), 'independent explicit frozen baked mesh changed'
    exe = opts.exe.resolve(); exe_sha = sha(exe.read_bytes())
    if opts.red:
        assert exe_sha == FROZEN
    receipt = {'exe_sha256': exe_sha, 'fixture_sha256': sha(fixture_bytes), 'red': opts.red, 'fixtures': {}}
    with tempfile.TemporaryDirectory(prefix='rozz-loop-', dir=Path.cwd()) as temp:
        d = Path(temp)
        for case in fixtures:
            work = d/case['name']; work.mkdir()
            receipt['fixtures'][case['name']] = playback(exe, work, case, opts.red)
        if not opts.red:
            guards = d/'guards'; guards.mkdir()
            receipt['refusals'], receipt['mcp_transactions'] = negative(exe, guards, fixtures[0])
    data = json.dumps(receipt, indent=2, sort_keys=True) + '\n'
    if opts.receipt:
        with opts.receipt.open('x') as out:
            out.write(data)
    print(data, end='')


if __name__ == '__main__':
    main()
