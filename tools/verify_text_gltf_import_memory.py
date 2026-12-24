#!/usr/bin/env python3
"""Independent dense embedded glTF import pressure: exact issued CLI, no renderer changes."""
import argparse
import base64
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import struct
import subprocess
import zlib

from verify_compact_uv_import import f32_payload, mosaic, render
from verify_linear_base_color import COLORS, FLAG, pack, source
from verify_linear_text_gltf import PREFIX, authored_text
from verify_stock_top_textured import Glb

BASE_SHA = '07b8160dbac7b43db1a93cb6844f2abea213d67be4fcc673fe0c6d68deb9af13'
NX, NY = 192, 116
PW, PH = 416, 352
PNG_CAP = 768 * 1024
SCENE_CAP = 2 * 1024 * 1024
SENTINEL = b'R132 keep an earlier native result\0\xff\n'
SHOTS = ((193, 149),)
ISSUED_NAMES = ('dense.glb', 'dense.gltf', 'dense-escaped-mime.gltf', 'dense-escaped-slashes.gltf', 'small-mixed.gltf', 'small-mixed.glb')


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, separators=(',', ':'), allow_nan=False))


def deterministic_png():
    # High-entropy coat of printed color, not a byte-padding chunk. Every
    # byte is actual sampled RGBA8 from one 416×352 source and stays embedded.
    raw = random.Random(0x132A08BA5E).randbytes(4 * PW * PH)
    width = PW * 4
    rows = b''.join(b'\x00' + raw[y * width:(y + 1) * width] for y in range(PH))
    def chunk(tag, b):
        return struct.pack('>I', len(b)) + tag + b + struct.pack('>I', zlib.crc32(tag + b))
    payload = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', PW, PH, 8, 6, 0, 0, 0))
               + chunk(b'sRGB', b'\x00') + chunk(b'IDAT', zlib.compress(rows, level=6)) + chunk(b'IEND', b''))
    assert PNG_CAP * .65 < len(payload) < PNG_CAP
    return payload


def stage_dense():
    g = mosaic(NX, NY); png = deterministic_png(); payload = bytearray()
    document = {'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [0]}],
                'nodes': [{'mesh': 0, 'name': 'raised-mosaic'}], 'bufferViews': [], 'accessors': [],
                'materials': [{'alphaMode': 'OPAQUE', 'pbrMetallicRoughness': {
                    'baseColorFactor': [0.6875, 0.5, 0.875, 0.625], 'roughnessFactor': 0.55, 'metallicFactor': 0.15625,
                    'baseColorTexture': {'index': 0},
                }}], 'textures': [{'source': 0, 'sampler': 0}],
                'samplers': [{'minFilter': 9728, 'magFilter': 9728, 'wrapS': 10497, 'wrapT': 10497}]}
    def view(raw, target=None):
        payload.extend(b'\0' * (-len(payload) % 4))
        v = {'buffer': 0, 'byteOffset': len(payload), 'byteLength': len(raw)}
        if target is not None:
            v['target'] = target
        document['bufferViews'].append(v); payload.extend(raw)
        return len(document['bufferViews']) - 1
    def acc(raw, target, component, shape, count, **kw):
        nu = view(raw, target)
        document['accessors'].append({'bufferView': nu, 'componentType': component, 'type': shape, 'count': count, **kw})
        return len(document['accessors']) - 1
    attrs = {}
    for key, shape in (('POSITION', 'VEC3'), ('NORMAL', 'VEC3'), ('TEXCOORD_0', 'VEC2')):
        raw = f32_payload(g[key]); kw = {}
        if key == 'POSITION':
            v = list(struct.iter_unpack('<3f', raw)); axes = list(zip(*v))
            kw = {'min': [min(col) for col in axes], 'max': [max(col) for col in axes]}
        attrs[key] = acc(raw, 34962, 5126, shape, len(g[key]), **kw)
    raw = struct.pack(f'<{len(g["indices"])}H', *g['indices'])
    idx = acc(raw, 34963, 5123, 'SCALAR', len(g['indices']))
    document['meshes'] = [{'primitives': [{'mode': 4, 'attributes': attrs, 'indices': idx, 'material': 0}]}]
    document['images'] = [{'mimeType': 'image/png', 'bufferView': view(png)}]
    document['buffers'] = [{'byteLength': len(payload)}]
    return document, bytes(payload), {'vertices': len(g['POSITION']), 'triangles': len(g['indices']) // 3, 'image_bytes': len(png),
                                        'image_size': [PW, PH], 'original_png_sha256': digest(png), 'decoded_bin_bytes': len(payload),
                                        'non_padding_stream_bytes': sum(x['byteLength'] for x in document['bufferViews'])}


def files(work):
    d, b, summary = stage_dense()
    ordinary = authored_text(d, b)
    # Two legal output styles: escape slash only in the MIME prefix; or as
    # generic JSON emitters do, also escape slash in the actual base64 data.
    mime = ordinary.replace(b'application/', b'application\\/', 1)
    slashes = ordinary.replace(b'/', b'\\/')
    for key, payload in [('dense.glb', pack(d, b)), ('dense.gltf', ordinary), ('dense-escaped-mime.gltf', mime), ('dense-escaped-slashes.gltf', slashes)]:
        (work / key).write_bytes(payload)
    small, bin_ = source(COLORS)
    (work / 'small-mixed.glb').write_bytes(pack(small, bin_))
    (work / 'small-mixed.gltf').write_bytes(authored_text(small, bin_))
    return summary, {name: {'bytes': (work / name).stat().st_size, 'sha256': digest((work / name).read_bytes())} for name in ISSUED_NAMES}


def normalized_import_stats(r):
    return {k: r[k] for k in ('ok', 'command', 'geometry', 'import', 'output_bytes')}


def cmd(elf, source, output):
    return [elf, 'import', '--asset', source, *([FLAG] if source.startswith('small-') else []), '--out', output]


def run(argv, work, *, extra=(), error=None, env=None):
    proc = subprocess.run([*extra, *argv], cwd=work, capture_output=True, timeout=45, env=env)
    if error is None:
        assert proc.returncode == 0 and not proc.stderr, (argv, proc.stderr.decode(errors='replace'))
        report = json.loads(proc.stdout); assert report['ok'] is True
    else:
        assert proc.returncode and not proc.stdout, (argv, proc.stdout.decode(errors='replace'))
        report = json.loads(proc.stderr); assert report['ok'] is False
        e = report['error']; assert (e['code'], e['path']) == error, (argv, e, error)
    return report


def freeze_cli(elf, work, summary, artifact_hashes, *, rss_launcher):
    issued = {}
    cpu = min(os.sched_getaffinity(0))
    for name in ISSUED_NAMES:
        w = (work / (name + '.json'))
        rec = run(cmd(elf, name, w.name), work, extra=('taskset', '-c', str(cpu)))
        actual = w.read_bytes()
        assert len(actual) == rec['output_bytes'] < SCENE_CAP
        issued[name] = {'native_sha256': digest(actual), 'native_size': len(actual), 'stable_report': normalized_import_stats(rec)}
    for names in (ISSUED_NAMES[:4], ISSUED_NAMES[4:]):
        one = issued[names[0]]
        for name in names[1:]:
            assert issued[name] == one
    dense = issued['dense.gltf']
    assert dense['native_size'] >= .95 * SCENE_CAP, dense['native_size']
    assert (dense['stable_report']['import']['vertices'], dense['stable_report']['import']['triangles']) == (summary['vertices'], summary['triangles'])
    (work / 'frozen-dense-native.json').write_bytes((work / 'dense.gltf.json').read_bytes())
    (work / 'frozen-small-native.json').write_bytes((work / 'small-mixed.gltf.json').read_bytes())
    assets = {}
    for group in ('dense', 'small'):
        path = work / f'frozen-{group}-native.json'
        frame = work / f'{group}-old.png'
        glb = work / f'{group}-roundtrip.glb'
        screen = render(elf, path, frame, wh=SHOTS[0])
        run([elf, 'export', '--scene', path.name, '--out', glb.name], work)
        # Whole frozen export and raw accessor/index views. Actual roundtrip
        # word hashes are separate from archive bytes, with no approximations.
        doc = Glb(glb)
        raw_streams = []
        for x in doc.doc['meshes']:
            for p in x['primitives']:
                def accessor(key):
                    a = doc.doc['accessors'][key]
                    return a['bufferView']
                raw_streams.append({k: digest(doc.view(accessor(i))[1]) for k, i in dict(p['attributes'], indices=p['indices']).items()})
        png = digest(doc.view(doc.doc['images'][0]['bufferView'])[1]);
        if group == 'dense':
            assert png == summary['original_png_sha256']
        assets[group] = {'glb_sha256': digest(glb.read_bytes()), 'image_sha256': png, 'geometry_interleaves_sha256': raw_streams,
                         'png_sha256': digest(frame.read_bytes()), 'rgba_pixels_sha256': screen['pixel_sha256'],
                         'material_json_sha256': digest(json.dumps(doc.doc['materials'],sort_keys=True).encode())}
    assert all(digest((work / key).read_bytes()) == val['sha256'] for key, val in artifact_hashes.items())
    if rss_launcher:
        rss = paired_rss(elf, work, cpu, issued, rss_launcher)
    else:
        rss = None
    return {'issued_exe_sha256': BASE_SHA, 'assets': artifact_hashes, 'dense_fixture': summary, 'imports': issued,
            'frozen_native_glb_png': assets, 'online_network_resources': False, 'one_core_paired_rss': rss}


def paired_rss(elf, work, cpu, exact, launcher):
    # Interleave the same three input forms, reversing order on the second
    # trip to avoid a simple order bias. These are Linux peak RSS (KiB),
    # not requested Rust heap. Warm-up is the preceding full CLI replay.
    order = ISSUED_NAMES[:4]
    schedules = (order, order[::-1], order[1:] + order[:1])
    rows = []
    for index, recipe in enumerate(schedules):
        row = {}
        for name in recipe:
            result = work / 'rss-current.json'
            args = [launcher, 'rss-kib.txt', *cmd(elf, name, result.name)]
            rec = run(args, work, extra=('taskset', '-c', str(cpu)))
            assert normalized_import_stats(rec) == exact[name]['stable_report']
            assert digest(result.read_bytes()) == exact[name]['native_sha256']
            row[name] = int((work / 'rss-kib.txt').read_text().strip())
        rows.append(row)
    return {'cpu_logical_index': cpu, 'stat': 'Linux wait4 ru_maxrss (KiB); not Rust heap', 'interleaved_rounds': rows}


def main():
    if not __debug__:
        raise SystemExit('Run without -O: verification needs assertions.')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', required=True, type=Path, help='Exact issued R131 Linux Release binary')
    p.add_argument('--proof-dir', required=True, type=Path, help='New/empty small working directory')
    p.add_argument('--rss-launcher', type=Path, help='Optional tiny wait4 helper, arguments: output RSS text path, binary, args')
    a = p.parse_args(); work = a.proof_dir.resolve(); elf = a.baseline.resolve()
    assert digest(elf.read_bytes()) == BASE_SHA, 'Requires the exact issued R131 Release executable'
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise SystemExit('Choose a new/empty proof directory.')
    summary, assets = files(work)
    receipt = freeze_cli(elf, work, summary, assets, rss_launcher=a.rss_launcher and a.rss_launcher.resolve())
    (work / 'R132-gltf-import-pressure-baseline.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(f"R131: {summary['vertices']} vertices / {summary['triangles']} triangles, original PNG {summary['image_bytes']} B, native {receipt['imports']['dense.gltf']['native_size']} B; four equivalent wire forms and small mixed chart frozen")
    print(receipt['one_core_paired_rss'])

if __name__ == '__main__':
    main()
