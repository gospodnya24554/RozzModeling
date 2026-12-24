#!/usr/bin/env python3
"""Freeze or verify portable LINEAR text glTF against the independent R128 chart."""
import argparse
import base64
import copy
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess

from verify_linear_base_color import COLORS, FLAG, LINEAR, NEAREST, UVS, pack, png, rgb24, source, swatch

R128_BINARY = 'a09ef9a65bfc1a23652e76ea9a3ceb87bbcd0562422203ff7ed1ad26cc95e673'
PREFIX = 'data:application/gltf-buffer;base64,'
OCTET = 'data:application/octet-stream;base64,'
WIDTH, HEIGHT = 225, 99
SENTINEL = b'R129: pre-existing target must not change\x00\xff\n'
CAMERA = {'eye': [0, 0, 5], 'target': [0, 0, 0], 'fov_y_deg': 32}
LIGHT = {'direction': [0, 0, 1], 'color': [1, 1, 1], 'intensity': 1.4}
SOURCE = ('source.glb', 'source.gltf', 'source-octet.GlTF', 'source-nearest.glb', 'source-nearest.gltf')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def as_json(value):
    return json.dumps(value, separators=(',', ':'), allow_nan=False).encode()


def authored_text(meta, body, prefix=PREFIX, escaped=False):
    text = copy.deepcopy(meta)
    text['buffers'][0]['uri'] = prefix + base64.b64encode(body).decode('ascii')
    out = as_json(text)
    return out.replace(b'application/', b'application\\/') if escaped else out


def glb_content(raw):
    magic, version, length, meta_len, tag = struct.unpack_from('<4sIII4s', raw)
    assert (magic, version, length, tag) == (b'glTF', 2, len(raw), b'JSON')
    doc = json.loads(raw[20:20 + meta_len]); offset = 20 + meta_len
    size, tag = struct.unpack_from('<I4s', raw, offset); body = raw[offset + 8:]
    assert tag == b'BIN\0' and size == len(body)
    assert size == int(doc['buffers'][0]['byteLength'])  # authored engine export, not arbitrary source
    return doc, body


def text_content(raw):
    doc = json.loads(raw)
    [buf] = doc['buffers']
    uri = buf.pop('uri')
    assert uri.startswith(PREFIX)
    data = base64.b64decode(uri[len(PREFIX):], validate=True)
    assert len(data) == buf['byteLength']

    def no_other_uri(value):
        if isinstance(value, dict):
            assert 'uri' not in value
            for child in value.values():
                no_other_uri(child)
        elif isinstance(value, list):
            for child in value:
                no_other_uri(child)

    no_other_uri(doc)
    return doc, data


def raw_stream(doc, bin_, number):
    a = doc['accessors'][number]
    v = doc['bufferViews'][a['bufferView']]
    assert v['buffer'] == 0 and not a.get('normalized', False) and 'sparse' not in a
    width = {'VEC3': 3, 'VEC2': 2, 'SCALAR': 1}[a['type']]
    row = width * {5123: 2, 5125: 4, 5126: 4}[a['componentType']]
    start = v.get('byteOffset', 0) + a.get('byteOffset', 0)
    step = v.get('byteStride', row)
    assert step >= row and start + (a['count'] - 1) * step + row <= v.get('byteOffset', 0) + v['byteLength'] <= len(bin_)
    return b''.join(bin_[start + i * step:start + i * step + row] for i in range(a['count']))


def check_payload(doc, bin_, meta, source_bin, mixed):
    [img] = doc['images']
    assert img['mimeType'] == 'image/png' and 'uri' not in img
    v = doc['bufferViews'][img['bufferView']]
    assert v['buffer'] == 0 and not v.get('byteStride') and not v.get('target')
    start = v.get('byteOffset', 0)
    assert start % 4 == 0
    png_bytes = bin_[start:start + v['byteLength']]
    assert png_bytes == png(COLORS)
    assert len(doc['textures']) == len(doc['samplers']) == (2 if mixed else 1)
    assert len(doc['meshes']) == len(doc['materials']) == len(UVS) == 10
    scene_nodes = doc['scenes'][doc['scene']]['nodes']
    assert len(scene_nodes) == 10
    roles = []
    rows = {name: bytearray() for name in ('POSITION', 'NORMAL', 'TEXCOORD_0', 'indices', 'material')}
    for i, nid in enumerate(scene_nodes):
        [actual] = doc['meshes'][doc['nodes'][nid]['mesh']]['primitives']
        [wanted] = meta['meshes'][i]['primitives']
        assert actual.get('mode', 4) == wanted.get('mode', 4) == 4
        for name in ('POSITION', 'NORMAL', 'TEXCOORD_0'):
            raw = raw_stream(doc, bin_, actual['attributes'][name]); assert raw == raw_stream(meta, source_bin, wanted['attributes'][name])
            rows[name].extend(raw)
        idx = raw_stream(doc, bin_, actual['indices']); assert idx == raw_stream(meta, source_bin, wanted['indices'])
        rows['indices'].extend(idx)
        material = doc['materials'][actual['material']]
        assert material.get('alphaMode', 'OPAQUE') == 'OPAQUE' and 'alphaCutoff' not in material and not material.get('doubleSided', False)
        m = material['pbrMetallicRoughness']; f = meta['materials'][wanted['material']]['pbrMetallicRoughness']
        words = lambda d: struct.pack('<6f', *d['baseColorFactor'], d['roughnessFactor'], d['metallicFactor'])
        actual_words = words(m); assert actual_words == words(f); rows['material'].extend(actual_words)
        info = m['baseColorTexture']; assert info.get('texCoord', 0) == 0
        texture = doc['textures'][info['index']]; assert texture['source'] == 0
        s = doc['samplers'][texture['sampler']]; assert s.get('wrapS', 10497) == s.get('wrapT', 10497) == 10497
        wanted_filter = LINEAR if mixed and i < 9 else NEAREST
        assert s['minFilter'] == s['magFilter'] == wanted_filter
        roles.append(wanted_filter)
    return {'buffer_bytes': len(bin_), 'buffer_sha256': digest(bin_), 'png_sha256': digest(png_bytes),
            'per_binding_gl_filter': roles, 'word_streams': {k: {'bytes': len(v), 'sha256': digest(v)} for k, v in rows.items()}}


class Tool:
    def __init__(self, path):
        self.path = path

    def invoke(self, work, *args, error=None):
        result = subprocess.run([self.path, *map(str, args)], cwd=work, capture_output=True)
        if error is None:
            assert result.returncode == 0 and not result.stderr, (args, result.stderr.decode(errors='replace'))
            reply = json.loads(result.stdout); assert reply['ok'] is True
            return reply
        assert result.returncode != 0 and not result.stdout, (args, result.stdout.decode(errors='replace'))
        reply = json.loads(result.stderr); assert reply['ok'] is False
        e = reply['error']; assert (e['code'], e['path']) == error, (args, e, error)
        return {'arguments': list(map(str, args)), 'exit_status': result.returncode, 'error': e}

    def refuse(self, work, args, suffix, error):
        dest = work / ('sentinel.' + suffix)
        assert not dest.exists()
        original = sorted(p.name for p in work.iterdir())
        absent = self.invoke(work, *args, '--out', dest.name, error=error)
        assert not dest.exists() and sorted(p.name for p in work.iterdir()) == original
        dest.write_bytes(SENTINEL)
        existing = self.invoke(work, *args, '--out', dest.name, error=error)
        assert dest.read_bytes() == SENTINEL and sorted(p.name for p in work.iterdir()) == sorted(original + [dest.name])
        dest.unlink()
        return {'new_destination': absent, 'existing_destination': existing, 'sentinel_sha256': digest(SENTINEL)}

    def import_(self, work, asset, out, *, opt_in):
        args = ('import', '--asset', asset, FLAG) if opt_in else ('import', '--asset', asset)
        reply = self.invoke(work, *args, '--out', out)
        assert tuple(reply['import'][k] for k in ('objects', 'vertices', 'triangles')) == (10, 40, 20)
        if opt_in:
            assert (reply['scope'], reply['linear_objects']) == ('opaque_linear_base_color', 9)
        return (work / out).read_bytes()

    def render(self, work, name, out):
        self.invoke(work, 'render', '--scene', name, '--width', WIDTH, '--height', HEIGHT, '--out', out)
        return (work / out).read_bytes()

    def export(self, work, name, out):
        receipt = self.invoke(work, 'export', '--scene', name, '--out', out)
        content = (work / out).read_bytes(); assert receipt['output_bytes'] == len(content)
        if out.lower().endswith('.gltf'):
            assert (receipt['format'], receipt['scope']) == ('gltf', 'static_self_contained')
        return content


def make_inputs(work, meta, body):
    near = copy.deepcopy(meta)
    near['samplers'][0].update(minFilter=NEAREST, magFilter=NEAREST)
    for name, content in zip(SOURCE, (pack(meta, body), authored_text(meta, body), authored_text(meta, body, OCTET, True),
                                      pack(near, body), authored_text(near, body))):
        (work / name).write_bytes(content)


def framed(native):
    v = json.loads(native); v['camera'], v['light'] = CAMERA, LIGHT
    return as_json(v)


def check_native(native, mixed):
    v = json.loads(native)
    assert v['images'] == [base64.b64encode(png(COLORS)).decode('ascii')]
    for i, o in enumerate(v['objects']):
        f = o['base_color_texture']
        assert f['image'] == 0 and 'alpha_cutoff' not in f
        assert f.get('filter') == ('linear' if mixed and i < 9 else None)
    return v


def frozen_controls(tool, work, meta, body):
    work.mkdir(); make_inputs(work, meta, body)
    before = {name: digest((work / name).read_bytes()) for name in SOURCE}
    mixed = tool.import_(work, 'source.glb', 'linear-native.json', opt_in=True)
    # The independent author provides the UVs and sRGB→linear scalar colors.
    v = check_native(mixed, True)
    (work / 'linear-framed.json').write_bytes(framed(mixed))
    actual = tool.render(work, 'linear-framed.json', 'linear.png')
    scalar = json.loads(framed(mixed)); del scalar['images']
    for i, o in enumerate(scalar['objects']):
        del o['base_color_texture']; factors = o['material']['base_color']
        o['material']['base_color'] = [c * f for c, f in zip(swatch(UVS[i], i == 9), factors)]
    (work / 'linear-scalar.json').write_bytes(as_json(scalar))
    assert actual == tool.render(work, 'linear-scalar.json', 'linear-scalar.png')
    linear_glb = tool.export(work, 'linear-framed.json', 'linear-roundtrip.glb')
    d, b = glb_content(linear_glb); linear_words = check_payload(d, b, meta, body, True)
    tool.import_(work, 'linear-roundtrip.glb', 'linear-roundtrip.json', opt_in=True)
    (work / 'linear-roundtrip-framed.json').write_bytes(framed((work / 'linear-roundtrip.json').read_bytes()))
    assert actual == tool.render(work, 'linear-roundtrip-framed.json', 'linear-roundtrip.png')

    nearest = tool.import_(work, 'source-nearest.gltf', 'nearest-native.json', opt_in=False)
    assert nearest == tool.import_(work, 'source-nearest.glb', 'nearest-from-glb.json', opt_in=False)
    check_native(nearest, False)
    (work / 'nearest-framed.json').write_bytes(framed(nearest))
    near_img = tool.render(work, 'nearest-framed.json', 'nearest.png')
    assert actual != near_img
    near_gltf = tool.export(work, 'nearest-framed.json', 'nearest-roundtrip.gltf')
    near_glb = tool.export(work, 'nearest-framed.json', 'nearest-roundtrip.glb')
    assert text_content(near_gltf) == glb_content(near_glb)
    near_words = check_payload(*glb_content(near_glb), meta, body, False)
    assert before == {name: digest((work / name).read_bytes()) for name in SOURCE}
    stable = ['linear-native.json', 'linear.png', 'linear-roundtrip.glb', 'linear-roundtrip.json', 'nearest-native.json', 'nearest.png', 'nearest-roundtrip.gltf', 'nearest-roundtrip.glb']
    return {'authored_sha256': before, 'frozen_bytes_sha256': {k: digest((work / k).read_bytes()) for k in stable},
            'linear_words': linear_words, 'nearest_words': near_words, 'linear_rgb24_sha256': digest(rgb24(actual)),
            'width': WIDTH, 'height': HEIGHT, 'pixels': WIDTH * HEIGHT}


def text_guards(tool, work, meta, body, *, opt_in):
    """Use a nearest-only fixture in the R128 control; expect no newly admitted text envelope/URI behavior."""
    expected = {}
    if not opt_in:
        meta = copy.deepcopy(meta)
        meta['samplers'][0].update(minFilter=NEAREST, magFilter=NEAREST)
    work.mkdir()
    (work / 'external.bin').write_bytes(body)
    (work / 'external.png').write_bytes(png(COLORS))
    basic = json.loads(authored_text(meta, body))
    cases = {}
    uri_path = 'buffers[0].uri'
    for label, uri in [('exists_relative', 'external.bin'), ('file_scheme', 'file:///external.bin'),
                       ('network', 'https://example.invalid/external.bin'), ('wrong_mime', 'data:image/png;base64,AAAA'),
                       ('not_base64', 'data:application/gltf-buffer,AAAA')]:
        cases[label] = (lambda d, u=uri: d['buffers'][0].update(uri=u), ('unsupported_gltf', uri_path))
    cases.update({
        'absent_uri': (lambda d: d['buffers'][0].pop('uri'), ('unsupported_gltf', uri_path)),
        'non_string_uri': (lambda d: d['buffers'][0].update(uri=41), ('invalid_gltf', uri_path)),
        'extra_buffer': (lambda d: d['buffers'].append(copy.deepcopy(d['buffers'][0])), ('unsupported_gltf', 'buffers')),
        'bad_base64': (lambda d: d['buffers'][0].update(uri=PREFIX + '!' + d['buffers'][0]['uri'][len(PREFIX) + 1:]), ('invalid_gltf', uri_path)),
        'bad_byte_length': (lambda d: d['buffers'][0].update(byteLength=len(body) + 7), ('invalid_gltf', uri_path)),
        'declared_bin_over_16mib': (lambda d: d['buffers'][0].update(byteLength=16 * 1024 * 1024 + 1), ('import_limit', 'buffers[0].byteLength')),
        'meta_over_2mib': (lambda d: d.update(extras='x' * (2 * 1024 * 1024)), ('import_limit', 'JSON')),
        'view_outside_bin': (lambda d: d['bufferViews'][0].update(byteLength=len(body) + 1), ('invalid_gltf', 'bufferViews')),
    })
    for label, uri in [('image_sidecar', 'external.png'), ('image_network', 'https://example.invalid/external.png'),
                       ('image_uri_inline', 'data:image/png;base64,' + base64.b64encode(png(COLORS)).decode('ascii'))]:
        cases[label] = (lambda d, u=uri: d['images'][0].update(uri=u), ('unsupported_texture', 'textures'))
    if opt_in:
        for label, change in {
            'mixed': lambda d: d['samplers'][0].update(minFilter=NEAREST),
            'mipmap': lambda d: d['samplers'][0].update(minFilter=9987),
            'non_repeat': lambda d: d['samplers'][0].update(wrapT=33071),
            'null_wrap': lambda d: d['samplers'][0].update(wrapT=None),
            'missing_mag': lambda d: d['samplers'][0].pop('magFilter'),
            'mask': lambda d: d['materials'][0].update(alphaMode='MASK'),
            'blend': lambda d: d['materials'][0].update(alphaMode='BLEND'),
            'uv1': lambda d: d['materials'][0]['pbrMetallicRoughness']['baseColorTexture'].update(texCoord=1),
            'null_uv': lambda d: d['materials'][0]['pbrMetallicRoughness']['baseColorTexture'].update(texCoord=None),
            'normal_map': lambda d: d['materials'][0].update(normalTexture={'index': 0}),
        }.items():
            cases[label] = (change, ('unsupported_texture', 'textures'))
    args = ('import', '--asset', 'invalid.gltf', FLAG) if opt_in else ('import', '--asset', 'invalid.gltf')
    for label, (change, error) in cases.items():
        d = copy.deepcopy(basic); change(d)
        path = work / 'invalid.gltf'; contents = as_json(d); path.write_bytes(contents)
        proof = tool.refuse(work, args, 'json', error)
        assert path.read_bytes() == contents
        expected[label] = proof['new_destination']['error']
    with (work / 'invalid.gltf').open('wb') as f:
        f.truncate(16 * 1024 * 1024 + 1)
    expected['input_over_16mib'] = tool.refuse(work, args, 'json', ('input_too_large', 'invalid.gltf'))['new_destination']['error']
    assert (work / 'external.bin').read_bytes() == body and (work / 'external.png').read_bytes() == png(COLORS)
    return expected


def freeze_red(tool, work, meta, body):
    baseline = work / 'r128'; proof = frozen_controls(tool, baseline, meta, body)
    gates = {
        'text_export': tool.refuse(baseline, ('export', '--scene', 'linear-framed.json'), 'gltf', ('unsupported_texture_backend', '--out')),
        'text_import_opt_in': tool.refuse(baseline, ('import', '--asset', 'source.gltf', FLAG), 'json', ('usage', FLAG)),
        'text_import_no_opt_in': tool.refuse(baseline, ('import', '--asset', 'source.gltf'), 'json', ('unsupported_texture', 'textures')),
        'nearest_envelope_guards': text_guards(tool, work / 'legacy-guards', meta, body, opt_in=False),
    }
    proof.update(phase='RED: issued R128 only; there is no R129 result yet', r128_elf_sha256=R128_BINARY, actual_gates=gates)
    return proof


def compare_green(tool, work, frozen, meta, body):
    reference = work / 'r128'; current = work / 'r129'; now = frozen_controls(tool, current, meta, body)
    assert all(now[k] == frozen[k] for k in now), 'binary GLB or legacy nearest text/native/pixel/word drift'
    assert text_guards(tool, work / 'candidate-nearest-guards', meta, body, opt_in=False) == frozen['actual_gates']['nearest_envelope_guards']
    candidate_meta = {
        'text_default_still_refuses_linear': tool.refuse(current, ('import', '--asset', 'source.gltf'), 'json', ('unsupported_texture', 'textures')),
        'independent_authored_text_matches_glb': True,
    }
    for asset, name in [('source.gltf', 'from-authored-text.json'), ('source-octet.GlTF', 'from-octet-text.json')]:
        assert tool.import_(current, asset, name, opt_in=True) == (reference / 'linear-native.json').read_bytes()

    # Prove a large inline buffer above the metadata limit still loads, with
    # identical geometry. A separate refusal checks metadata above that limit.
    long = copy.deepcopy(meta); payload = body + bytes(2 * 1024 * 1024)
    long['buffers'][0]['byteLength'] = len(payload)
    (current / 'large-bin.gltf').write_bytes(authored_text(long, payload))
    assert (current / 'large-bin.gltf').stat().st_size > 2 * 1024 * 1024
    assert tool.import_(current, 'large-bin.gltf', 'large-bin.json', opt_in=True) == (reference / 'linear-native.json').read_bytes()

    text = tool.export(current, 'linear-framed.json', 'portable.gltf')
    d, b = text_content(text)
    assert (d, b) == glb_content((reference / 'linear-roundtrip.glb').read_bytes())
    assert check_payload(d, b, meta, body, True) == frozen['linear_words']
    asset_dir = work / 'only-text-file'; asset_dir.mkdir()
    shutil.copyfile(current / 'portable.gltf', asset_dir / 'only.GlTF')
    assert sorted(p.name for p in asset_dir.iterdir()) == ['only.GlTF']
    refusal = tool.refuse(asset_dir, ('import', '--asset', 'only.GlTF'), 'json', ('unsupported_texture', 'textures'))
    reopened = tool.import_(asset_dir, 'only.GlTF', 'reopened.json', opt_in=True)
    assert reopened == (reference / 'linear-roundtrip.json').read_bytes()
    assert sorted(p.name for p in asset_dir.iterdir()) == ['only.GlTF', 'reopened.json']
    assert (asset_dir / 'only.GlTF').read_bytes() == text
    note = b'original untouched'; (asset_dir / 'blocked.json').write_bytes(note)
    refused = tool.invoke(asset_dir, 'import', '--asset', 'only.GlTF', FLAG, '--out', 'blocked.json', error=('output_conflict', 'blocked.json'))
    assert (asset_dir / 'blocked.json').read_bytes() == note
    only_scene = work / 'only-native-project'; only_scene.mkdir()
    (only_scene / 'reopened.json').write_bytes(reopened)
    assert list(only_scene.iterdir()) == [only_scene / 'reopened.json']
    (only_scene / 'framed.json').write_bytes(framed(reopened))
    colors = tool.render(only_scene, 'framed.json', 'roundtrip.png')
    assert colors == (reference / 'linear.png').read_bytes() and colors == (reference / 'linear-scalar.png').read_bytes()
    assert len(rgb24(colors)) == WIDTH * HEIGHT * 3
    assert all(p.suffix in ('.json', '.png') for p in only_scene.iterdir())  # PNG here is requested output, never a texture sidecar
    candidate_meta.update(text_export_bytes=len(text), text_export_sha256=digest(text), exact_single_inline_binary_and_glb_metadata=True,
                          source_free_import=True, source_free_native_render=True, new_source_refusal=refusal,
                          existing_destination_guard=refused, full_rgb_pixels_exact=WIDTH * HEIGHT,
                          rgb24_sha256=digest(rgb24(colors)), all_legacy_bytes_exact=True,
                          text_profile_guards=text_guards(tool, work / 'text-linear-guards', meta, body, opt_in=True))
    return candidate_meta


def main():
    if not __debug__:
        raise SystemExit('Run without -O: verification needs assertions.')
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--baseline', required=True, type=Path, help='Exact issued R128 Linux release executable')
    args.add_argument('--candidate', type=Path, help='Omit for RED; pass a new binary for GREEN against fresh frozen replay')
    args.add_argument('--proof-dir', required=True, type=Path, help='A new/empty output directory')
    a = args.parse_args()
    baseline = a.baseline.resolve(); work = a.proof_dir.resolve()
    assert digest(baseline.read_bytes()) == R128_BINARY, 'R128 executable must be the exact issued baseline'
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise SystemExit('Choose a new/empty proof directory.')
    meta, body = source(COLORS)
    frozen = freeze_red(Tool(baseline), work, meta, body)
    (work / 'R129-linear-text-RED.json').write_text(json.dumps(frozen, indent=2) + '\n')
    if a.candidate:
        candidate = a.candidate.resolve()
        green = compare_green(Tool(candidate), work, frozen, meta, body)
        green.update(phase='GREEN: full CPU RGB and raw interchange words checked through actual CLI', candidate_elf_sha256=digest(candidate.read_bytes()),
                     red_receipt_sha256=digest((work / 'R129-linear-text-RED.json').read_bytes()))
        (work / 'R129-linear-text-GREEN.json').write_text(json.dumps(green, indent=2) + '\n')
        print(f"GREEN: {green['full_rgb_pixels_exact']} exact RGB pixels; {len(green['text_profile_guards'])} typed text guards; same independent GLB words; no sidecars")
    else:
        r = frozen['actual_gates']; print('RED:', r['text_export']['new_destination']['error'], r['text_import_opt_in']['new_destination']['error'])
        print(f"Frozen {frozen['pixels']} RGB pixels and exact NEAREST native/GLB/text bytes; {len(r['nearest_envelope_guards'])} existing envelope guards.")


if __name__ == '__main__':
    main()
