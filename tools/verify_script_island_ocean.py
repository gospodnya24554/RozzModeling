#!/usr/bin/env python3
"""Replay the R136 RED and real CLI/stdio MCP gate for Script island.ocean."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import queue
import struct
import subprocess
import threading
import zipfile

from reference_scene_png import decoded_reference_rgb

ISSUED = 'db2f1580038d21ed3c0490724304525eadd0339bdd8da894b2b667994017ab11'
SOURCE = 'f643f1e85838a142b1f2e2e7c2bf335f73552d814c1ed83ceb96b532438091fc'
PDF = 'a7a631635994731ee341ff412ebdff6461653febd8ec853b9767874ea4de99e7'
W, H = 157, 111
ISLAND = 'island "Берег" {seed: 48291 size: 12m terrain {height: 265cm resolution: 40}'
WATER_FIELDS = 'size: 28m resolution: 26 amplitude: 120mm'
PAIR = f'{ISLAND} ocean {{ id: "Кромка" {WATER_FIELDS} }} }}\n'
WATER_EDIT = 'edit "Кромка" { position:[.75,-.20,-.075] }\n'
DEFAULT_MATERIAL = {'base_color': [.43, .45, .49], 'roughness': .54, 'metallic': 0.0}
CUSTOM_POSITION = [0.75, -0.2, -0.075]
CUSTOM_MATERIAL = {'base_color': [.015, .158, .24], 'roughness': .14, 'metallic': .03}
EFFECTS = {
    'size': ('size: 28m', 'size: 14m', ('geometry', 'size'), 14),
    'resolution': ('resolution: 26', 'resolution: 6', ('geometry', 'resolution'), 6),
    'amplitude': ('amplitude: 120mm', 'amplitude: 380mm', ('geometry', 'amplitude'), .38),
    'position': ('position: [75cm,-20cm,-75mm]', 'position: [75cm,38cm,-75mm]', ('position',), [.75, .38, -.075]),
    'material': ('base_color: [.015,.158,.24]', 'base_color: [.24,.08,.02]', ('material', 'base_color'), [.24, .08, .02]),
}


def digest(value):
    return hashlib.sha256(value.read_bytes() if isinstance(value, Path) else value).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n', encoding='utf-8')


def invoke(elf, root, *args, error=None, where=None):
    proc = subprocess.run([elf, *args], cwd=root, stdin=subprocess.DEVNULL, capture_output=True, timeout=30)
    if error is not None:
        assert proc.returncode == 1 and not proc.stdout, (args, proc)
        output = json.loads(proc.stderr)
        assert output['ok'] is False and output['error']['code'] == error, (args, output, error)
        if where is not None:
            assert output['error']['path'].startswith(where), (args, output, where)
        return {'body': output['error'], 'wire_sha256': digest(proc.stderr)}
    assert proc.returncode == 0 and not proc.stderr, (args, proc)
    output = json.loads(proc.stdout)
    assert output['ok'] is True, (args, output)
    return output


def compile_script(elf, root, script, target, **kw):
    return invoke(elf, root, 'compile', '--script', script, '--out', target, **kw)


def apply(elf, root, kind, src, dest, source=None, preset='empty', **kw):
    base = ('--scene', source) if source else ('--preset', preset)
    return invoke(elf, root, 'apply', *base, '--' + kind, src, '--out', dest, **kw)


def oracle(defaults=False):
    island = {'id': 'Берег', 'position': [-.35, .04, .5],
              'geometry': {'kind': 'island', 'seed': 48291, 'size': 12, 'height': 2.65,
                           'resolution': 40, 'palms': 3, 'thermal_erosion': {'iterations': 3, 'talus_degrees': 32}},
              'material': {'base_color': [.071, .245, .061], 'roughness': .84, 'metallic': 0}}
    water = {'id': 'Кромка', 'position': [0, 0, 0] if defaults else CUSTOM_POSITION,
             'geometry': {'kind': 'water', 'size': 28, 'resolution': 26, 'amplitude': .12},
             'material': DEFAULT_MATERIAL if defaults else CUSTOM_MATERIAL}
    return {'version': 1, 'commands': [
        {'op': 'create_object', 'object': island}, {'op': 'create_object', 'object': water},
        {'op': 'set_camera', 'camera': {'eye': [.5, 4.3, 12], 'target': [.2, .25, 0], 'fov_y_deg': 38}},
        {'op': 'set_light', 'light': {'direction': [-.66, .82, .42], 'color': [1, .92, .79], 'intensity': 4.15}},
    ]}


def flat_script(defaults=False):
    # Authored independently of the example: the old standalone route.
    extra = '' if defaults else '''
      position: [0.75,-0.2,-0.075]
      material { base_color: [.015,.158,.24] roughness: .14 metallic: .03 }'''
    return f'''island "Берег" {{ seed: 48291 size: 12.0 height: 2.65 resolution: 40 palms: 3
    position: [-0.35,0.04,0.5] thermal_erosion {{ iterations: 3 talus_degrees: 32.0 }}
    material {{ base_color: [.071,.245,.061] roughness: .84 metallic: 0 }} }}
    water "Кромка" {{ size: 28.0 resolution: 26 amplitude: .12{extra} }}
    camera {{ eye: [.5,4.3,12] target: [.2,.25,0] fov_y_deg: 38.0 }}
    light {{ direction: [-.66,.82,.42] color: [1,.92,.79] intensity: 4.15 }}
    '''


def glb_fingerprint(path, water_resolution=None):
    blob = path.read_bytes()
    assert struct.unpack_from('<III', blob) == (0x46546c67, 2, len(blob))
    size, tag = struct.unpack_from('<II', blob, 12)
    assert tag == 0x4e4f534a
    meta = json.loads(blob[20:20+size])
    bin_size, tag = struct.unpack_from('<II', blob, 20+size)
    raw = blob[28+size:]
    assert tag == 0x004e4942 and bin_size == len(raw)
    draws = []
    for mesh in meta['meshes']:
        for p in mesh['primitives']:
            data = {}
            for k, idx in dict(p['attributes'], INDICES=p['indices']).items():
                ac = meta['accessors'][idx]
                view = meta['bufferViews'][ac['bufferView']]
                width = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3}[ac['type']]
                n = width * {5121: 1, 5123: 2, 5125: 4, 5126: 4}[ac['componentType']]
                start = view.get('byteOffset', 0) + ac.get('byteOffset', 0)
                stride = view.get('byteStride', n)
                rows = b''.join(raw[start+i*stride:start+i*stride+n] for i in range(ac['count']))
                assert len(rows) == ac['count'] * n
                data[k] = {'count': ac['count'], 'sha256': digest(rows)}
            assert {'POSITION', 'NORMAL', 'INDICES'} <= data.keys()
            draws.append({'accessors': data, 'material': meta['materials'][p['material']]})
    if water_resolution is not None:
        assert sum(d['accessors']['POSITION']['count'] == (water_resolution + 1)**2 and
                   d['accessors']['INDICES']['count'] == 6 * water_resolution**2 for d in draws) == 1
    return {'sha256': digest(blob), 'primitive_rows_and_materials': draws}


def draw(elf, root, stem, water_resolution=26):
    scene = f'{stem}.scene.json'
    invoke(elf, root, 'export', '--scene', scene, '--out', f'{stem}.glb')
    invoke(elf, root, 'render', '--scene', scene, '--backend', 'cpu', '--width', str(W), '--height', str(H), '--out', f'{stem}.png')
    png, rgb, _ = decoded_reference_rgb((root/f'{stem}.png').read_bytes(), W, H)
    assert png['nonuniform'] and len(rgb) == W*H*3
    return {'scene_sha256': digest(root/scene), 'glb': glb_fingerprint(root/f'{stem}.glb', water_resolution),
            'png_sha256': png['png_sha256'], 'decoded_rgb_sha256': png['pixel_sha256']}, rgb


def changed(a, b):
    return sum(a[i:i+3] != b[i:i+3] for i in range(0, len(a), 3))


def count_prefix(edits):
    return 'box "anchor" {size:[1,1,1]}\n' + ''.join(f'edit "anchor" {{position:[{i},0,0]}}\n' for i in range(1, edits))


def mcp(elf, batch, independent, expected_native):
    proc = subprocess.Popen([elf, 'mcp', '--preset', 'empty'], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, encoding='utf-8')
    rows = queue.Queue()
    seq = 0

    def read():
        for line in proc.stdout:
            rows.put(line)
        rows.put('')

    reader = threading.Thread(target=read, daemon=True)
    reader.start()

    def call(name, kwargs, failed=False):
        nonlocal seq
        seq += 1
        req = {'jsonrpc': '2.0', 'id': seq, 'method': 'tools/call', 'params': {'name': name, 'arguments': kwargs,
               '_meta': {'io.modelcontextprotocol/protocolVersion': '2026-07-28', 'io.modelcontextprotocol/clientCapabilities': {}}}}
        proc.stdin.write(json.dumps(req) + '\n')
        proc.stdin.flush()
        rsp = json.loads(rows.get(timeout=8))
        assert rsp['id'] == seq and rsp['jsonrpc'] == '2.0' and rsp['result']['isError'] is failed, (name, rsp)
        return rsp['result']['structuredContent']

    try:
        scene = call('scene_open', {})
        handle = {'scene_id': scene['scene_id']}
        inspect = {**handle, 'full': True}
        rev = {**handle, 'expected_revision': 0}
        start = call('scene_inspect', inspect)
        assert start['revision'] == 0 and start['scene']['objects'] == []
        assert call('scene_validate', {**handle, 'batch': batch})['valid'] is True
        bad_second = copy.deepcopy(batch)
        bad_second['commands'][1]['object']['id'] = bad_second['commands'][0]['object']['id']
        second_error = call('scene_apply', {**rev, 'batch': bad_second}, failed=True)['error']
        assert (second_error['code'], second_error['path']) == ('duplicate_id', 'commands[1].objects[1].id'), second_error
        assert call('scene_inspect', inspect) == start
        late_bad = copy.deepcopy(batch)
        late_bad['commands'].append({'op': 'delete_object', 'id': 'absent'})
        late_error = call('scene_apply', {**rev, 'batch': late_bad}, failed=True)['error']
        assert (late_error['code'], late_error['path']) == ('unknown_id', 'commands[4].id'), late_error
        assert call('scene_inspect', inspect) == start
        assert call('scene_apply', {**rev, 'batch': batch})['revision'] == 1
        after = call('scene_inspect', inspect)
        assert after['revision'] == 1 and after['scene'] == expected_native
        other = {'scene_id': call('scene_open', {})['scene_id']}
        assert other != handle
        assert call('scene_apply', {**other, 'expected_revision': 0, 'batch': independent})['revision'] == 1
        assert call('scene_inspect', {**other, 'full': True})['scene'] == after['scene']
        proc.stdin.close()
        assert proc.wait(timeout=8) == 0 and not proc.stderr.read()
        reader.join(timeout=2)
        assert not reader.is_alive() and rows.get_nowait() == '' and rows.empty()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=8)
    return {'second_create': second_error, 'late': late_error, 'snapshot_and_revision_unchanged': True,
            'committed_revision': 1, 'matching_native_cli_and_independent_v1': True, 'objects': len(expected_native['objects'])}


def frozen(elf, root, source, example):
    def text(stem, data):
        (root/f'{stem}.rozz').write_text(data, encoding='utf-8')

    text('nested', example)
    text('nested-defaults', example.replace('    position: [75cm,-20cm,-75mm]\n', '').replace(
        '    material { base_color: [.015,.158,.24] roughness: .14 metallic: .03 }\n', ''))
    compile_script(elf, root, 'nested.rozz', 'issued-raw-unlowered.commands.json')
    raw = json.loads((root/'issued-raw-unlowered.commands.json').read_bytes())
    assert len(raw['commands']) == 3 and raw['commands'][0]['object']['geometry']['ocean']['id'] == 'Кромка'
    error = apply(elf, root, 'script', 'nested.rozz', 'failed-native.json', error='invalid_json', where='$')
    assert 'unknown field `ocean`' in error['body']['message'] and not (root/'failed-native.json').exists()
    positives = {}
    for defaults in (False, True):
        tag = 'defaults' if defaults else 'custom'
        text(f'flat-{tag}', flat_script(defaults))
        write(root/f'oracle-{tag}.commands.json', oracle(defaults))
        compile_script(elf, root, f'flat-{tag}.rozz', f'issued-{tag}.commands.json')
        assert json.loads((root/f'issued-{tag}.commands.json').read_bytes()) == oracle(defaults)
        apply(elf, root, 'script', f'flat-{tag}.rozz', f'issued-{tag}.scene.json')
        apply(elf, root, 'commands', f'oracle-{tag}.commands.json', f'issued-ref-{tag}.scene.json')
        stats, rgb = draw(elf, root, f'issued-{tag}')
        other, pixels = draw(elf, root, f'issued-ref-{tag}')
        assert stats == other and rgb == pixels
        positives[tag] = {'batch_sha256': digest(root/f'issued-{tag}.commands.json'), 'output': stats}
    _, base, _ = decoded_reference_rgb((root/'issued-custom.png').read_bytes(), W, H)
    effects = {}
    for name, (old, new, path, value) in EFFECTS.items():
        assert example.count(old) == 1
        text(f'changed-{name}', example.replace(old, new))
        shifted = copy.deepcopy(oracle())
        obj = shifted['commands'][1]['object']
        for key in path[:-1]:
            obj = obj[key]
        obj[path[-1]] = value
        write(root/f'changed-{name}.commands.json', shifted)
        apply(elf, root, 'commands', f'changed-{name}.commands.json', f'issued-{name}.scene.json')
        stats, rgb = draw(elf, root, f'issued-{name}', 6 if name == 'resolution' else 26)
        assert (pixels := changed(base, rgb)) > 0 and stats['glb']['sha256'] != positives['custom']['output']['glb']['sha256']
        effects[name] = {'changed_pixels': pixels, 'output': stats}
    controls = {}
    with zipfile.ZipFile(source) as archive:
        for name in ('island-records', 'modeling', 'terrain'):
            (root/f'legacy-{name}.rozz').write_bytes(archive.read(f'RozzModeling-recovery-136/examples/{name}.rozz'))
            compile_script(elf, root, f'legacy-{name}.rozz', f'legacy-{name}-issued.commands.json')
            apply(elf, root, 'script', f'legacy-{name}.rozz', f'legacy-{name}-issued.scene.json',
                  preset='empty' if name == 'island-records' else 'island')
            controls[name] = {'batch_sha256': digest(root/f'legacy-{name}-issued.commands.json'),
                              'scene_sha256': digest(root/f'legacy-{name}-issued.scene.json')}
    text('64-old', count_prefix(64))
    text('65-old', count_prefix(65))
    text('depth-old', 'box "x" {size:' + '['*26 + '1' + ']'*26 + '}')
    text('input-old', '#'*(256*1024+1))
    text('output-old', 'delete "'+'x'*(256*1024-12)+'"')
    compile_script(elf, root, '64-old.rozz', '64-old-issued.commands.json')
    for cap in (62, 63):
        text(f'{cap}-plus-pair', count_prefix(cap) + PAIR)
    compile_script(elf, root, '63-plus-pair.rozz', '63-plus-pair-issued-raw.commands.json')
    assert len(json.loads((root/'63-plus-pair-issued-raw.commands.json').read_bytes())['commands']) == 64
    old_errors = {name: compile_script(elf, root, name+'.rozz', 'never-compiled.json', error=code, where=where)
                  for name, code, where in [('65-old', 'invalid_script', 'script:65:1'), ('depth-old', 'invalid_script', 'script:'),
                                             ('input-old', 'input_too_large', None), ('output-old', 'invalid_script', 'script:')]}
    assert not (root/'never-compiled.json').exists()
    return {'issued_elf_sha256': ISSUED, 'issued_source_sha256': SOURCE, 'pdf_sha256': PDF,
            'issued_failure': error, 'prior_compiler_passed_ocean_through': True, 'old_unlowered_batch_sha256': digest(root/'issued-raw-unlowered.commands.json'),
            'reference': positives, 'known_real_effects': effects, 'old_routes': controls, 'old_errors': old_errors,
            'compiled_64_standalone_sha256': digest(root/'64-old-issued.commands.json'),
            'inventory': {p.name: digest(p) for p in sorted(root.iterdir())}}


def candidate(elf, sha, root, issued, red):
    def text(stem, data):
        (root/f'{stem}.rozz').write_text(data, encoding='utf-8')

    expected = red['reference']
    actual = {}
    for tag, script in (('custom', 'nested.rozz'), ('defaults', 'nested-defaults.rozz')):
        compile_script(elf, root, script, f'actual-{tag}.commands.json')
        assert (root/f'actual-{tag}.commands.json').read_bytes() == (root/f'issued-{tag}.commands.json').read_bytes()
        apply(elf, root, 'script', script, f'actual-{tag}.scene.json')
        apply(elf, root, 'commands', f'actual-{tag}.commands.json', f'actual-command-{tag}.scene.json')
        apply(elf, root, 'commands', f'oracle-{tag}.commands.json', f'actual-oracle-{tag}.scene.json')
        got, rgb = draw(elf, root, f'actual-{tag}')
        assert {'batch_sha256': digest(root/f'actual-{tag}.commands.json'), 'output': got} == expected[tag]
        e = (root/f'actual-{tag}.scene.json').read_bytes()
        assert e == (root/f'actual-command-{tag}.scene.json').read_bytes() == (root/f'actual-oracle-{tag}.scene.json').read_bytes()
        assert (root/f'actual-{tag}.glb').read_bytes() == (root/f'issued-{tag}.glb').read_bytes()
        assert (root/f'actual-{tag}.png').read_bytes() == (root/f'issued-{tag}.png').read_bytes()
        actual[tag] = got
    base, rgb, _ = decoded_reference_rgb((root/'actual-custom.png').read_bytes(), W, H)
    assert base['pixel_sha256'] == actual['custom']['decoded_rgb_sha256']
    effects = {}
    for name in EFFECTS:
        compile_script(elf, root, f'changed-{name}.rozz', f'actual-{name}.commands.json')
        assert json.loads((root/f'actual-{name}.commands.json').read_bytes()) == json.loads((root/f'changed-{name}.commands.json').read_bytes())
        apply(elf, root, 'script', f'changed-{name}.rozz', f'actual-{name}.scene.json')
        got, pixels = draw(elf, root, f'actual-{name}', 6 if name == 'resolution' else 26)
        effects[name] = {'changed_pixels': changed(rgb, pixels), 'output': got}
        assert effects[name] == red['known_real_effects'][name]
    for name, data in red['old_routes'].items():
        compile_script(elf, root, f'legacy-{name}.rozz', f'legacy-{name}-actual.commands.json')
        apply(elf, root, 'script', f'legacy-{name}.rozz', f'legacy-{name}-actual.scene.json',
              preset='empty' if name == 'island-records' else 'island')
        assert digest(root/f'legacy-{name}-actual.commands.json') == data['batch_sha256']
        assert digest(root/f'legacy-{name}-actual.scene.json') == data['scene_sha256']
    for name, data in red['old_errors'].items():
        assert compile_script(elf, root, name+'.rozz', 'never-compiled.json', error=data['body']['code']) == data
    compile_script(elf, root, '64-old.rozz', '64-old-actual.commands.json')
    assert digest(root/'64-old-actual.commands.json') == red['compiled_64_standalone_sha256']
    compile_script(elf, root, '62-plus-pair.rozz', '62-plus-pair.commands.json')
    batch = json.loads((root/'62-plus-pair.commands.json').read_bytes())['commands']
    assert len(batch) == 64 and [row['object']['geometry']['kind'] for row in batch[-2:]] == ['island', 'water']
    apply(elf, root, 'script', '62-plus-pair.rozz', '62-plus-pair.scene.json')
    objects = json.loads((root/'62-plus-pair.scene.json').read_bytes())['objects']
    assert [o['id'] for o in objects] == ['anchor', 'Берег', 'Кромка'] and objects[0]['position'] == [61, 0, 0]
    held = (root/'actual-custom.scene.json').read_bytes()
    (root/'held-scene.json').write_bytes(held)
    (root/'held-commands.json').write_bytes((root/'actual-custom.commands.json').read_bytes())
    cap_error = compile_script(elf, root, '63-plus-pair.rozz', 'never-compiled.json', error='invalid_script', where='script:64:1')
    assert '64 operations' in cap_error['body']['message']
    assert apply(elf, root, 'script', '63-plus-pair.rozz', 'held-scene.json', error='invalid_script', where='script:64:1') == cap_error
    assert (root/'held-scene.json').read_bytes() == held
    assert not (root/'never-compiled.json').exists()
    text('follow-up-edit', PAIR + WATER_EDIT)
    apply(elf, root, 'script', 'follow-up-edit.rozz', 'follow-up-edit.scene.json')
    assert json.loads((root/'follow-up-edit.scene.json').read_bytes())['objects'][1]['position'] == CUSTOM_POSITION
    text('colon-record', (root/'nested.rozz').read_text(encoding='utf-8').replace('ocean {', 'ocean: {'))
    compile_script(elf, root, 'colon-record.rozz', 'colon-record.commands.json')
    assert (root/'colon-record.commands.json').read_bytes() == (root/'actual-custom.commands.json').read_bytes()
    syntax = {}
    for name, snippet, message in [
        ('wrong-record', 'ocean: true', 'must be a property record'), ('empty', 'ocean {}', 'explicit string id'),
        ('missing-id', f'ocean {{{WATER_FIELDS}}}', 'explicit string id'), ('numeric-id', f'ocean {{id:3 {WATER_FIELDS}}}', 'explicit string id'),
        ('missing-size', 'ocean {id:sea resolution:26 amplitude:.12}', 'island.ocean.size'),
        ('bad-resolution', 'ocean {id:sea size:28 resolution:true amplitude:.12}', 'island.ocean.resolution'),
        ('missing-amplitude', 'ocean {id:sea size:28 resolution:26}', 'island.ocean.amplitude'),
        ('waves', f'ocean {{id:sea {WATER_FIELDS} waves:natural}}', 'ocean.waves'),
        ('transparency', f'ocean {{id:sea {WATER_FIELDS} transparency:.9}}', 'ocean.transparency'),
        ('kind-override', f'ocean {{id:sea {WATER_FIELDS} kind:water}}', 'ocean.kind'),
        ('wrong-level-color', f'ocean {{id:sea {WATER_FIELDS} base_color:[1,0,0]}}', 'ocean.base_color'),
        ('double-record', f'ocean {{id:sea {WATER_FIELDS}}} ocean {{id:other {WATER_FIELDS}}}', 'duplicate property'),
        ('double-id', f'ocean {{id:sea {WATER_FIELDS} id:other}}', 'duplicate property'),
        ('double-size', f'ocean {{id:sea {WATER_FIELDS} size:29m}}', 'duplicate property'),
        ('depth-ocean', f'ocean {{id:sea {WATER_FIELDS} material:' + '['*26 + '1' + ']'*26 + '}', '24 levels'),
    ]:
        text(name, ISLAND + '\n  ' + snippet + '\n}\n')
        entry = compile_script(elf, root, f'{name}.rozz', 'held-commands.json', error='invalid_script', where='script:')
        assert message in entry['body']['message'], entry
        syntax[name] = entry
    assert (root/'held-commands.json').read_bytes() == (root/'actual-custom.commands.json').read_bytes()
    typed = {}
    for name, a, b, code, where in [
        ('duplicate-id', 'id: "Кромка"', 'id: "Берег"', 'duplicate_id', 'commands[1].objects[1].id'),
        ('invalid-id', 'id: "Кромка"', 'id: "bad id"', 'invalid_id', 'commands[1].objects[1].id'),
        ('size-range', 'size: 28m', 'size: .5m', 'invalid_range', 'commands[1].objects[1].geometry.size'),
        ('amplitude-range', 'amplitude: 120mm', 'amplitude: 2m', 'invalid_range', 'commands[1].objects[1].geometry.amplitude'),
        ('resolution-range', 'resolution: 26', 'resolution: 481', 'invalid_range', 'commands[1].objects[1].geometry.resolution'),
        ('resolution-fraction', 'resolution: 26', 'resolution: 26.5', 'invalid_json', '$'),
        ('material-schema', WATER_FIELDS, WATER_FIELDS + ' material {base_color:[1,0,0] roughness:0 metallic:0 transparency:.9}', 'invalid_json', '$'),
        ('position-schema', WATER_FIELDS, WATER_FIELDS + ' position:[0,0]', 'invalid_json', '$'),
    ]:
        text(name, PAIR.replace(a, b))
        compile_script(elf, root, f'{name}.rozz', f'{name}-lowered.commands.json')
        issue = apply(elf, root, 'script', f'{name}.rozz', 'never-saved.json', error=code, where=where)
        assert apply(issued, root, 'commands', f'{name}-lowered.commands.json', 'never-saved.json', error=code, where=where) == issue
        typed[name] = issue
    assert not (root/'never-saved.json').exists()
    text('late', PAIR + 'delete "absent"\n')
    # Same-source/target and previously written valid artifact must retain every byte.
    empty = json.loads(held)
    empty['objects'] = []
    write(root/'held-source.json', empty)
    initial = digest(root/'held-source.json')
    atomic = {}
    for name, code, path in [('duplicate-id', 'duplicate_id', 'commands[1].objects[1].id'), ('late', 'unknown_id', 'commands[2].id')]:
        issues = [apply(elf, root, 'script', f'{name}.rozz', dest, source='held-source.json', error=code, where=path)
                  for dest in ('held-source.json', 'held-scene.json', 'never-saved.json')]
        assert issues[0] == issues[1] == issues[2]
        assert digest(root/'held-source.json') == initial and (root/'held-scene.json').read_bytes() == held
        assert not (root/'never-saved.json').exists()
        atomic[name] = issues[0]
    actual_batch = json.loads((root/'actual-custom.commands.json').read_bytes())
    rpc = mcp(elf, actual_batch, oracle(), json.loads(held))
    assert all(digest(root/name) == pin for name, pin in red['inventory'].items())
    assert digest(elf) == sha and digest(issued) == ISSUED
    return {'candidate_elf_sha256': sha, 'artifacts': actual, 'effects': effects, 'new_syntax_refusals': syntax,
            'native_typed_refusals_equal_r136_json': typed, 'atomic_cli': atomic, 'mcp': rpc,
            'expanded_bound': {'64': True, '65': cap_error}, 'old_wire_and_artifacts_exact': True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('issued', 'issued-zip', 'pdf', 'work'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--candidate', type=Path)
    p.add_argument('--candidate-sha256')
    p.add_argument('--frozen-red', type=Path)
    p.add_argument('--frozen-red-sha256')
    p.add_argument('--example', type=Path, default=Path(__file__).resolve().parents[1]/'examples'/'island-ocean-record.rozz')
    args = p.parse_args()
    root, old = args.work.resolve(), args.issued.resolve()
    assert digest(old) == ISSUED and digest(args.issued_zip) == SOURCE and digest(args.pdf) == PDF
    if args.candidate:
        assert digest(args.candidate) == args.candidate_sha256 and digest(args.frozen_red) == args.frozen_red_sha256
    root.mkdir()
    red = frozen(old, root, args.issued_zip, args.example.read_text(encoding='utf-8'))
    red_path = root/'R137-script-ocean-RED.json'
    write(red_path, red)
    print(digest(red_path), red_path, flush=True)
    if args.candidate:
        assert red_path.read_bytes() == args.frozen_red.read_bytes()
        result = candidate(args.candidate.resolve(), args.candidate_sha256, root, old, red)
        result['frozen_red_sha256'] = args.frozen_red_sha256
        actual = root/'R137-script-ocean-candidate.json'
        write(actual, result)
        print(digest(actual), actual)


if __name__ == '__main__':
    main()
