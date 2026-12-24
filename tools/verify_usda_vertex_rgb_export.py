#!/usr/bin/env python3
"""Frozen R130 RED and independent static vertex-RGB USDA export witness."""
import argparse
import base64
import copy
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess

from verify_compact_uv_import import render
from verify_usda_display_color import (
    CAMERA, LIGHT, MATERIAL, RGB, STAGE, authored_stage, exact_native, exact_wire, explicit_native, ordinary,
)
from verify_usda_corner_normals import POINTS, SMOOTH, SOURCE_I

BASE_SHA = 'c2cc2e62b024e6853d07c98165c10f03b0607aea6bdd8a0eabb838ccf2635801'
FLAG = '--preserve-usda-vertex-colors'
MATERIAL_FLAG = '--preserve-usda-materials'
SENTINEL = b'R131 previous USDA protected\x00\xff\n'
SECOND_EYE = (-1.25, 1.0, 4.875)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, separators=(',', ':'), allow_nan=False))


def call(binary, cwd, *args, error=None):
    r = subprocess.run([binary, *map(str, args)], cwd=cwd, capture_output=True, timeout=30)
    if error is None:
        assert r.returncode == 0 and not r.stderr, (args, r.stderr.decode(errors='replace'))
        reply = json.loads(r.stdout); assert reply['ok'] is True
    else:
        assert r.returncode != 0 and not r.stdout, (args, r.stdout.decode(errors='replace'))
        reply = json.loads(r.stderr); assert reply['ok'] is False
        e = reply['error']; assert (e['code'], e['path']) == error, (args, e, error)
    return reply


def refusal(exe, work, args, suffix, error, existing_error=None):
    dest = work / ('escrow.' + suffix)
    assert not dest.exists()
    before = sorted(p.name for p in work.iterdir())
    one = call(exe, work, *args, '--out', dest.name, error=error)['error']
    assert not dest.exists() and sorted(p.name for p in work.iterdir()) == before
    dest.write_bytes(SENTINEL)
    other = call(exe, work, *args, '--out', dest.name, error=existing_error or error)['error']
    assert (existing_error or one == other) and dest.read_bytes() == SENTINEL
    assert sorted(p.name for p in work.iterdir()) == sorted(before + [dest.name])
    dest.unlink()
    return {'arguments': list(map(str, args)), 'error': one, 'existing_output_error': other, 'new_output_absent': True,
            'sentinel_preserved': True, 'sentinel_sha256': digest(SENTINEL)}


def words(rows):
    return b''.join(struct.pack('<3f', *row) for row in rows)


def project_view(doc, eye):
    scene = copy.deepcopy(doc)
    scene['camera'] = dict(CAMERA, eye=eye)
    scene['light'] = LIGHT
    return scene


def controls(base, room, *, issued=True):
    room.mkdir()
    colored_input = room / 'authored-rgb.UsDa'
    plain_input = room / 'authored-geometry.usda'
    colored_input.write_bytes(authored_stage())
    plain_input.write_text(STAGE % ordinary(), encoding='ascii')
    source_hash = {a.name: digest(a.read_bytes()) for a in (colored_input, plain_input)}
    colored, plain = [room / s for s in ('imported-rgb.json', 'imported-plain.json')]
    actual = call(base, room, 'import', '--asset', colored_input.name, '--out', colored.name)['import']
    expected = call(base, room, 'import', '--asset', plain_input.name, '--out', plain.name)['import']
    assert (actual['objects'], actual['vertices'], actual['triangles']) == (1, 5, 4)
    assert (expected['objects'], expected['vertices'], expected['triangles']) == (1, 5, 4)
    scene = exact_native(colored)
    before = digest(colored.read_bytes())
    legacy = {}
    for input_path, output_path, flag in (
        (colored.name, 'legacy-colored.glb', ()),
        (plain.name, 'legacy-plain.glb', ()),
        (plain.name, 'legacy-plain.usda', ()),
        (plain.name, 'legacy-materials.usda', (MATERIAL_FLAG,)),
    ):
        o = call(base, room, 'export', '--scene', input_path, *flag, '--out', output_path)
        content = (room / output_path).read_bytes(); assert o['output_bytes'] == len(content)
        legacy[output_path] = {'sha256': digest(content), 'bytes': len(content), 'scope': o.get('scope'), 'format': o.get('format')}
    exact_wire(room / 'legacy-colored.glb')
    assert b'displayColor' not in (room / 'legacy-plain.usda').read_bytes()
    assert b'inputs:diffuseColor' in (room / 'legacy-materials.usda').read_bytes()
    assert b'displayColor' not in (room / 'legacy-materials.usda').read_bytes()
    for file in ('legacy-plain.usda', 'legacy-materials.usda'):
        out = file + '.json'
        call(base, room, 'import', '--asset', file, '--out', out)
        legacy[out] = {'sha256': digest((room / out).read_bytes())}

    frozen = {}
    for name, flag, wanted in (
        ('legacy_geometry_only', (), ('unsupported_vertex_color_backend', '--out')),
        ('static_preview_materials', (MATERIAL_FLAG,), ('unsupported_vertex_color_backend', '--out')),
        ('proposed_opt_in', (FLAG,), ('usage', FLAG)),
    ):
        if name == 'proposed_opt_in' and not issued:
            continue
        occupied = ('output_conflict', 'escrow.usda') if name == 'static_preview_materials' else None
        frozen[name] = refusal(base, room, ('export', '--scene', colored.name, *flag), 'usda', wanted, occupied)
    frames = {}
    palette8 = [[round(255 * c) / 255. for c in row] for row in RGB]
    for view, eye in enumerate((CAMERA['eye'], SECOND_EYE)):
        scalar_base = json.loads(plain.read_bytes())
        sculpted = project_view(scene, eye)
        write(room / f'imported-view-{view}.json', sculpted)
        frame = room / f'imported-view-{view}.png'
        issued = render(base, room / f'imported-view-{view}.json', frame)
        contrast = {}
        for kind, palette, other in (
            ('correct-independent', RGB, MATERIAL),
            ('swapped-vertices', RGB[2:] + RGB[:2], MATERIAL),
            ('quantized-rgb8', palette8, MATERIAL),
            ('double-tint', RGB, dict(MATERIAL, base_color=[.8, .8, .8])),
        ):
            p = room / f'{kind}-{view}.json'
            independent = explicit_native(copy.deepcopy(scalar_base), palette, material=other)
            write(p, project_view(independent, eye))
            target = room / f'{kind}-{view}.png'
            decoded = render(base, p, target)
            contrast[kind] = {'pixel_sha256': decoded['pixel_sha256'], 'png_sha256': digest(target.read_bytes()),
                              'same_bytes_as_imported': target.read_bytes() == frame.read_bytes()}
            assert contrast[kind]['same_bytes_as_imported'] == (kind == 'correct-independent'), (view, kind)
        frames[f'view_{view}'] = {'cpu_pixel_sha256': issued['pixel_sha256'], 'png_sha256': digest(frame.read_bytes()), 'references': contrast}
    shape = {'positions': {'words': 3 * len(POINTS), 'sha256': digest(words(POINTS))},
             'normals': {'words': 3 * len(SMOOTH), 'sha256': digest(words(SMOOTH))},
             'indices': {'words': len(SOURCE_I), 'sha256': digest(struct.pack('<' + 'I' * len(SOURCE_I), *SOURCE_I))},
             'linear_rgb': {'words': 3 * len(RGB), 'sha256': digest(words(RGB)), 'first_rgb_word_le': words(RGB)[:4].hex(),
                            'second_vertex_green_word_le': struct.pack('<f', RGB[1][1]).hex()}}
    assert shape['linear_rgb']['first_rgb_word_le'] == '00000080'
    assert shape['linear_rgb']['second_vertex_green_word_le'] == '01000000'
    assert digest(colored.read_bytes()) == before
    assert {name: digest((room / name).read_bytes()) for name in source_hash} == source_hash
    return {'r130_exe_sha256': BASE_SHA, 'phase': 'RED: verified issued R130, no R131 production result',
            'source_sha256': source_hash, 'native_rgb_sha256': before, 'import_receipt': actual,
            'legacy_outputs': legacy, 'actual_refusals': frozen, 'independent_authored_f32_words': shape,
            'fixed_cpu_oracle': frames, 'openusd_external_application_run': False}


def exact_emitted(path):
    text = path.read_text()
    assert text.startswith('#usda 1.0\n(') and text.count('def Mesh') == 1
    assert text.count('interpolation = "vertex"') == 2  # normals and unindexed point RGB
    assert 'subdivisionScheme = "none"' in text and 'orientation = "rightHanded"' in text
    assert all(x not in text for x in ('material:binding', 'def Material', 'Shader', 'primvars:st', 'displayOpacity', ':indices', 'doubleSided', 'subLayers', 'references', '@'))
    def data(name):
        matches = re.findall(r'(?m)^        ' + re.escape(name) + r' = \[([^\]]*)\]', text)
        assert len(matches) == 1, (name, matches)
        return matches[0]
    def triples(name):
        out = []
        for row in re.findall(r'\(([^()]*)\)', data(name)):
            v = tuple(map(float, row.split(','))); assert len(v) == 3; out.append(v)
        return out
    for name, check in [('point3f[] points', POINTS), ('normal3f[] normals', SMOOTH), ('color3f[] primvars:displayColor', RGB)]:
        actual = triples(name)
        assert words(actual) == words(check), name
    assert [int(i) for i in data('int[] faceVertexCounts').split(',')] == [3] * 4
    assert [int(i) for i in data('int[] faceVertexIndices').split(',')] == list(SOURCE_I)
    rgb = data('color3f[] primvars:displayColor')
    assert '-0e0' in rgb and '1e-45' in rgb
    return {'size': len(text), 'sha256': digest(path.read_bytes()), 'component_words_exact': {'P': 15, 'N': 15, 'I': 12, 'linear_RGB': 15},
            'signed_zero_rgb_bits': '0x80000000', 'minimum_subnormal_rgb_bits': '0x00000001'}


def guarded_profiles(candidate, room, slot, colored):
    profile = 'unsupported_usda_vertex_colors'
    native = json.loads((room / 'imported-rgb.json').read_bytes())
    assert native['objects'][0]['geometry']['kind'] == 'mesh_compact_rgb'
    occupied = ('output_conflict', 'escrow.usda')
    cases = {}
    def guard(name, mutation, expected, *, inspect=True):
        doc = copy.deepcopy(native); mutation(doc)
        inp = room / ('guard-' + name + '.json'); write(inp, doc)
        if inspect:
            call(candidate, room, 'inspect', '--scene', inp.name)
        cases[name] = refusal(candidate, room, ('export', '--scene', inp.name, FLAG), 'usda', expected, occupied)
    guard('tinted', lambda d: d['objects'][0]['material'].update(base_color=[1, .9, 1]), (profile, 'objects[0].material'))
    guard('roughness', lambda d: d['objects'][0]['material'].update(roughness=.7), (profile, 'objects[0].material'))
    guard('signed_metallic', lambda d: d['objects'][0]['material'].update(metallic=-0.0), (profile, 'objects[0].material'))
    guard('double_sided', lambda d: d['objects'][0].update(double_sided=True), (profile, 'objects[0]'))
    guard('orphans_image', lambda d: d.update(images=[base64.b64encode(slot).decode('ascii')]), (profile, 'objects[0]'))
    guard('modifier', lambda d: d['objects'][0].update(geometry={'kind':'modified','source':d['objects'][0]['geometry'],
                                                        'modifiers':[{'kind':'rotate','degrees':[0,13,0]}]}), (profile, 'objects[0].geometry'))
    guard('plain', lambda d: d['objects'][0].update(geometry=json.loads((room/'imported-plain.json').read_bytes())['objects'][0]['geometry']), (profile, 'objects[0].geometry'))
    guard('two_meshes', lambda d: d['objects'].append(dict(copy.deepcopy(d['objects'][0]), id='another')), (profile, 'objects'))
    guard('rebase_loss', lambda d: d['objects'][0].update(position=[8192,0,0]), (profile, 'objects[0].geometry'))
    too_many = struct.pack('<12H', *SOURCE_I) * 8192 + struct.pack('<3H', *SOURCE_I[:3])
    guard('triangle_cap', lambda d: d['objects'][0]['geometry'].update(indices='u16le:'+base64.b64encode(too_many).decode('ascii')),
          ('usda_vertex_color_limit', 'objects[0].geometry'))

    cases['wrong_suffix'] = refusal(candidate, room, ('export', '--scene', 'imported-rgb.json', FLAG), 'glb', ('output_format', '--out'))
    cases['other_export_profile'] = refusal(candidate, room, ('export', '--scene', 'imported-rgb.json', FLAG, MATERIAL_FLAG), 'usda', ('usage', FLAG))
    cases['no_edit_overlay'] = refusal(candidate, room, ('export', '--scene', 'imported-rgb.json', FLAG, '--commands', 'no-such.json'), 'usda', ('usage', FLAG))

    red = 'usda.mesh.primvars:displayColor'
    text = colored.read_text()
    count_start = '        int[] faceVertexCounts'
    for key, new, expected in (
        ('bad_range', text.replace('-0e0', '-0.25', 1), ('invalid_vertex_color', red)),
        ('nonfinite', text.replace('-0e0', 'NaN', 1), ('invalid_usda', red)),
        ('indexed_color', text.replace(count_start, '        int[] primvars:displayColor:indices = [0,1,2,3,4]\n' + count_start, 1), ('unsupported_vertex_color', red)),
        ('display_opacity', text.replace(count_start, '        float[] primvars:displayOpacity = [1,1,1,1,1]\n' + count_start, 1), ('unsupported_vertex_color', red)),
        ('wrong_color_interpolation', text.replace('interpolation = "vertex"\n        )\n        int[] faceVertexCounts',
                                                  'interpolation = "faceVarying"\n        )\n        int[] faceVertexCounts', 1), ('unsupported_usda', red)),
    ):
        assert text != new
        name = f'guard-reopen-{key}.usda'; (room / name).write_text(new)
        cases[key] = refusal(candidate, room, ('import', '--asset', name), 'json', expected)
    return cases


def compare(base, candidate, proof, frozen):
    base_dir=proof/'r130'; room=proof/'r131'; seen=controls(candidate, room, issued=False)
    for k in ('source_sha256','native_rgb_sha256','import_receipt','legacy_outputs','independent_authored_f32_words','fixed_cpu_oracle'):
        assert seen[k] == frozen[k], ('changed legacy control', k)
    for k in seen['actual_refusals']:
        assert seen['actual_refusals'][k] == frozen['actual_refusals'][k]
    target=room/'portable-rgb.UsDa'
    o=call(candidate, room, 'export', '--scene', 'imported-rgb.json', FLAG, '--out', target.name)
    assert (o['format'], o['scope'], o['vertex_color_rows']) == ('usda', 'static_usda_vertex_rgb', 5)
    assert o['output_bytes'] == target.stat().st_size
    wire=exact_emitted(target)
    blocked=room/'blocked.usda'; blocked.write_bytes(SENTINEL)
    err=call(candidate, room, 'export', '--scene', 'imported-rgb.json', FLAG, '--out', blocked.name,
             error=('output_conflict', blocked.name))['error']
    assert blocked.read_bytes()==SENTINEL
    # The frozen importer reads the exported stage in an otherwise empty
    # directory. Also render a relocated native copy without the stage.
    portable=proof/'one-file-only'; portable.mkdir(); copied=portable/'only.UsDa'; shutil.copyfile(target,copied)
    assert sorted(p.name for p in portable.iterdir()) == [copied.name]
    call(base, portable, 'import', '--asset', copied.name, '--out', 'r130-reopened.json')
    call(candidate, portable, 'import', '--asset', copied.name, '--out', 'r131-reopened.json')
    original=(base_dir/'imported-rgb.json').read_bytes()
    assert (portable/'r130-reopened.json').read_bytes() == (portable/'r131-reopened.json').read_bytes() == original
    reopened=room/'reopened-rgb.json'; shutil.copyfile(portable/'r131-reopened.json', reopened)
    native=exact_native(reopened)
    raw_glb=room/'portable-rgb.glb'; call(candidate, room, 'export', '--scene', reopened.name, '--out', raw_glb.name)
    exact_wire(raw_glb)
    assert raw_glb.read_bytes() == (base_dir/'legacy-colored.glb').read_bytes()
    isolated=proof/'native-alone'; isolated.mkdir(); only=isolated/'native.json'; shutil.copyfile(reopened,only)
    assert sorted(p.name for p in isolated.iterdir()) == [only.name]
    assert exact_native(only)==native
    frames=[]
    for view,eye in enumerate((CAMERA['eye'], SECOND_EYE)):
        src=isolated/f'fixed-{view}.json'; write(src, project_view(native,eye))
        result=isolated/f'reopened-view-{view}.png'; actual=render(candidate,src,result)
        reference=frozen['fixed_cpu_oracle'][f'view_{view}']
        assert result.read_bytes() == (base_dir/f'correct-independent-{view}.png').read_bytes()
        assert actual['pixel_sha256'] == reference['cpu_pixel_sha256']
        shutil.copyfile(result,room/result.name)
        frames.append({'cpu_rgb_sha256':actual['pixel_sha256'],'png_sha256':digest(result.read_bytes()),'pixels_exact':193*149})
    assert copied.read_bytes()==target.read_bytes()
    from verify_compact_uv_import import texture_png
    guards=guarded_profiles(candidate,room,texture_png('base'),target)
    return {'candidate_exe_sha256':digest(candidate.read_bytes()),'phase':'GREEN: actual explicit USDA vertex RGB export and source-free reopen',
            'wire':wire,'issued_r130_can_open_single_file':True,'native_no_source_same_cpu':True,'legacy_usda_glb_cpu_byte_exact':True,
            'native_r130_r131_reopen_json_byte_exact':True,'roundtrip_glb_exact_sha256':digest(raw_glb.read_bytes()),
            'cpu_views':frames,'existing_output_guard':err,'strict_profile_and_parser_guards':guards,'openusd_external_application_run':False}


def main():
    if not __debug__:
        raise SystemExit('Run without -O: verification needs assertions.')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', required=True, type=Path, help='Exact issued R130 Linux Release executable')
    p.add_argument('--candidate', type=Path, help='Omit for RED; pass a candidate CLI for full comparison')
    p.add_argument('--proof-dir', required=True, type=Path, help='A new/empty output directory')
    a = p.parse_args(); work = a.proof_dir.resolve(); base = a.baseline.resolve()
    assert digest(base.read_bytes()) == BASE_SHA, 'Requires the exact issued R130 optimized Linux executable'
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise SystemExit('Choose a new/empty proof directory.')
    report = controls(base, work / 'r130')
    (work / 'R131-usda-vertex-rgb-RED.json').write_text(json.dumps(report, indent=2) + '\n')
    if a.candidate:
        green=compare(base,a.candidate.resolve(),work,report)
        green['red_receipt_sha256']=digest((work/'R131-usda-vertex-rgb-RED.json').read_bytes())
        (work/'R131-usda-vertex-rgb-GREEN.json').write_text(json.dumps(green,indent=2)+'\n')
        print(f"GREEN: 57 authored P/N/I/RGB words and {sum(v['pixels_exact'] for v in green['cpu_views'])} CPU pixels exact; {len(green['strict_profile_and_parser_guards'])} typed guards; no other resources")
    else:
        print('RED:', {k: v['error'] for k, v in report['actual_refusals'].items()})
        print('Frozen 5 vertices / 4 triangles, 15 exact RGB f32 words (including negative zero and minimum subnormal), 2 CPU views, old USDA/GLB bytes and roundtrip.')


if __name__ == '__main__':
    main()
