#!/usr/bin/env python3
"""Freeze or verify ordinary CPU LINEAR base-color trace using an independent text glTF and float oracle."""
import argparse
import base64
import copy
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess

from verify_linear_base_color import COLORS, FLAG as IMPORT_FLAG, NEAREST, UVS, png, source, swatch
from verify_linear_text_gltf import authored_text

BASE_SHA = '0e62eeea077efaaf54999720a3b637e082686abc9ae026790145c4d4042275da'
TRACE_FLAG = '--linear-base-color'
CASE = ('exr', 'png', 'hdr')
CAMERA = {'eye': [0, 0, 5], 'target': [0, 0, 0], 'fov_y_deg': 32}
LIGHT = {'direction': [0, 0, 1], 'color': [1, 1, 1], 'intensity': 1.4}
SENTINEL = b'R130 trace result escrow\x00\xff\n'
W, H, SEED = 225, 99, 935
F32_FLOAT_TOL = 3.0e-6
VARY_FLOAT_TOL = 6.0e-6
BREAKS = ('nearest', 'encoded', 'clamp', 'premultiplied')
# panels on opposite sides, both using the same PNG; varying UVs affine on
# both faces, two independent gradients at multiple negative/positive repeats.
PATCHES = {
    3: ((-.625, -.875), (1.625, -.625), (-.375, .875)),
    6: ((-1.125, -1.375), (.625, -1.25), (-.875, .625)),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, separators=(',', ':'), allow_nan=False))


def call(binary, cwd, *args, error=None):
    argv = [str(binary), *map(str, args)]
    r = subprocess.run(argv, cwd=cwd, capture_output=True, timeout=60)
    if error is None:
        assert r.returncode == 0 and not r.stderr, (args, r.stderr.decode(errors='replace'))
        reply = json.loads(r.stdout); assert reply['ok'] is True
    else:
        assert r.returncode != 0 and not r.stdout, (args, r.stdout.decode(errors='replace'))
        reply = json.loads(r.stderr); assert reply['ok'] is False
        e = reply['error']; assert (e['code'], e['path']) == error, (args, e, error)
    return reply


def refusal(exe, work, args, suffix, error):
    dest = work / ('escrow.' + suffix)
    assert not dest.exists()
    before = sorted(p.name for p in work.iterdir())
    first = call(exe, work, *args, '--out', dest.name, error=error)['error']
    assert not dest.exists() and sorted(p.name for p in work.iterdir()) == before
    dest.write_bytes(SENTINEL)
    second = call(exe, work, *args, '--out', dest.name, error=error)['error']
    assert first == second and dest.read_bytes() == SENTINEL
    assert sorted(p.name for p in work.iterdir()) == sorted(before + [dest.name])
    dest.unlink()
    return {'arguments': list(map(str, args)), 'error': first, 'no_new_destination': True,
            'existing_destination_preserved': True, 'sentinel_sha256': digest(SENTINEL)}


def chart(*, nearest=False, vary=False):
    meta, raw = source(COLORS); buf = bytearray(raw)
    if nearest:
        meta['samplers'][0].update(minFilter=NEAREST, magFilter=NEAREST)
    if vary:
        for i, (a, b, d) in PATCHES.items():
            c = tuple(b[k] + d[k] - a[k] for k in range(2))
            uv = meta['meshes'][i]['primitives'][0]['attributes']['TEXCOORD_0']
            p = meta['bufferViews'][meta['accessors'][uv]['bufferView']]['byteOffset']
            struct.pack_into('<8f', buf, p, *a, *b, *c, *d)
    return authored_text(meta, bytes(buf))


def import_chart(binary, work, kind):
    src = work / (kind + '.gltf')
    src.write_bytes(chart(nearest=kind == 'nearest', vary=kind == 'varying'))
    out = work / (kind + '-import.json')
    flags = () if kind == 'nearest' else (IMPORT_FLAG,)
    report = call(binary, work, 'import', '--asset', src.name, *flags, '--out', out.name)
    assert tuple(report['import'][k] for k in ('objects', 'vertices', 'triangles')) == (10, 40, 20)
    if flags:
        assert report['linear_objects'] == 9
    native = json.loads(out.read_bytes()); assert native['images'] == [base64.b64encode(png(COLORS)).decode()]
    for i, o in enumerate(native['objects']):
        b = o['base_color_texture']
        assert b['image'] == 0 and b['alpha_factor'] == 0.4375 and 'alpha_cutoff' not in b
        assert b.get('filter') == ('linear' if flags and i < 9 else None)
    native.update(camera=CAMERA, light=LIGHT)
    write(work / (kind + '.json'), native)
    return native


def command(scene, fmt, spp, *, linear=False, sky=.6):
    flag = (TRACE_FLAG,) if linear else ()
    output = ('--' + fmt,) if fmt != 'png' else ()
    return ('trace', '--scene', scene, '--width', W, '--height', H, '--samples', spp,
            '--seed', SEED, '--sun-angle', .17, '--sky-strength', sky, *output, *flag)


def render(exe, work, source_name, name, fmt, spp=5, *, linear=False, sky=.6):
    out = f'{name}.{fmt}'
    reply = call(exe, work, *command(source_name, fmt, spp, linear=linear, sky=sky), '--out', out)
    assert reply['backend'] == 'path_trace_cpu' and reply['format'] == fmt
    assert reply['traced_samples'] == W * H * spp and not reply['denoise'] and 'mask_bvh_visits' not in reply
    content = (work / out).read_bytes(); assert len(content) == reply['output_bytes']
    assert reply.get('trace_profile') == ('opaque_linear_base_color' if linear else None), reply
    return content, {k: reply[k] for k in ('backend', 'format', 'width', 'height', 'samples', 'seed', 'denoise',
                                              'traced_samples', 'tracer_bytes', 'geometry', 'output_bytes')}


def unpack_exr(raw):
    """Independent uncompressed FLOAT RGB scanline readback, not PNG/HDR conversion."""
    magic, version = struct.unpack_from('<II', raw)
    assert (magic, version) == (20000630, 2)
    at = 8; attrs = {}
    def cstring(offset):
        end = raw.index(0, offset)
        return raw[offset:end], end + 1
    while True:
        name, at = cstring(at)
        if not name:
            break
        kind, at = cstring(at); size, = struct.unpack_from('<I', raw, at); at += 4
        assert name not in attrs and at + size <= len(raw)
        attrs[name] = (kind, raw[at:at + size]); at += size
    assert attrs[b'compression'][1] == b'\x00'
    assert struct.unpack('<4i', attrs[b'dataWindow'][1]) == (0, 0, W - 1, H - 1)
    channels = attrs[b'channels'][1]
    assert channels.endswith(b'\0') and len(channels) == 55
    indices = {}
    for k in range(3):
        p = k * 18
        label = channels[p:p + 1]
        assert channels[p + 1] == 0 and struct.unpack_from('<I4xII', channels, p + 2) == (2, 1, 1)
        assert label not in indices
        indices[label] = k
    assert set(indices) == {b'R', b'G', b'B'}
    data = bytearray(W * H * 12)
    for y in range(H):
        ofs, = struct.unpack_from('<Q', raw, at + y * 8)
        assert ofs == at + H * 8 + y * (W * 12 + 8)
        row, size = struct.unpack_from('<II', raw, ofs)
        assert (row, size) == (y, W * 12) and ofs + 8 + size <= len(raw)
        for x in range(W):
            for k, label in enumerate((b'R', b'G', b'B')):
                src = ofs + 8 + 4 * (indices[label] * W + x)
                dst = 12 * (y * W + x) + 4 * k
                data[dst:dst+4] = raw[src:src+4]
    assert at + H * (16 + 12 * W) == len(raw)
    pixels = list(struct.iter_unpack('<3f', data))
    assert all(0 <= v < math.inf for p in pixels for v in p)
    return pixels, digest(data)


def scalar(scene, mode='correct', pixel=None):
    obj = copy.deepcopy(scene); del obj['images']
    for i, o in enumerate(obj['objects']):
        del o['base_color_texture']
        uv = pixel['uv'] if pixel and i == pixel['owner'] else UVS[i]
        c = swatch(uv, i == 9, mode)
        o['material']['base_color'] = [x * y for x, y in zip(c, o['material']['base_color'])]
    return obj


def delta(real, ref, threshold=1e-4):
    changes = [max(abs(x - y) for x, y in zip(a, b)) for a, b in zip(real, ref, strict=True)]
    return {'max_abs_rgb': max(changes), 'pixels_over_1e-4': sum(d > threshold for d in changes),
            'words_examined': len(changes) * 3}


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def subpixel(index):
    # Independent Python reproduction of the published deterministic sample
    # coordinates (non-cryptographic pixel jitter), not engine hit/sampler data.
    mask = (1 << 64) - 1
    state = (SEED + index * 0x9e3779b97f4a7c15) & mask
    state = ((state ^ (state >> 30)) * 0xbf58476d1ce4e5b9) & mask
    state = ((state ^ (state >> 27)) * 0x94d049bb133111eb) & mask
    state ^= state >> 31
    values = []
    for _ in range(2):
        bits = (((state >> 18) ^ state) >> 27) & 0xffffffff
        shift = state >> 59
        word = ((bits >> shift) | (bits << ((-shift) % 32))) & 0xffffffff
        values.append((word >> 8) / (1 << 24))
        state = (state * 6364136223846793005 + 1442695040888963407) & mask
    return values


def analytic_hits():
    # Screen ray intersects the authored z=0 rectangle. The affine UV chart
    # derives from normalized rectangle x/y, not Moller/BVH intermediates.
    # True LINEAR taps just below and above an integral UV must wrap.
    step = (2 * math.tan(math.radians(CAMERA['fov_y_deg'] / 2)) / H) * CAMERA['eye'][2]
    candidates = {owner: [] for owner in PATCHES}
    for y in range(H):
        for x in range(W):
            jx, jy = subpixel(y * W + x)
            xx = (f32(x + jx) - W / 2) * step
            yy = (H / 2 - f32(y + jy)) * step
            for owner, (a, b, d) in PATCHES.items():
                tx, ty = xx - (owner % 5 - 2) * 1.125 + .5, yy - (owner // 5 - .5) * 1.125 + .5
                if not (.07 < tx < .93 and .07 < ty < .93 and abs(tx - ty) > .05):
                    continue
                uv = tuple(a[k] + (b[k] - a[k]) * tx + (d[k] - a[k]) * ty for k in range(2))
                wrong = {mode: max(abs(s - t) for s, t in zip(swatch(uv, False), swatch(uv, False, mode))) for mode in BREAKS}
                if wrong['encoded'] > .015 and wrong['nearest'] > .04:
                    candidates[owner].append({'xy': [x, y], 'owner': owner, 'uv': uv, 'px_jitter': [jx, jy],
                                               'scalar_wrong_max': wrong})
    probes = []
    for owner, pool in candidates.items():
        chosen = set()
        for axis in (0, 1):
            # Negative and positive sides, both using a four-tap footprint
            # that crosses the repeat boundary, away from primitive edges.
            for side in (-1, 1):
                near = [p for p in pool if .006 < side * p['uv'][axis] < .11 and p['scalar_wrong_max']['clamp'] > .06
                        and tuple(p['xy']) not in chosen]
                assert near, (owner, axis, side)
                a = min(near, key=lambda p: abs(p['uv'][axis]))
                chosen.add(tuple(a['xy'])); probes.append(a)
        for p in sorted(pool, key=lambda q: q['scalar_wrong_max']['premultiplied'], reverse=True)[:15]:
            if tuple(p['xy']) not in chosen and sum(p['uv']) < -.4:
                chosen.add(tuple(p['xy'])); probes.append(p)
                break
    assert len(probes) >= 8 and len({tuple(p['xy']) for p in probes}) == len(probes)
    return probes


def frozen_controls(base, work):
    work.mkdir()
    linear = import_chart(base, work, 'linear')
    varying = import_chart(base, work, 'varying')
    import_chart(base, work, 'nearest')
    d = {'r129_exe_sha256': BASE_SHA, 'fixture_sha256': {k: digest((work / k).read_bytes()) for k in
                                                          ('linear.gltf', 'varying.gltf', 'nearest.gltf', 'linear-import.json', 'varying-import.json', 'nearest-import.json')}}
    (work / 'linear-scalar.json').write_text('{}')
    references = {}
    for mode in ('correct', *BREAKS):
        write(work / 'linear-scalar.json', scalar(linear, mode))
        raw, _ = render(base, work, 'linear-scalar.json', 'ref-' + mode, 'exr')
        references[mode] = unpack_exr(raw)
    assert all(delta(references['correct'][0], references[m][0])['pixels_over_1e-4'] > 500 for m in BREAKS)
    write(work / 'linear-scalar.json', scalar(linear))
    d['scalar_exr'] = {k: {'exr_sha256': digest((work / ('ref-' + k + '.exr')).read_bytes()), 'rgb_float_sha256': v[1]} for k, v in references.items()}
    d['wrong_controls_vs_correct'] = {m: delta(references['correct'][0], references[m][0]) for m in BREAKS}
    d['nearest_route'] = {}
    d['linear_refusals'] = {}
    for fmt in CASE:
        raw, report = render(base, work, 'nearest.json', 'nearest-trace', fmt)
        d['nearest_route'][fmt] = {'sha256': digest(raw), 'stat': report}
        d['linear_refusals'][fmt] = {
            'ordinary_trace': refusal(base, work, command('linear.json', fmt, 5), fmt, ('unsupported_texture_backend', 'geometry')),
            'proposed_opt_in': refusal(base, work, command('linear.json', fmt, 5, linear=True), fmt, ('usage', TRACE_FLAG)),
        }
    call(base, work, 'render', '--scene', 'linear.json', '--width', W, '--height', H, '--out', 'raster.png')
    d['raster_png_sha256'] = digest((work / 'raster.png').read_bytes())
    d['scalar_reports'] = {}
    for fmt in CASE:
        if fmt == 'exr':
            continue
        raw, _ = render(base, work, 'linear-scalar.json', 'scalar-trace', fmt)
        d['scalar_reports'][fmt] = digest(raw)
    probes = analytic_hits(); d['varying_probes'] = []
    for n, p in enumerate(probes):
        write(work / 'varying-scalar.json', scalar(varying, pixel=p))
        raw, _ = render(base, work, 'varying-scalar.json', f'hit-ref-{n}', 'exr', 1, sky=0)
        pixels, _ = unpack_exr(raw); x, y = p['xy']; v = pixels[y * W + x]
        assert min(v) >= 0 and max(v) > .05, (p, v)
        d['varying_probes'].append(dict(p, reference_rgb_f32=v, reference_rgb_words=[struct.pack('<f', f).hex() for f in v]))
    # Confirm the complete GLTF bytes and input native snapshots survived every attempted output.
    assert all(digest((work / k).read_bytes()) == v for k, v in d['fixture_sha256'].items())
    return d


def guard_profiles(candidate, work, linear, gpu_linear=False):
    contract = ('unsupported_texture_backend', 'geometry')
    args = command('linear.json', 'png', 1, linear=True)
    results = {}
    for key, flags, error in (
        ('denoise', ('--denoise',), contract),
        ('water_optics', ('--water-optics', 'unavailable'), contract),
        ('shore_optics', ('--water-optics', 'unavailable', '--shore-foam', 'no-shore'), contract),
        ('posed_clip', ('--clip', 'walk', '--time', '.125'), contract),
        ('gpu_trace_option', ('--backend', 'gpu'), ('usage', '--backend')),
    ):
        results[key] = refusal(candidate, work, (*args, *flags), 'png', error)
    results['no_linear_binding'] = refusal(candidate, work, command('nearest.json', 'png', 1, linear=True), 'png', contract)
    gpu_args = ('render', '--scene', 'linear.json', '--backend', 'gpu', '--width', 24, '--height', 17)
    if gpu_linear:
        gpu = call(candidate, work, *gpu_args, '--out', 'gpu-linear.png')
        content = (work / 'gpu-linear.png').read_bytes()
        assert gpu['backend'] == 'wgpu' and content.startswith(b'\x89PNG\r\n\x1a\n')
        results['gpu_raster'] = {'admitted': True, 'backend': gpu['backend'], 'png_sha256': digest(content)}
    else:
        results['gpu_raster'] = refusal(candidate, work, gpu_args, 'png', ('unsupported_texture_backend', '--backend'))
    results['raster_does_not_accept_trace_flag'] = refusal(candidate, work, ('render', '--scene', 'linear.json', TRACE_FLAG),
                                                           'png', ('usage', TRACE_FLAG))
    progressive = ('trace-progressive', '--scene', 'linear.json', '--opaque-base-color', '--width', 24, '--height', 17,
                   '--preview-dir', 'no-previews')
    results['progressive_linear_scene'] = refusal(candidate, work, progressive, 'png', ('unsupported_progressive', 'scene'))
    results['progressive_linear_flag'] = refusal(candidate, work, (*progressive, TRACE_FLAG), 'png', ('unsupported_progressive', TRACE_FLAG))
    assert not (work / 'no-previews').exists()
    for name in ('nearest_mask', 'metallic_map', 'normal_map', 'double_sided', 'ordinary_water'):
        guard = copy.deepcopy(linear)
        panel = guard['objects'][-1]  # NEAREST sibling, not an already-invalid LINEAR native declaration.
        if name == 'nearest_mask': panel['base_color_texture']['alpha_cutoff'] = 0.0
        if name == 'metallic_map': panel['metallic_roughness_texture'] = {'image': 0}
        if name == 'normal_map':
            guard['images'].append(base64.b64encode(png([(128, 128, 255, 255)] * 6)).decode())
            tangents = base64.b64encode(struct.pack('<16f', *(4 * (1., 0., 0., 1.)))).decode()
            panel['normal_texture'] = {'image': 1, 'scale': 1.0, 'tangents_f32le': tangents}
        if name == 'double_sided': panel['double_sided'] = True
        if name == 'ordinary_water':
            del panel['base_color_texture']
            panel['geometry'] = {'kind': 'water', 'size': 4, 'resolution': 16, 'amplitude': .07}
        path = work / (name + '.json'); write(path, guard)
        # Prove these really are admitted native input scenes, rather than a
        # syntax/type refusal masquerading as a texture-profile guard.
        call(candidate, work, 'inspect', '--scene', path.name)
        results[name] = refusal(candidate, work, command(path.name, 'exr', 1, linear=True), 'exr', contract)
    return results


def compare_green(base, candidate, proof, frozen, gpu_linear=False):
    reference = proof / 'r129'; work = proof / 'r130'; work.mkdir()
    variants = {kind: import_chart(candidate, work, kind) for kind in ('linear', 'varying', 'nearest')}
    for k, v in frozen['fixture_sha256'].items():
        assert digest((work / k).read_bytes()) == v, k
    call(candidate, work, 'render', '--scene', 'linear.json', '--width', W, '--height', H, '--out', 'raster.png')
    assert digest((work / 'raster.png').read_bytes()) == frozen['raster_png_sha256']
    transport = {}; outputs = {}; default = {}
    for fmt in CASE:
        raw, report = render(candidate, work, 'nearest.json', 'nearest-trace', fmt)
        assert {'sha256': digest(raw), 'stat': report} == frozen['nearest_route'][fmt], (fmt, report, frozen['nearest_route'][fmt])
        default[fmt] = refusal(candidate, work, command('linear.json', fmt, 5), fmt, ('unsupported_texture_backend', 'geometry'))
        assert default[fmt] == frozen['linear_refusals'][fmt]['ordinary_trace']
        actual, stats = render(candidate, work, 'linear.json', 'linear-trace', fmt, linear=True)
        outputs[fmt] = actual
        transport[fmt] = {'sha256': digest(actual), 'stat': stats}
        assert actual != raw, 'new filtered path must disagree with old nearest control'
        assert stats['tracer_bytes'] == report['tracer_bytes'], 'shared image and binding layout budget changed'
    actual, raw_sha = unpack_exr(outputs['exr'])
    with_oracle = {mode: delta(actual, unpack_exr((reference / ('ref-' + mode + '.exr')).read_bytes())[0])
                   for mode in ('correct', *BREAKS)}
    assert with_oracle['correct']['max_abs_rgb'] <= F32_FLOAT_TOL, with_oracle
    assert all(with_oracle[mode]['pixels_over_1e-4'] > 500 for mode in BREAKS), with_oracle

    alpha = copy.deepcopy(variants['linear'])
    replacement = png([(*c[:3], 255 - c[3]) for c in COLORS])
    alpha['images'] = [base64.b64encode(replacement).decode('ascii')]
    for i, o in enumerate(alpha['objects']):
        o['base_color_texture']['alpha_factor'] = float(i % 2)
    write(work / 'alpha.json', alpha)
    for fmt in CASE:
        variant, _ = render(candidate, work, 'alpha.json', 'alpha-trace', fmt, linear=True)
        assert variant == outputs[fmt], fmt

    varying_raw, _ = render(candidate, work, 'varying.json', 'varying-trace', 'exr', 1, linear=True, sky=0)
    varying, varying_sha = unpack_exr(varying_raw)
    varied_checks = []
    for p in frozen['varying_probes']:
        x, y = p['xy']; v = varying[y * W + x]
        e = max(abs(a - b) for a, b in zip(v, p['reference_rgb_f32'], strict=True))
        assert e <= VARY_FLOAT_TOL, (p, v, e)
        varied_checks.append(dict(p, actual_linear_rgb_f32=v, max_abs_error=e))
    assert all(digest((work / k).read_bytes()) == v for k, v in frozen['fixture_sha256'].items())
    guards = guard_profiles(candidate, work, variants['linear'], gpu_linear)
    return {'candidate_exe_sha256': digest(candidate.read_bytes()), 'phase': 'GREEN: real CLI ordinary CPU trace, independent analytic UV + scalar references',
            'actual_outputs': transport, 'ordinary_linear_refusals_unchanged': default, 'new_scope_guards': guards,
            'r129_nearest_png_hdr_exr_and_stable_receipts_exact': True, 'r129_linear_raster_exact': True,
            'exact_opaque_alpha_inversion_png_hdr_exr': True, 'float_oracle': with_oracle,
            'actual_exr_rgb_f32_sha256': raw_sha, 'varying_exr_rgb_f32_sha256': varying_sha, 'varying_probes': varied_checks,
            'size': [W, H], 'samples_constant': 5, 'samples_per_varying_probe': 1}


def main():
    if not __debug__:
        raise SystemExit('Run without -O: verification needs assertions.')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', required=True, type=Path, help='Exact issued R129 Linux Release binary')
    p.add_argument('--candidate', type=Path, help='Omit for RED; pass a new binary for GREEN against fresh exact R129')
    p.add_argument('--proof-dir', required=True, type=Path, help='A new/empty output directory')
    p.add_argument('--gpu-linear', action='store_true', help='Candidate is a GPU-enabled R139+ build with a working adapter')
    a = p.parse_args(); work = a.proof_dir.resolve(); base = a.baseline.resolve()
    assert digest(base.read_bytes()) == BASE_SHA, 'Requires the exact issued R129 optimized Linux executable'
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise SystemExit('Choose a new/empty proof directory.')
    report = frozen_controls(base, work / 'r129')
    report.update(phase='RED: issued R129 only; no R130 result yet', size=[W, H], samples_constant=5, samples_per_varying_probe=1,
                  declared_max_abs_float_error=F32_FLOAT_TOL, declared_max_varying_probe_absolute_error=VARY_FLOAT_TOL)
    (work / 'R130-trace-linear-RED.json').write_text(json.dumps(report, indent=2) + '\n')
    if a.candidate:
        green = compare_green(base, a.candidate.resolve(), work, report, a.gpu_linear)
        green['red_receipt_sha256'] = digest((work / 'R130-trace-linear-RED.json').read_bytes())
        (work / 'R130-trace-linear-GREEN.json').write_text(json.dumps(green, indent=2) + '\n')
        print(f"GREEN: {W*H*3} raw EXR words, max color error {green['float_oracle']['correct']['max_abs_rgb']:.8g}, {len(green['varying_probes'])} analytic hit UV controls; {len(green['new_scope_guards'])} typed guards; exact ordinary NEAREST and raster")
    else:
        print('RED:', report['linear_refusals']['exr'])
        print(f"Frozen {W*H*3} scalar RGB f32 EXR words, {len(report['varying_probes'])} analytic one-spp hit controls, and legacy NEAREST PNG/HDR/EXR + LINEAR raster.")


if __name__ == '__main__':
    main()
