#!/usr/bin/env python3
"""Read each standard APNG frame independently and compare to real R115 CPU renders."""
import argparse
import json
from pathlib import Path
import struct
import zlib

from reference_scene_png import _Pixels, inspect_png
from verify_external_skin_pose import good, refused, run, sha, write_glb
from verify_weighted_skin_pose import f32, fixture

SOURCE_SHA = '5efc1bdfe8f472264f2ac9103b8e199e8de8a7e3c97e23656fa7abe8e3495683'
PLAY = 'play-external-rig'
WIDTH, HEIGHT, FPS = 195, 153, 8


def apng(path, width, height, fps):
    """Independent APNG chunk/CRC/sequence validation and full RGB decode."""
    assert path.stat().st_size <= 48 * 1024 * 1024
    data = path.read_bytes()
    assert data[:8] == b'\x89PNG\r\n\x1a\n'
    offset = 8
    current = None
    n = sequence = 0
    srgb = False
    output = []
    footer = False
    while offset < len(data):
        count, tag = struct.unpack_from('>I4s', data, offset)
        content = data[offset + 8:offset + 8 + count]
        crc = struct.unpack_from('>I', data, offset + 8 + count)[0]
        assert zlib.crc32(content, zlib.crc32(tag)) == crc, tag
        if offset == 8:
            assert tag == b'IHDR' and struct.unpack('>IIBBBBB', content) == (width,height,8,2,0,0,0)
        elif tag == b'sRGB':
            assert not srgb and sequence == 0 and content == b'\x00'
            srgb = True
        elif tag == b'acTL':
            assert not n and sequence == 0
            n, plays = struct.unpack('>II', content)
            assert 2 <= n <= 64 and plays == 1
        elif tag == b'fcTL':
            assert n and len(output) < n
            if current is not None:
                current.finish()
                output.append(current.digest.hexdigest())
            assert struct.unpack('>IIIIIHHBB', content) == (sequence,width,height,0,0,1,fps,0,0)
            sequence += 1
            current = _Pixels(width, height, 3, samples=None)
        elif tag == b'IDAT':
            assert current is not None and not output
            current.idat(content)
        elif tag == b'fdAT':
            assert current is not None and output and struct.unpack_from('>I',content)[0] == sequence
            sequence += 1
            current.idat(content[4:])
        elif tag == b'IEND':
            assert count == 0 and offset + 12 == len(data) and srgb and current is not None
            current.finish()
            output.append(current.digest.hexdigest())
            footer = True
        else:
            raise AssertionError(tag)
        offset += 12 + count
    assert footer and len(output) == n
    return output


def call(engine, project, destination, *, fps=FPS, width=WIDTH, height=HEIGHT):
    return run(engine, PLAY, '--scene',project,'--fps',fps,'--width',width,'--height',height,'--out',destination)


def packed(engine, source, out):
    good(run(engine,'import-external-rig','--asset',source,'--out',out))
    return out


def frozen_frames(engine, package, root, times):
    first = None
    pixels = []
    intervals = []
    for i, t in enumerate(times):
        path = root / f'pose{i}.scene.json'
        frame = good(run(engine,'sample-external-rig','--scene',package,'--time',t,'--out',path))
        intervals.append(frame['interval'])
        original = json.loads(path.read_bytes())
        if first is None:
            first = (original['camera'],original['light'])
        original['camera'], original['light'] = first
        fixed = root/f'fixed{i}.scene.json'
        fixed.write_text(json.dumps(original,separators=(',',':')))
        out = root/f'fixed{i}.png'
        good(run(engine,'render','--scene',fixed,'--width',WIDTH,'--height',HEIGHT,'--backend','cpu','--out',out))
        pixels.append(inspect_png(out,WIDTH,HEIGHT)['pixel_sha256'])
    return dict(pixels=pixels,intervals=intervals,camera=first[0],light=first[1])


def altered(raw, out, *, times=None, cancel=False):
    json_size = struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:20+json_size])
    binary = bytearray(raw[28+json_size:])
    animation, = doc['animations']
    timeline = animation['samplers'][0]['input']
    def loc(i):
        a=doc['accessors'][i]; v=doc['bufferViews'][a['bufferView']]
        return a,v.get('byteOffset',0)+a.get('byteOffset',0)
    if times is not None:
        a, off = loc(timeline)
        values = tuple(map(f32,times))
        a['min'],a['max'] = [values[0]],[values[-1]]
        struct.pack_into('<3f',binary,off,*values)
    if cancel:
        # At time .375 only the child applies 180 degrees after IBM. Vertex
        # four has distinct active slots 0 and 2, both now weigh 1/2, so the
        # claimed +X normal cancels. Earlier grid frames remain representable.
        attrs = doc['meshes'][0]['primitives'][0]['attributes']
        _, weights = loc(attrs['WEIGHTS_0'])
        struct.pack_into('<4f', binary, weights+4*16, .5,0.,.5,0.)
        _, normal = loc(attrs['NORMAL'])
        struct.pack_into('<3f', binary, normal+4*12, 1.,0.,0.)
        channel, = [c for c in animation['channels'] if c['target']['path']=='rotation']
        _, rotation = loc(animation['samplers'][channel['sampler']]['output'])
        struct.pack_into('<4f',binary,rotation+16,0.,0.,0.,1.)
    write_glb(out,doc,binary)


def positives(engine, issued, root, package, times):
    out = root/'one sequence.png'
    baseline = frozen_frames(issued,package,root,times)
    report = good(call(engine,package,out))
    pixels = apng(out,WIDTH,HEIGHT,FPS)
    assert len(set(pixels))==len(pixels) and pixels==baseline['pixels']
    assert report['intervals']==baseline['intervals'] and report['times_seconds']==times
    # Native JSON serializes f32 directly; receipt JSON Value may spell the
    # same binary f32 via a longer f64 decimal. Compare the represented view.
    def view_bits(info):
        return {key: tuple(map(f32,value)) if isinstance(value,list) else f32(value)
                for key,value in info.items()}
    for key in ('camera','light'):
        assert view_bits(report[key]) == view_bits(baseline[key])
    assert report['scope']=='external_rig_apng' and report['backend']=='software'
    assert report['plays']==1 and report['fps']==FPS and report['frames']==len(times)
    assert report['output_bytes']==out.stat().st_size
    assert report['work']=={
        'package_reads':1,'base64_decodes':1,'package_bytes':package.stat().st_size,
        'profile_parses':1,'timeline_rows_validated':3,'track_rows_validated':9,
        'vertex_rows_validated':10,'bind_rows_validated':2,'index_rows_validated':24,
        'renderers':1,
    }
    sentinel = out.read_bytes()
    refused(call(engine,package,out),'output_conflict','--out')
    assert out.read_bytes()==sentinel
    return dict(frames=pixels, intervals=baseline['intervals'], output_bytes=len(sentinel),
                sha256=sha(sentinel), times=times, work=report['work'],
                frozen_package_read_bytes=len(times)*package.stat().st_size)


def negatives(engine, issued, root, package, raw):
    absent = root/'never created.png'
    refused(call(engine,package,absent,fps=1),'external_playback_grid','--fps')
    refused(call(engine,package,absent,width=641),'external_playback_budget','--width')
    refused(call(engine,package,absent,width=640,height=361),'external_playback_budget','--width')
    malformed = root/'malformed.rig.scene.json'
    malformed.write_text('{"version":1,"kind":"external_rig","glb_base64":"AB=="}')
    refused(call(engine,malformed,absent),'invalid_external_rig','--scene')
    link = root/'link.rig.scene.json'
    link.symlink_to(package)
    refused(call(engine,link,absent),'input_file_type','--scene')
    for kind,timeline,code in (
        ('long',(0.,.375,10.),'external_playback_budget'),
        ('unrepresentable',(1e22,1.25e22,1.5e22),'external_playback_grid'),
    ):
        source = root/f'{kind}.glb'
        altered(raw,source,times=timeline)
        path = packed(issued,source,root/f'{kind}.rig.scene.json')
        refused(call(engine,path,absent,fps=60),code,'--fps')
    late = root/'cancellation.glb'
    altered(raw,late,cancel=True)
    cancelled = packed(issued,late,root/'cancellation.rig.scene.json')
    first_two = [0.,.125,.25]
    for i,t in enumerate(first_two):
        good(run(issued,'sample-external-rig','--scene',cancelled,'--time',t,'--out',root/f'before-cancel-{i}.scene.json'))
    refused(run(issued,'sample-external-rig','--scene',cancelled,'--time',.375,'--out',root/'invalid.scene.json'),
            'invalid_skeletal_glb','NORMAL')
    refused(call(engine,cancelled,absent),'invalid_skeletal_glb','NORMAL')
    assert not absent.exists() and not list(root.glob('.rozz-*.tmp'))
    return dict(three_valid_frames_before_fourth_fails=first_two, no_partial=True,
                other_refusals=['grid','frame count','width','area','malformed envelope','symlink','grid precision'])


def main():
    if not __debug__:
        raise SystemExit('run without Python optimization')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--issued',type=Path,required=True,help='frozen R115')
    parser.add_argument('--engine',type=Path,help='candidate; omit for frozen missing-sequence red')
    parser.add_argument('--work',type=Path,required=True,help='fresh witness directory')
    args = parser.parse_args()
    issued, root = args.issued.resolve(), args.work.resolve()
    root.mkdir()
    source = root/'external ribbon.glb'
    fixture(source)
    raw = source.read_bytes()
    assert sha(raw)==SOURCE_SHA
    packaged = packed(issued,source,root/'first.rig.scene.json')
    portable = root/'portable only'
    portable.mkdir()
    moved = portable/'external only.rig.scene.json'
    packaged.rename(moved)
    source.unlink()
    absent = root/'frozen absent.png'
    failed = refused(call(issued,moved,absent),'usage',PLAY)
    assert not absent.exists() and len(list(portable.iterdir()))==1
    receipt = {'frozen_red':failed,'source_sha256':SOURCE_SHA}
    if args.engine:
        engine = args.engine.resolve()
        first = root/'unaltered'
        first.mkdir()
        receipt['original'] = positives(engine,issued,first,moved,[i/FPS for i in range(8)])
        shifted = root/'nonzero and nongrid finish'
        shifted.mkdir()
        source = shifted/'shifted.glb'
        altered(raw,source,times=(.125,.5,1.0625))
        shifted_package = packed(issued,source,shifted/'shifted.rig.scene.json')
        source.unlink()
        receipt['shifted'] = positives(engine,issued,shifted,shifted_package,[.125+i/FPS for i in range(8)])
        assert receipt['shifted']['intervals'][-1]==[1,2]
        failure = root/'refusals'
        failure.mkdir()
        receipt['guards'] = negatives(engine,issued,failure,moved,raw)
    print(json.dumps(receipt,sort_keys=True))


if __name__=='__main__':
    main()
