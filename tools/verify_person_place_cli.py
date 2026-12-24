#!/usr/bin/env python3
"""Actual native combined-entry contract and fail-closed output guards (no separate draws)."""
import argparse
import bisect
import hashlib
import json
from pathlib import Path
import struct
import subprocess

from PIL import Image

TRAVEL = "c2d46d21d4b8659b3991f595e4b3a7777389ec4124b957a5a84ffc00fbf8a9cf"
ROUTE = "render-person-place"
WIDTH, HEIGHT, FPS = 640, 360, 24
TILES = [[x,z] for z in range(-1,2) for x in range(-2,0)]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def call(exe,bo,scene,atlas,out):
    r=subprocess.run([exe, ROUTE, "--asset", bo, "--scene", scene,
                      "--height-atlas", atlas, "--out",out],capture_output=True,timeout=180)
    if r.returncode==0:
        assert not r.stderr,r.stderr.decode()
        return r.returncode,json.loads(r.stdout)
    assert not r.stdout,r.stdout.decode()
    return r.returncode,json.loads(r.stderr)


def walk_keys(glb):
    b=glb.read_bytes()
    sig,ver,l,n,kind=struct.unpack_from("<4sIII4s",b)
    assert (sig,ver,l,kind)==(b'glTF',2,len(b),b'JSON')
    d=json.loads(b[20:20+n])
    [a]=[a for a in d['animations'] if a['name']=='Walk']
    [timeline]=set(s['input'] for s in a['samplers'])
    key=d['accessors'][timeline]
    view=d['bufferViews'][key['bufferView']]
    off=28+n+view['byteOffset']+key.get('byteOffset',0)
    assert key['count']==48 and key['componentType']==5126 and key['type']=='SCALAR'
    return struct.unpack_from('<48f',b,off)


def actual_packets(atlas):
    # Independent addressed-wire record accounting, not reconstructed by
    # multiplying the receipt's reported tile count.
    h=atlas.read_bytes()[:64]
    fields=struct.unpack_from('<8sIIiiIIII',h)
    magic,size,reserved,x0,z0,tx,tz,n,chunk_size=fields
    assert (magic,size,reserved,n)==(b'RZHF1\0\0\0',64,0,16)
    cols=(tx*n+3+63)//64
    atlas_rows=tz*n+3
    def demand(mx,mz):
        x,z=(mx-x0)*n,(mz-z0)*n
        x1=(x+2*n+2)//64
        return {(r*cols+c) for r in range(z,z+2*n+3) for c in range(x//64,x1+1)}
    first,second=demand(-2,-1),demand(-2,0)
    new=second-first
    rest=set(range(cols*atlas_rows))-first-second
    assert (len(first),len(second),len(new),len(first&second))==(70,70,32,38)
    return first,second,new,rest


def run(exe,bo,scene,atlas,out,in_place=None,pixels=False):
    assert sha(bo)==TRAVEL
    original=[sha(p) for p in (bo,scene,atlas)]
    request=json.loads(scene.read_text())
    out.mkdir()
    main=out/'combined.png'
    code,report=call(exe,bo,scene,atlas,main)
    assert code==0 and report['ok'],report
    assert report['command']==ROUTE and report['backend']=='software'
    assert (report['frames'],report['fps'],report['width'],report['height'])==(29,FPS,WIDTH,HEIGHT)
    keys=walk_keys(bo)
    times=[i/24 for i in range(29)]
    def interval(t):
        hi=bisect.bisect_left(keys,t)
        return [hi,hi] if keys[hi]==t else [hi-1,hi]
    assert report['times_seconds']==times and report['intervals']==[interval(t) for t in times]
    assert report['authored_end_seconds']==keys[-1] and times[-1]<keys[-1]
    lens=request['scene']['camera']
    got=report['camera']
    assert np32(got['eye']+got['target']+[got['fov_y_deg']])==np32(lens['eye']+lens['target']+[lens['fov_y_deg']])
    assert report['actor_translation']==request['actor_translation'] or np32(report['actor_translation'])==np32(request['actor_translation'])
    assert report['floor_y']==request['floor_y']
    assert report['union_tiles']==TILES
    assert [x['min'] for x in report['packets']]==[[-2,-1],[-2,0]]
    assert [x['chunks'] for x in report['packets']]==[[2,2],[2,2]]
    assert [x['height_reads'] for x in report['packets']]==[70,32]
    assert [x['reused_records'] for x in report['packets']]==[0,38]
    assert [x['header_bytes'] for x in report['packets']]==[64,64]
    assert [x['logical_height_bytes'] for x in report['packets']]==[70*260,32*260]
    assert report['atlas_startup_header_bytes']==64
    assert report['atlas_positioned_reads']==105 and report['atlas_logical_bytes']==102*260+3*64
    assert report['render_world_draws']==29 and report['renderers']==1
    assert report['landmark_ids']==[o['id'] for o in request['scene']['objects'] if o['geometry']['kind']!='terrain']
    assert report['meshes']=={"terrain":6,"landmarks":2,"actor":40}
    assert report['output_bytes']==main.stat().st_size
    with Image.open(main) as apng:
        assert apng.size==(WIDTH,HEIGHT) and apng.n_frames==29
        if pixels:
            assert len({hashlib.sha256(picture.convert('RGB').tobytes()).hexdigest()
                        for picture in sequence(apng)})==29

    checked={}
    def refusal(label,file_scene=scene,file_atlas=atlas,file_bo=bo,existing=False,code=None):
        target=out/(label+'.png')
        if existing: target.write_bytes(b'old destination')
        rc,f=call(exe,file_bo,file_scene,file_atlas,target)
        assert rc and not f['ok'],(label,f)
        assert code is None or f['error']['code']==code,(label,f)
        if existing:
            assert target.read_bytes()==b'old destination'
        else:
            assert not target.exists(),label
        checked[label]=f['error']

    def changed_scene(label,edit):
        doc=json.loads(scene.read_text())
        edit(doc)
        result=out/(label+'.json')
        result.write_text(json.dumps(doc,separators=(',',':'))+'\n')
        return result

    first,second,new,unchecked=actual_packets(atlas)
    assert first&second and new.isdisjoint(first)
    bad=out/'bad-new-record.rzhf'
    data=bytearray(atlas.read_bytes())
    # Corrupt only a positioned record first needed in packet 1. Its stored
    # CRC remains unchanged, so packet 0 still proves no false early failure.
    data[64+min(new)*260+4]^=1
    bad.write_bytes(data)
    refusal('second-demand-bad-record',file_atlas=bad,code='atlas_checksum')
    refusal('occupied-output',existing=True,code='output_conflict')
    refusal('bad-floor',file_scene=changed_scene('bad-floor-input',lambda d:d.__setitem__('floor_y',d['floor_y']+.01)),code='person_place_datum')
    refusal('late-footprint',file_scene=changed_scene('late-footprint-input',lambda d:d['corridor_xz'][1].__setitem__(1,.12)),code='person_place_footprint')
    assert int(checked['late-footprint']['message'].split()[1].rstrip(':')) > 0
    refusal('same-demand',file_scene=changed_scene('same-demand-input',
            lambda d:d['demand_targets'].__setitem__(1,d['demand_targets'][0])),code='person_place_demands')
    linked=out/'alias.rzhf'
    linked.symlink_to(atlas)
    refusal('atlas-symlink',file_atlas=linked,code='input_file_type')
    if in_place is not None:
        refusal('wrong-in-place-actor',file_bo=in_place,code='person_place_actor_scope')
    if unchecked:
        far=out/'unchecked-record.rzhf'
        data=bytearray(atlas.read_bytes())
        data[64+max(unchecked)*260+4]^=1
        far.write_bytes(data)
        other=out/'unchecked-identical.png'
        rc,q=call(exe,bo,scene,far,other)
        assert rc==0 and q['ok'] and other.read_bytes()==main.read_bytes(),q
    assert original==[sha(p) for p in (bo,scene,atlas)]
    receipt={"engine_sha256":sha(exe),"input_sha256":dict(zip(("asset","scene","atlas"),original)),
        "receipt":report,"apng_sha256":sha(main),"refusals":checked,"unrelated_record_not_read":bool(unchecked)}
    path=out/'actual-cli-check.json'
    path.write_text(json.dumps(receipt,indent=2)+'\n')
    print(sha(path),path)


def sequence(im):
    for i in range(im.n_frames):
        im.seek(i)
        yield im


def np32(v):
    return tuple(struct.pack('<f',f) for f in v)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('engine','asset','scene','atlas','new_room'):
        p.add_argument(name,type=Path)
    p.add_argument('--in-place',type=Path)
    p.add_argument('--pixels',action='store_true')
    a=p.parse_args()
    run(a.engine.resolve(strict=True),a.asset.resolve(strict=True),a.scene.resolve(strict=True),
        a.atlas.resolve(strict=True),a.new_room.resolve(),
        a.in_place.resolve(strict=True) if a.in_place else None,a.pixels)
