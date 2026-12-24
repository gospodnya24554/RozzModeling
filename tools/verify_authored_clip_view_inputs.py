#!/usr/bin/env python3
"""Independent original source/pose controls for the offscreen authored viewer tests."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess

from verify_external_skin_pose import refused, run, sha


R125 = '3e1e1c3bc2a2cfb3e322e03694b5503307ed60a523112e76cc24718093fb7e6d'
ASSETS = {
    'bo': '23687b89ab7111a79e436361f0f7c4a9b594a138329be37a3d3678a6184dcd2d',
    'rina': 'b40013b52e34d7fa783d3c797bf5870700d93ca845b8f9a32b3cb3ea67d88595',
}


def png_controls(issued, source, tag, work):
    from PIL import Image
    from verify_external_rig_apng import apng
    from verify_external_rig_direct import Oracle, authored_scene, write_native
    from verify_external_skin_pose import good
    model = Oracle(source)
    raw = model.raw
    assert sha(raw) == ASSETS[tag]
    p = work / 'issued.png'
    receipt = good(run(issued,'play-external-rig','--asset',source,'--clip','Walk',
                       '--fps',24,'--width',320,'--height',240,'--out',p))
    frames = apng(p,320,240,24)
    assert len(frames)==receipt['frames']==29
    assert receipt['mesh_root_order']==model.root_order and receipt['material_order']==model.material_order
    keys,_ = model.clips['Walk']
    assert float(keys[0])==0.
    probes = [('start',float(keys[0]),0),('authored-key1',float(keys[1]),None),
              ('grid6',6./24,6),('grid10',10./24,10),('exact-end',float(keys[-1]),None)]
    times=[t for _,t,_ in probes]
    cases=[]
    with Image.open(p) as raw_animation:
        for (name,t,index),palette in zip(probes, model.matrices('Walk',times),strict=True):
            control=work/(name+'.scene.json')
            authored=authored_scene(model,palette,receipt['camera'],receipt['light'])
            write_native(authored,control)
            case=dict(tag=name,time=t,scene=control.name,geometry_sha256=sha(control.read_bytes()))
            if index is not None:
                assert receipt['times_seconds'][index]==t
                raw_animation.seek(index)
                data=raw_animation.tobytes()
                assert sha(data)==frames[index]
                path=work/(name+'.rgb')
                path.write_bytes(data)
                case.update(apng_rgb=path.name, rgb_sha256=frames[index])
            cases.append(case)
    (work/'cases.json').write_text(json.dumps(cases,indent=2)+'\n')
    assert source.read_bytes()==raw
    return dict(asset_sha256=sha(raw),issued_png_sha256=sha(p.read_bytes()),frames=len(frames),
                count_vertices=receipt['vertices'],count_triangles=receipt['triangles'],
                actual_material_order=receipt['material_order'],actual_root_order=receipt['mesh_root_order'],
                independent_poses=cases)


def candidate_guards(engine, bo, work):
    from verify_external_rig_shared_roots import author
    from verify_external_rig_stride import contents
    from verify_external_skin_pose import write_glb
    before=bo.read_bytes()
    check={}
    args=['window','--rig-asset',bo,'--clip','Walk']
    check['mixed-editor']=refused(run(engine,*args,'--scene','never.json'),'usage','window')
    check['mixed-indexed']=refused(run(engine,*args,'--indexed-atlas','never.rzim'),'usage','window')
    check['no-output-mode']=refused(run(engine,*args,'--out','never.png'),'usage','window')
    check['wrong-exact-name']=refused(run(engine,*args[:-1],'walk'),'external_rig_clip','--clip')
    check['missing-clip']=refused(run(engine,*args[:3]),'usage','window')
    path=work/'nonregular-link.glb'
    path.symlink_to(bo.resolve())
    check['symlink-source']=refused(run(engine,'window','--rig-asset',path,'--clip','Walk'),
                                   'input_file_type','--rig-asset')
    oversize=work/'oversize.glb'
    with oversize.open('xb') as f: f.truncate(2*1024*1024+1)
    check['raw-cap']=refused(run(engine,'window','--rig-asset',oversize,'--clip','Walk'),
                            'input_too_large','--rig-asset')
    orig=work/'small.glb'
    author(orig)
    doc, data=contents(orig)
    raw=bytearray(data)
    for animation in doc['animations']:
        inputs={s['input'] for s in animation['samplers']}
        assert len(inputs)==1
        a=doc['accessors'][inputs.pop()]
        offset=doc['bufferViews'][a['bufferView']].get('byteOffset',0)+a.get('byteOffset',0)
        coords=tuple(x*64 for x in struct.unpack_from('<3f',raw,offset))
        struct.pack_into('<3f',raw,offset,*coords)
        a['min'],a['max']=[coords[0]],[coords[-1]]
    long=work/'long.glb'
    write_glb(long,doc,raw)
    check['viewer-time-span']=refused(run(engine,'window','--rig-asset',long,'--clip','Mantle turn'),
                              'external_rig_view_budget','--clip')
    # Prove the real route reached its native boundary, without inventing a
    # successful X11/UI run. The same pinned path is driven offscreen in Rust.
    env=dict(os.environ)
    env.pop('DISPLAY',None)
    env.pop('WAYLAND_DISPLAY',None)
    no_display=subprocess.run([engine,*map(str,args)],env=env,capture_output=True,timeout=20,cwd=work)
    check['actual-no-display']=refused(no_display,'desktop','window')
    assert not (work/'never.png').exists() and bo.read_bytes()==before
    return check


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--issued',type=Path,required=True,help='pinned R125 executable')
    parser.add_argument('--engine',type=Path,help='built Linux desktop R126 (no display necessary)')
    parser.add_argument('--bo',type=Path,required=True)
    parser.add_argument('--rina',type=Path,required=True)
    parser.add_argument('--work',type=Path,required=True,help='new output directory')
    args=parser.parse_args()
    args.work.mkdir(parents=True,exist_ok=False)
    issued=args.issued.resolve()
    assert hashlib.sha256(issued.read_bytes()).hexdigest()==R125
    d=dict(issued_sha256=R125,assets={})
    for tag in ('bo','rina'):
        source=getattr(args,tag).resolve()
        target=args.work/tag
        target.mkdir()
        d['assets'][tag]=png_controls(issued,source,tag,target)
    d['frozen_window']=refused(run(issued,'window','--rig-asset',args.bo,'--clip','Walk'),
                               'usage','--rig-asset')
    if args.engine:
        engine=args.engine.resolve()
        guard_dir=args.work/'guards'
        guard_dir.mkdir()
        d['candidate_sha256']=sha(engine.read_bytes())
        d['candidate_typed_guards']=candidate_guards(engine,args.bo.resolve(),guard_dir)
    (args.work/'receipt.json').write_text(json.dumps(d,indent=2)+'\n')


if __name__ == '__main__':
    main()
