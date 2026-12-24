#!/usr/bin/env python3
"""Independent authored normals over two nondegenerate indexed triangles."""
import argparse
from pathlib import Path
from verify_external_skin_pose import Builder


def fixture(out, mode):
    b = Builder()
    # Two distinct triangles meet at a joined indexed row. Face geometry
    # supplies +Z and -Z area at row zero, but authored NORMAL is +Z.
    p = [(0.,0.,0.),(1.,0.,0.),(0.,1.,0.),(-1.,0.,0.),
         (0.,-.75 if mode == 'late-degenerate' else -1.,0.)]
    if mode == 'unused':
        p.append((.25,.25,0.25))
    j = [(0,0,0,0)]*len(p)
    if mode == 'late-degenerate':
        j[2] = (1,0,0,0)
    n = [(0.,0.,1.)]*len(p)
    if mode == 'zero-normal':
        n[2]=(0.,0.,0.)
    c = [(-0.,.271,.733),(.899,.216,.145),(.201,.817,.417),
         (.571,.177,.169),(.219,.404,.711)]+[(.99,.99,.99)]*(len(p)-5)
    i = [(0,),(1,),(2,),(0,),(4,),(3,)]
    attrs = {
        'POSITION': b.rows(p,'VEC3',target=34962,bounds=True),
        'NORMAL': b.rows(n,'VEC3',target=34962),
        'JOINTS_0': b.rows(j,'VEC4',5123,34962),
        'WEIGHTS_0': b.rows([(1.,0.,0.,0.)]*len(p),'VEC4',target=34962),
        'COLOR_0': b.rows(c, 'VEC3', target=34962),
    }
    faces = b.rows(i,'SCALAR',5123,34963)
    ident = tuple(float(i%5==0) for i in range(16))
    ibm = b.rows([ident]*2,'MAT4')
    times = b.rows([(0.,),(.5,),(1.,)],'SCALAR',bounds=True)
    offsets = [(0.,0.,0.), (0.,-1.,0.), (0.,0.,0.)] if mode == 'late-degenerate' else [
        (0.,0.,0.),(.25,.125,0.),(0.,0.,0.)
    ]
    translations = b.rows(offsets,'VEC3')
    doc = dict(asset=dict(version='2.0',generator='independently authored opposing area normals'),
               scenes=[dict(nodes=[2,0])], scene=0,
               nodes=[dict(name='base',children=[1]),dict(name='detail_joint'),dict(mesh=0,skin=0)],
               skins=[dict(skeleton=0,joints=[0,1],inverseBindMatrices=ibm)],
               meshes=[dict(primitives=[dict(attributes=attrs,indices=faces,material=0)])],
               materials=[dict(doubleSided=True,pbrMetallicRoughness=dict(
                   baseColorFactor=[.875,.5625,.3125,1.],roughnessFactor=.5,metallicFactor=.25))],
               animations=[dict(name='Authored turn',samplers=[dict(input=times,output=translations)],
                  channels=[dict(sampler=0,target=dict(node=(1 if mode == 'late-degenerate' else 0),path='translation'))])])
    b.write(doc,out)


import base64
import hashlib
import json
from bisect import bisect_left

from verify_external_skin_pose import good, refused, run, sha


RINA_SHA = 'b40013b52e34d7fa783d3c797bf5870700d93ca845b8f9a32b3cb3ea67d88595'
R124_SHA = '406567f5a7253fd631da3644d4f7cf5aae8351826cbfbc83f942591afd7232b8'
R124_RUN_SHA = '174f854dfd105aaf88d5b21444fa2d20efaf4d9e455ab7b39fa8ea8582399736'


def canonical_apng(exe, src, dst, name, fps=4, width=195, height=153):
    return run(exe,'play-external-rig','--asset',src,'--clip',name,'--fps',fps,
               '--width',width,'--height',height,'--out',dst)


def small(issued, engine, work):
    from verify_external_rig_apng import apng
    controls={}
    leaf=work/'does not exist.png'
    for mode in ('cancel','unused','zero-normal','late-degenerate'):
        glb=work/(mode+'.glb')
        fixture(glb,mode)
        digest=sha(glb.read_bytes())
        if mode=='cancel':
            controls['frozen_cancel']=refused(canonical_apng(issued,glb,leaf,'Authored turn'),
                                              'invalid_mesh','objects[0].geometry.positions[0]')
            assert not leaf.exists()
            out=work/'new authored cancellation.png'
            reply=good(canonical_apng(engine,glb,out,'Authored turn'))
            pixels=apng(out,195,153,4)
            assert reply['frames']==5 and reply['vertex_color_rows']==5
            assert len(set(pixels))==3 and pixels[0]==pixels[-1]
            controls['valid_authored']=dict(asset_sha256=digest,apng_sha256=sha(out.read_bytes()),
                                            rgb_sha256=pixels,frames=reply['frames'])
            packed=work/'manual legacy.rig.scene.json'
            packed.write_text(json.dumps(dict(version=1,kind='external_rig',
                                glb_base64=base64.b64encode(glb.read_bytes()).decode()),separators=(',',':'))+'\n')
            for tag,binary in [('frozen',issued),('current',engine)]:
                controls[tag+'_legacy_pack_apng']=refused(run(binary,'play-external-rig',
                     '--scene',packed,'--clip','Authored turn','--fps',4,'--width',195,
                     '--height',153,'--out',leaf),'invalid_mesh','objects[0].geometry.positions[0]')
                assert not leaf.exists()
                dest=work/'refused.rig.scene.json'
                controls[tag+'_legacy_pack_import']=refused(run(binary,'import-external-rig',
                     '--asset',glb,'--out',dest),'invalid_mesh','objects[0].geometry.positions[0]')
                assert not dest.exists()
        else:
            code,path={
                'unused': ('invalid_mesh','objects[0].geometry.positions[5]'),
                'zero-normal': ('invalid_skeletal_glb','mesh attributes'),
                'late-degenerate': ('invalid_mesh','objects[0].geometry.indices[0]'),
            }[mode]
            controls[mode]=refused(canonical_apng(engine,glb,leaf,'Authored turn'),code,path)
            assert not leaf.exists()
        assert sha(glb.read_bytes())==digest
    return controls


def rina(issued, engine, source, work):
    import numpy as np
    from PIL import Image
    from verify_external_rig_apng import apng
    from verify_external_rig_direct import Oracle, authored_scene, topology, write_native
    assert sha(source.read_bytes())==RINA_SHA
    model=Oracle(source)
    leaf=work/'old failed Walk.png'
    bad=refused(canonical_apng(issued,source,leaf,'Walk',24,320,240),
                 'invalid_mesh','objects[8].geometry.positions[12]')
    assert not leaf.exists()
    oldrun=work/'old Run.png'
    oldrun_reply=good(canonical_apng(issued,source,oldrun,'Run',24,320,240))
    assert sha(oldrun.read_bytes())==R124_RUN_SHA
    reference=work/'pose_oracles'
    reference.mkdir()
    outcomes={}
    cases=[]
    for name in ('Walk','Run'):
        outfile=work/(name+'.png')
        got=good(canonical_apng(engine,source,outfile,name,24,320,240))
        assert got['joints']==163 and got['primitives']==29 and got['animation']==name
        assert got['scope']=='external_rig_direct_apng' and got['work']['source_reads']==1
        assert got['work']['base64_decodes']==0 and got['work']['source_bytes']==len(model.raw)
        assert got['mesh_root_order']==model.root_order and got['material_order']==model.material_order
        assert got['double_sided_primitives']==29
        keys,_=model.clips[name]
        grid=[float(keys[0])+i/24 for i in range(64) if float(keys[0])+i/24<=float(keys[-1])]
        assert got['times_seconds']==grid and len(grid)==got['frames']==(29 if name=='Walk' else 19)
        intervals=[]
        for t in grid:
            i=bisect_left(keys,t)
            intervals.append([i,i] if keys[i]==t else [i-1,i])
        assert got['intervals']==intervals
        all_frames=apng(outfile,320,240,24)
        assert len(set(all_frames))==len(grid)
        if name=='Run':
            assert outfile.read_bytes()==oldrun.read_bytes()
            assert {k:v for k,v in got.items() if k!='out'}=={k:v for k,v in oldrun_reply.items() if k!='out'}
        selected_times = [0.,.25,10./24] if name=='Walk' else [0.,.18515625596046448,.555468738079071]
        with Image.open(outfile) as im:
            for i,(time, palette) in enumerate(zip(selected_times,model.matrices(name,selected_times),strict=True)):
                observed=[]
                for ordinal,(label,p,n,f,c) in enumerate(model.pose(palette)):
                    area,missing_energy,cross2,_=topology(p,f)
                    assert not len(area) and len(np.unique(f))==len(p)
                    assert np.isfinite(n).all() and np.max(np.abs(np.sum(n*n,axis=1)-1.))<1e-4
                    if len(missing_energy):
                        observed.append(dict(part=ordinal,label=label,rows=missing_energy.tolist(),
                                             min_triangle_cross_squared=cross2))
                if time==0.:
                    assert not observed
                else:
                    assert len(observed)==1 and observed[0]['part']==8
                    assert observed[0]['label']=='Tailoring.WrapBelt' and observed[0]['rows']==[12]
                path=reference/(name+f'-{i}.scene.json')
                write_native(authored_scene(model,palette,got['camera'],got['light']),path)
                row=dict(clip=name,time=time,scene=path.name,verified_face_sum_only=observed)
                if time in grid:
                    frame=grid.index(time)
                    im.seek(frame)
                    data=im.tobytes()
                    assert sha(data)==all_frames[frame]
                    pixel_path=reference/(name+f'-{i}.rgb')
                    pixel_path.write_bytes(data)
                    row['decoded_apng_frame']=pixel_path.name
                cases.append(row)
        outcomes[name]=dict(receipt=got,apng_sha256=sha(outfile.read_bytes()),frame_rgb_sha256=all_frames)
    (reference/'cases.json').write_text(json.dumps(cases,indent=2)+'\n')
    assert sha(source.read_bytes())==RINA_SHA
    return dict(source_sha256=RINA_SHA, old_walk_refusal=bad, clips=outcomes,
                independent_pose_rows=cases, old_run_byte_and_receipt_exact=True)


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--issued',type=Path,required=True,help='pinned R124 Release')
    ap.add_argument('--engine',type=Path,required=True)
    ap.add_argument('--work',type=Path,required=True,help='new output directory')
    ap.add_argument('--rina',type=Path,help='unchanged external Rina archive (optional)')
    a=ap.parse_args()
    digest=sha(a.issued.read_bytes())
    assert digest==R124_SHA
    a.work.mkdir(parents=True,exist_ok=False)
    result=dict(issued_sha256=digest, current_sha256=sha(a.engine.read_bytes()))
    result['independent_small']=small(a.issued.resolve(),a.engine.resolve(),a.work)
    if a.rina:
        result['rina']=rina(a.issued.resolve(),a.engine.resolve(),a.rina.resolve(),a.work)
    (a.work/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
