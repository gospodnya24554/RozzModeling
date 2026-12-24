#!/usr/bin/env python3
"""Independent two-clip ribbon/fin GLB and normal/position oracle."""
import argparse
import base64
from copy import deepcopy
from fractions import Fraction as F
import json
from pathlib import Path
import struct

from verify_external_rig_apng import apng
from verify_external_rig_materials import (CAMERA, CLIP as SWEEP, FIN, FIN_I, FIN_NORMAL, FIN_P, LIGHT, fields, independent_scene, source)
from verify_external_rig_stride import contents, layouts
from verify_external_skin_pose import Builder, add, compose, cross, dot, good, negate, refused, run, sha, times, write_glb
from verify_weighted_skin_pose import AUTHORED_NORMAL, BIND_TURN, CHILD_T, INDICES, MATERIAL as RIBBON, POSITIONS, ROOT_T, TIMES, WEIGHT_ROOT, f32, unit

REACH='Side Reach'
REACH_TIMES=(.25,.5,1.)
REACH_ROOT=((-0.125,.1875,0.),(-.375,.5,.125),(-.0625,.625,.375))
REACH_CHILD=((.5,-.25,.25),(.625,-.125,.375),(.75,-.5,-.125))
REACH_ROT=((0.,0.,0.,1.),(.5,-.5,.5,.5),(.5,-.5,-.5,.5))
WIDTH,HEIGHT,FPS=195,153,8


def named_clip(build):
    timeline=build.rows([(v,) for v in REACH_TIMES],'SCALAR',bounds=True)
    q=[compose(v,BIND_TURN) for v in REACH_ROT]
    tracks=((1,'translation',REACH_ROOT),(2,'translation',REACH_CHILD),(2,'rotation',q))
    return {'name':REACH,
            'samplers':[{'input':timeline,'output':build.rows(rows,'VEC4' if kind=='rotation' else 'VEC3'),'interpolation':'LINEAR'}
                        for _,kind,rows in tracks],
            'channels':[{'sampler':i,'target':{'node':node,'path':kind}} for i,(node,kind,_) in enumerate(tracks)]}


def closed_subset(path, doc, bin, clips):
    """Independent local GLB author: retain only selected clips and live resources."""
    doc=deepcopy(doc); doc['animations']=[doc['animations'][n] for n in clips]
    mesh=doc['meshes'][0]['primitives']; skin=doc['skins'][0]
    consumers={skin['inverseBindMatrices']}
    for p in mesh:
        consumers.add(p['indices']); consumers.update(p['attributes'].values())
    for clip in doc['animations']:
        for sampler in clip['samplers']:
            consumers.update((sampler['input'],sampler['output']))
    access={old:new for new,old in enumerate(sorted(consumers))}
    selected=[doc['accessors'][i] for i in access]
    build=Builder(); mapped={}
    for a in selected:
        old=a['bufferView']
        if old not in mapped:
            v=doc['bufferViews'][old]; start=v.get('byteOffset',0)
            view=build.store(bin[start:start+v['byteLength']],v.get('target'))
            if 'byteStride' in v: build.views[view]['byteStride']=v['byteStride']
            mapped[old]=view
        a['bufferView']=mapped[old]
    for p in mesh:
        p['indices']=access[p['indices']]; p['attributes']={k:access[v] for k,v in p['attributes'].items()}
    skin['inverseBindMatrices']=access[skin['inverseBindMatrices']]
    for clip in doc['animations']:
        for s in clip['samplers']:
            s['input']=access[s['input']]; s['output']=access[s['output']]
    build.accessors=selected
    build.write(doc,path)


def fixture(root):
    root.mkdir(exist_ok=True,parents=True)
    raw=root/'individual-pieces.glb'; source(raw)
    layout=root/'one-rig-records.glb'; layouts(raw,layout,stride_groups=(0,1))
    doc,bin=contents(layout)
    builder=Builder(); builder.binary.extend(bin)
    builder.views=doc['bufferViews']; builder.accessors=doc['accessors']
    doc['animations'].append(named_clip(builder))
    both=root/'sweep-and-reach.glb'; builder.write(doc,both)
    first=root/'sweep-only.glb'; second=root/'reach-only.glb'
    closed_subset(first,doc,builder.binary,(0,)); closed_subset(second,doc,builder.binary,(1,))
    return both, first, second


def rational_rotation(q,v):
    # Quaternion may not be normalized: all ratios here are exact rational
    # values; no implementation quaternion/slerp machinery is shared.
    q=tuple(map(F,q)); axis=q[:3]; k=F(2)/dot(q,q)
    first=cross(axis,v)
    return add(v,times(add(times(first,q[3]),cross(axis,first)),k))


def reach_expected(time):
    if time in REACH_TIMES:
        i=REACH_TIMES.index(time)
        rt=tuple(map(F,REACH_ROOT[i])); ct=tuple(map(F,REACH_CHILD[i])); q=REACH_ROT[i]
    else:
        assert time==.75
        rt=times(tuple(F(a)+F(b) for a,b in zip(REACH_ROOT[1],REACH_ROOT[2],strict=True)),F(1,2))
        ct=times(tuple(F(a)+F(b) for a,b in zip(REACH_CHILD[1],REACH_CHILD[2],strict=True)),F(1,2))
        # Equal-time midpoint of the two short-arc quaternions is the
        # direction of their sum, [1,-1,0,1], which yields an exact rational matrix.
        q=(1,-1,0,1)
    root=tuple(map(F,ROOT_T[0])); child=add(root,tuple(map(F,CHILD_T[0])))
    world_child=add(rt,ct)
    def rot(p): return rational_rotation(q,p)
    def posed(p,n,w):
        p=tuple(map(F,p)); n=tuple(map(F,n)); w=F(w)
        pa=add(rt,add(p,negate(root))); pb=add(world_child,rot(add(p,negate(child))))
        blended=add(times(pa,w),times(pb,1-w))
        weighted=add(times(n,w),times(rot(n),1-w))
        return tuple(f32(float(v)) for v in blended),tuple(map(f32,unit(tuple(map(float,weighted)))))
    objects=[]
    for name,p,n,idx,mat,weights in [('ribbon',POSITIONS,AUTHORED_NORMAL,INDICES,RIBBON,WEIGHT_ROOT),
                                        ('fin',FIN_P,FIN_NORMAL,FIN_I,FIN,[0]*4)]:
        rows=[posed(row,n,w) for row,w in zip(p,weights,strict=True)]
        positions,normals=map(list,zip(*rows,strict=True))
        objects.append(dict(id=name,position=[0,0,0],geometry=dict(kind='mesh',positions=positions,normals=normals,indices=idx),
                            material=dict(base_color=mat['baseColorFactor'][:3],roughness=mat['roughnessFactor'],metallic=mat['metallicFactor'])))
    return dict(version=1,camera=CAMERA,light=LIGHT,objects=objects)


def import_rig(engine, asset, out):
    return run(engine,'import-external-rig','--asset',asset,'--out',out)


def sample(engine,path,flag,value,out,*clip):
    return run(engine,'sample-external-rig','--scene',path,flag,value,'--out',out,*clip)


def play(engine,path,out,*clip):
    return run(engine,'play-external-rig','--scene',path,'--fps',FPS,'--width',WIDTH,'--height',HEIGHT,'--out',out,*clip)


def compare(actual,expected):
    a=[fields(o) for o in actual['objects']]; b=[fields(o) for o in expected['objects']]
    assert a==b,[(x,y) for x,y in zip(a,b,strict=True) if x!=y]


def frozen(issued,root):
    both,first,second=fixture(root)
    denied=root/'never.rig.scene.json'
    err=refused(import_rig(issued,both,denied),'invalid_skeletal_glb','JSON')
    assert not denied.exists()
    result={'frozen_sha256':sha(issued.read_bytes()),'source':{'bytes':both.stat().st_size,'sha256':sha(both.read_bytes())},'actual_rejection':err,'controls':[]}
    setups=(('sweep',first,SWEEP,TIMES,independent_scene,.625),('reach',second,REACH,REACH_TIMES,reach_expected,.75))
    for label,asset,name,key_times,expected,interior in setups:
        project=root/f'{label}.rig.scene.json'
        receipt=good(import_rig(issued,asset,project)); assert receipt['animation']==name
        phases=[]
        for i in range(len(key_times)):
            path=root/f'{label}-key-{i}.scene.json'
            reply=good(sample(issued,project,'--key',i,path))
            compare(json.loads(path.read_bytes()),expected(key_times[i]))
            phases.append((reply['time_seconds'],sha(path.read_bytes())))
        path=root/f'{label}-middle.scene.json'; reply=good(sample(issued,project,'--time',interior,path))
        compare(json.loads(path.read_bytes()),expected(interior)); phases.append((reply['time_seconds'],sha(path.read_bytes())))
        ap=root/f'{label}.png'; clip_report=good(play(issued,project,ap)); rgb=apng(ap,WIDTH,HEIGHT,FPS)
        assert len(set(rgb))==len(rgb)
        result['controls'].append(dict(name=name,positions_normals_indices=phases,apng=dict(frames=clip_report['frames'],times_seconds=clip_report['times_seconds'],rgb=rgb,sha256=sha(ap.read_bytes()))))
    assert result['controls'][0]['apng']['rgb']!=result['controls'][1]['apng']['rgb']
    return result


def summaries():
    return [dict(name=name,keys=len(keys),start_seconds=keys[0],end_seconds=keys[-1])
            for name,keys in ((SWEEP,TIMES),(REACH,REACH_TIMES))]


def envelope(raw):
    doc={'version':1,'kind':'external_rig','glb_base64':base64.b64encode(raw).decode()}
    return json.dumps(doc,separators=(',',':')).encode()+b'\n'


def same_receipt(a,b,*ignore):
    return {k:v for k,v in a.items() if k not in ignore}=={k:v for k,v in b.items() if k not in ignore}


def positives(issued,engine,room,root,baseline):
    room.mkdir(exist_ok=True,parents=True)
    source, sweep, reach=fixture(room)
    raw=source.read_bytes()
    native=room/'both.rig.scene.json'; reply=good(import_rig(engine,source,native))
    assert reply['clips']==summaries() and 'animation' not in reply and 'keys' not in reply
    assert reply['embedded_bytes']==len(raw) and native.read_bytes()==envelope(raw)
    assert (reply['joints'],reply['vertices'],reply['triangles'],reply['material_order'])==(2,14,10,[1,0])
    relocated=room/'reopened elsewhere'; relocated.mkdir()
    saved=relocated/native.name; native.rename(saved); source.unlink()
    output=relocated/'embedded original.glb'
    extraction=good(run(engine,'export-external-rig','--scene',saved,'--out',output))
    assert output.read_bytes()==raw and extraction['clips']==summaries()
    assert 'animation' not in extraction and 'keys' not in extraction
    answers=[]
    setups=(('sweep',sweep,SWEEP,TIMES,independent_scene,.625),('reach',reach,REACH,REACH_TIMES,reach_expected,.75))
    for (label,single,name,keys,expect,interior),control in zip(setups,baseline['controls'],strict=True):
        phases=[]
        for flag,value,time,old_leaf in [('--key',i,t,f'{label}-key-{i}.scene.json') for i,t in enumerate(keys)]+[('--time',interior,interior,f'{label}-middle.scene.json')]:
            out=relocated/old_leaf; row=good(sample(engine,saved,flag,value,out,'--clip',name))
            assert row['clips']==summaries() and row['animation']==name and row['keys']==len(keys) and row['time_seconds']==time
            assert out.read_bytes()==(root/old_leaf).read_bytes()
            compare(json.loads(out.read_bytes()),expect(time))
            phases.append((time,sha(out.read_bytes()),row['interval']))
        ap=relocated/f'{label}.png'; playback=good(play(engine,saved,ap,'--clip',name))
        assert playback['clips']==summaries() and playback['animation']==name and playback['keys']==len(keys)
        assert playback['times_seconds']==control['apng']['times_seconds']
        rgb=apng(ap,WIDTH,HEIGHT,FPS); assert rgb==control['apng']['rgb']
        assert ap.read_bytes()==(root/f'{label}.png').read_bytes()
        work=playback['work']; assert (work['profile_parses'],work['timeline_rows_validated'],work['track_rows_validated'],work['vertex_rows_validated'],work['renderers'])==(1,6,18,14,1)
        answers.append(dict(name=name,phases=phases,apng_sha256=sha(ap.read_bytes()),rgb=rgb,work=work))

        # Singletons continue to use their implicit clip, with exact native
        # bytes, APNG bytes and prior report fields; explicit exact selection
        # is harmless but not necessary.
        old_import=room/f'{label}-old.rig.scene.json'; new_import=room/f'{label}-new.rig.scene.json'
        old_reply=good(import_rig(issued,single,old_import)); new_reply=good(import_rig(engine,single,new_import))
        assert old_import.read_bytes()==new_import.read_bytes() and same_receipt(old_reply,new_reply,'out')
        orig=room/f'{label}-legacy.png'; fresh=room/f'{label}-current.png'
        p1=good(play(issued,old_import,orig)); p2=good(play(engine,new_import,fresh))
        assert orig.read_bytes()==fresh.read_bytes() and same_receipt(p1,p2,'out')
        old_pose=room/f'{label}-old.scene.json'; new_pose=room/f'{label}-new.scene.json'; exact=room/f'{label}-explicit.scene.json'
        a=good(sample(issued,old_import,'--time',interior,old_pose))
        b=good(sample(engine,new_import,'--time',interior,new_pose))
        c=good(sample(engine,new_import,'--time',interior,exact,'--clip',name))
        assert old_pose.read_bytes()==new_pose.read_bytes()==exact.read_bytes() and same_receipt(a,b,'out') and same_receipt(b,c,'out')

    # The source array order is metadata order, not a way to choose the
    # default or select a different track. An exact name wins even reversed.
    d,bin=contents(output); reverse=room/'reversed.glb'; closed_subset(reverse,d,bin,(1,0))
    reverse_native=room/'reversed.rig.scene.json'; rr=good(import_rig(engine,reverse,reverse_native))
    assert rr['clips']==summaries()[::-1]
    reverse_pose=room/'reversed-sweep.scene.json'; good(sample(engine,reverse_native,'--time',.625,reverse_pose,'--clip',SWEEP))
    assert reverse_pose.read_bytes()==(root/'sweep-middle.scene.json').read_bytes()
    return dict(package_bytes=saved.stat().st_size,exact_extraction_bytes=output.stat().st_size,
                exact_extraction_sha256=sha(output.read_bytes()),clip_order=reply['clips'],clips=answers),saved,output


def closed_guard(issued,engine,room,archive,asset):
    room.mkdir(exist_ok=True,parents=True); r=[]
    pose=room/'never.scene.json'; anim=room/'never.png'; dest=room/'never.rig.scene.json'
    for flags,code in [((),'external_rig_clip'),(('--clip','side reach'),'external_rig_clip'),
                       (('--clip','Side Reach '),'external_rig_clip'),(('--clip','    '),'usage'),
                       (('--clip',REACH,'--clip',SWEEP),'usage')]:
        r.append(refused(sample(engine,archive,'--key',1,pose,*flags),code,'--clip'))
        refused(play(engine,archive,anim,*flags),code,'--clip')
        assert not pose.exists() and not anim.exists()
    refused(sample(engine,archive,'--time',.125,pose,'--clip',REACH),'skeletal_snapshot_time','--time')
    refused(sample(engine,archive,'--key',3,pose,'--clip',REACH),'skeletal_snapshot_key','--key')
    assert not pose.exists()

    def clip(d,i=1): return d['animations'][i]
    def tr(d,j): return d['accessors'][clip(d)['samplers'][j]['output']]
    def position(d,a,row,elem):
        v=d['bufferViews'][a['bufferView']]
        return v.get('byteOffset',0)+a.get('byteOffset',0)+row*v.get('byteStride',elem)
    def late_nan(d,b):
        off=position(d,tr(d,1),2,12); struct.pack_into('<f',b,off,float('nan'))
    def collapsed_second_first(d,b):
        # Same external skin, but at the first key of clip 2 its authored
        # child image is a half-turn relative to bind. Equal-weight +X normal
        # is cancelled there, while the first clip still has a valid pose.
        off=position(d,tr(d,2),0,16); struct.pack_into('<4f',b,off,0.,0.,0.,1.)
        attrs=d['meshes'][0]['primitives'][0]['attributes']
        for role,fmt,values,s in [('NORMAL','<3f',(1.,0.,0.),12),('WEIGHTS_0','<4f',(.5,0.,.5,0.),16)]:
            off=position(d,d['accessors'][attrs[role]],4,s); struct.pack_into(fmt,b,off,*values)
    def same_timeline(d,b):
        first=clip(d,0)['samplers'][0]['input']
        for s in clip(d)['samplers']: s['input']=first
    def over_keys(d,b):
        for c in d['animations']: d['accessors'][c['samplers'][0]['input']]['count']=129
    def over_tracks(d,b):
        for c in d['animations']:
            c['samplers']=[c['samplers'][0]]*65
            c['channels']=[c['channels'][0]]*65
    BAD='invalid_skeletal_glb'
    cases=[('duplicate-name',lambda d,b:clip(d).update(name=SWEEP),BAD,'animations.name'),
           ('blank-name',lambda d,b:clip(d).update(name=' '),BAD,'animations.name'),
           ('missing-name',lambda d,b:clip(d).pop('name'),BAD,'JSON'),
           ('too-many-clips',lambda d,b:d['animations'].append(clip(d)),BAD,'JSON'),
           ('shared-timeline',same_timeline,BAD,'animations.time'),
           ('bad-late-key',late_nan,BAD,'animations.translation'),
           ('second-first-pose',collapsed_second_first,BAD,'NORMAL'),
           ('aggregate-keys',over_keys,'external_rig_budget','animations'),
           ('aggregate-tracks',over_tracks,'external_rig_budget','animations'),
           ('above-joint-cap',lambda d,b:d['skins'][0]['joints'].extend(range(3,66)),BAD,'JSON')]
    errors={}; kept=room/'keep.rig.scene.json'; sentinel=b'preexisting-owner-bytes\n'; kept.write_bytes(sentinel)
    for name,mutate,code,path in cases:
        doc,bin=contents(asset); bin=bytearray(bin); mutate(doc,bin)
        invalid=room/f'{name}.glb'; write_glb(invalid,doc,bin)
        prior=invalid.read_bytes(); errors[name]=refused(import_rig(engine,invalid,dest),code,path)
        assert not dest.exists() and invalid.read_bytes()==prior
        refused(import_rig(engine,invalid,kept),'output_conflict','--out'); assert kept.read_bytes()==sentinel
        if name in ('second-first-pose','bad-late-key'):
            tampered=room/f'{name}.rig.scene.json'; tampered.write_bytes(envelope(prior))
            none=room/'never-extracted.glb'
            refused(run(engine,'export-external-rig','--scene',tampered,'--out',none),code,path)
            assert not none.exists() and tampered.read_bytes()==envelope(prior)
            if name=='bad-late-key':
                refused(sample(engine,tampered,'--key',0,pose,'--clip',SWEEP),code,path)
                refused(play(engine,tampered,anim,'--clip',SWEEP),code,path)
                assert not pose.exists() and not anim.exists()
            else:
                valid_clip=room/'valid-first-after-mutation.glb'
                bad_clip=room/'invalid-first-after-mutation.glb'
                closed_subset(valid_clip,doc,bin,(0,)); closed_subset(bad_clip,doc,bin,(1,))
                good(import_rig(issued,valid_clip,room/'positive-first-after-mutation.rig.scene.json'))
                refused(import_rig(issued,bad_clip,dest),code,path)
                assert not dest.exists()
    large=room/'physical-too-large.glb'
    with large.open('wb') as out: out.truncate(1024*1024+1)
    errors['above-physical-cap']=refused(import_rig(engine,large,dest),'input_too_large','--asset')
    assert not dest.exists()

    # The original direct skeletal import remains static and one clip only.
    # Use its actual dedicated single-primitive layout, not a R118 strided
    # or R117 material shape which would independently be out of its profile.
    dedicated=room/'legacy-dedicated.glb'; source(dedicated,'ribbon')
    old_native=room/'legacy-issued.scene.json'; new_native=room/'legacy-candidate.scene.json'
    def direct(bin,src,out):
        return run(bin,'import-skeletal-snapshot','--asset',src,'--key',1,'--blend-two-weights','--out',out)
    a=good(direct(issued,dedicated,old_native)); b=good(direct(engine,dedicated,new_native))
    assert old_native.read_bytes()==new_native.read_bytes() and same_receipt(a,b,'out')
    d,bin=contents(dedicated)
    build=Builder(); build.binary.extend(bin); build.views=d['bufferViews']; build.accessors=d['accessors']
    d['animations'].append(named_clip(build))
    two=room/'legacy-refuses-two.glb'; build.write(d,two)
    a=refused(direct(issued,two,pose),BAD,'JSON'); b=refused(direct(engine,two,pose),BAD,'JSON')
    assert a==b and not pose.exists()
    return {'selectors':r,'closed_profile':errors,'direct_legacy':{'positive_sha256':sha(old_native.read_bytes()),'two_clip_refusal':a}}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--issued',type=Path,required=True); p.add_argument('--work',type=Path,required=True)
    p.add_argument('--engine',type=Path,help='candidate engine; omit for the frozen reference only')
    a=p.parse_args(); issued=a.issued.resolve(); root=a.work.resolve(); baseline=frozen(issued,root/'frozen')
    result={'frozen':baseline}
    if a.engine:
        engine=a.engine.resolve()
        positive,archive,asset=positives(issued,engine,root/'green',root/'frozen',baseline)
        result.update(engine_sha256=sha(engine.read_bytes()),paired=positive,refusals=closed_guard(issued,engine,root/'negative',archive,asset))
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
