#!/usr/bin/env python3
"""Independent four-joint external skin and rational transform normal oracle."""
import argparse
import base64
from copy import deepcopy
from fractions import Fraction as F
import json
import math
import os
from pathlib import Path
import struct
import subprocess

from reference_scene_png import inspect_png
from verify_external_rig_apng import apng
from verify_external_rig_clips import rational_rotation
from verify_external_rig_materials import CAMERA, LIGHT, fields
from verify_external_rig_sidedness import audit_bo
from verify_external_rig_stride import contents
from verify_external_skin_pose import Builder, add, cross, dot, good, negate, refused, run, sha, times, write_glb
from verify_weighted_skin_pose import f32, unit

CLIP='Four hinge panels'; START=.25; TIMES=(.25,.75,1.25); FRAMES=(.25,.5,.75,1.,1.25); FPS=4
W,H=195,153
JOINTS=[3,1,4,2]
ROOT=(.125,-.125,.125)
BIND={1:ROOT,2:(.5,-.25,.125),3:(-.375,.375,-.25),4:(.25,.625,.375)}
ROOT_T=tuple(add(p,(.03125,-.046875,.0703125)) for p in (ROOT,(.375,-.25,.25),(-.125,.125,.375)))
I=(0.,0.,0.,1.)
ROTS={1:(I,I,I),2:(I,(.5,.5,.5,.5),(0.,0.,1.,0.)),
      3:(I,(.5,.5,-.5,.5),(.5,.5,.5,.5)),4:(I,(.5,-.5,.5,.5),(0.,-1.,0.,0.))}
WEIGHTS=(((1,1.),),((3,.25),(1,.75)),((2,.25),(1,.625),(4,.125)),((1,.4375),(2,.125),(3,.1875),(4,.25)))
NARROW=WEIGHTS[:2]+(((2,.25),(1,.75)),((4,.375),(1,.625)))
QUAD=((-0.375,-.375),(.375,-.375),(.3125,.375),(-.3125,.4375))
ANCHORS=((-1.625,-.25,.375),(-.625,.5,.25),(.5,-.375,.5),(1.5,.375,.125))
POSITIONS=[(x+u,y+v,z) for x,y,z in ANCHORS for u,v in QUAD]
NORMAL=[tuple(map(f32,v)) for v in [(0.,.6,.8),(.6,0.,.8),(0.,-.6,.8),(-.6,0.,.8)]]*4
INDICES=[i+k for k in (0,4,8,12) for i in [0,1,2,0,2,3]]
PBR={'baseColorFactor':[.6875,.4375,.21875,1.], 'roughnessFactor':.625,'metallicFactor':.125}
OPT='--blend-four-weights'


def row_weights(row, wide=True):
    sequence=(WEIGHTS if wide else NARROW)[row//4]
    # Keep authored lane order genuinely relevant: all four possible active
    # counts occur; a zero may precede, separate or follow live lanes.
    assignment=[(row+i)%4 for i in range(len(sequence))]
    joint=[0]*4; weight=[0.]*4
    for k,(bone,value) in zip(assignment,sequence,strict=True):
        joint[k]=JOINTS.index(bone); weight[k]=value
    return tuple(joint),tuple(weight)


def make(path, *, wide=True):
    b=Builder(); joints,weights=zip(*(row_weights(i,wide) for i in range(len(POSITIONS))),strict=True)
    attrs={'POSITION':b.rows(POSITIONS,'VEC3',target=34962,bounds=True),'NORMAL':b.rows(NORMAL,'VEC3',target=34962),
           'JOINTS_0':b.rows(joints,'VEC4',5123,34962),'WEIGHTS_0':b.rows(weights,'VEC4',target=34962)}
    ix=b.rows([(v,) for v in INDICES],'SCALAR',5123,34963)
    ident=(1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.,0.)
    ibm=b.rows([ident+(negate(BIND[j]) if j==1 else negate(add(ROOT,BIND[j])))+(1.,) for j in JOINTS],'MAT4')
    t=b.rows([(v,) for v in TIMES],'SCALAR',bounds=True)
    tracks=((1,'translation',ROOT_T),*((i,'rotation',ROTS[i]) for i in (2,3,4)))
    clip={'name':CLIP,'samplers':[{'input':t,'output':b.rows(payload,'VEC4' if r=='rotation' else 'VEC3'),'interpolation':'LINEAR'}
                                 for _,r,payload in tracks],
          'channels':[{'sampler':i,'target':{'node':n,'path':r}} for i,(n,r,_) in enumerate(tracks)]}
    graph={'asset':{'version':'2.0','generator':'Independent four-joint exterior panel authoring oracle'},'scene':0,
           'scenes':[{'nodes':[0,1]}],
           'nodes':[{'mesh':0,'skin':0,'name':'Articulated panels'},
                    {'children':[2,3,4],'translation':ROOT,'name':'Roof root'},
                    *({'translation':BIND[i],'name':f'wing pivot {i}'} for i in (2,3,4))],
           'meshes':[{'primitives':[{'attributes':attrs,'indices':ix,'material':0,'mode':4}]}],
           'materials':[{'pbrMetallicRoughness':deepcopy(PBR),'alphaMode':'OPAQUE'}],
           'skins':[{'skeleton':1,'joints':JOINTS,'inverseBindMatrices':ibm}], 'animations':[clip]}
    b.write(graph,path)


def phase(t):
    if t in TIMES:
        k=TIMES.index(t)
        return tuple(map(F,ROOT_T[k])), {j:tuple(map(F,a[k])) for j,a in ROTS.items()}
    assert t in (.5,1.)
    lo=(.5,1.).index(t); hi=lo+1
    root=times(add(tuple(map(F,ROOT_T[lo])),tuple(map(F,ROOT_T[hi]))),F(1,2))
    q={}
    # Exactly half-way between unit endpoints, slerp is the direction of
    # their signed sum. No production quaternion/inverse/weight code reused.
    for j,a in ROTS.items():
        b,c=map(lambda z:tuple(map(F,z)),(a[lo],a[hi]))
        q[j]=add(b,c if dot(b,c)>=0 else negate(c))
    return root,q


def analytic(t,wide=True,overrides=None):
    root,q=phase(t); p_out=[]; n_out=[]
    def posed(b,p,n):
        base=tuple(map(F,BIND[b]))
        if b==1:
            return add(root,add(p,negate(base))),n
        child_bind=add(tuple(map(F,ROOT)),base)
        return (add(add(root,base),rational_rotation(q[b],add(p,negate(child_bind)))),rational_rotation(q[b],n))
    for i,(p,n) in enumerate(zip(POSITIONS,NORMAL,strict=True)):
        p=tuple(map(F,p)); n=tuple(map(F,n)); j,w=(overrides or {}).get(i,row_weights(i,wide))
        accum_p=(F(0),)*3; accum_n=(F(0),)*3; total=F(0)
        for slot,weight in zip(j,w,strict=True):
            if not weight:continue
            point,normal=posed(JOINTS[slot],p,n); weight=F(weight)
            accum_p=add(accum_p,times(point,weight)); accum_n=add(accum_n,times(normal,weight)); total+=weight
        p_out.append(tuple(f32(float(v/total)) for v in accum_p))
        n_out.append(tuple(map(f32,unit(tuple(map(float,accum_n))))))
    material=dict(base_color=PBR['baseColorFactor'][:3],roughness=PBR['roughnessFactor'],metallic=PBR['metallicFactor'])
    return dict(version=1,camera=CAMERA,light=LIGHT,objects=[dict(id='oracle',position=[0,0,0],material=material,
                geometry=dict(kind='mesh',positions=p_out,normals=n_out,indices=INDICES))])


def package(exe,asset,out,*flags):return run(exe,'import-external-rig','--asset',asset,'--out',out,*flags)


def sample(exe,path,flag,value,out):return run(exe,'sample-external-rig','--scene',path,flag,value,'--out',out)


def play(exe,path,out):return run(exe,'play-external-rig','--scene',path,'--fps',FPS,'--width',W,'--height',H,'--out',out)


def frozen(issued,room,bo=None):
    room.mkdir(exist_ok=True,parents=True)
    art,control=room/'four-active.glb',room/'legacy-one-two.glb'
    make(art); make(control,wide=False)
    blocked=room/'refused.rig.scene.json'
    why=refused(package(issued,art,blocked),'unsupported_skeletal_snapshot','WEIGHTS_0')
    assert not blocked.exists()
    r=room/'control.rig.scene.json'; yes=good(package(issued,control,r))
    frames=[]
    for t in FRAMES:
        out=room/f'legacy-{t}.scene.json'
        flag,v=('--key',TIMES.index(t)) if t in TIMES else ('--time',t)
        good(sample(issued,r,flag,v,out))
        p=fields(json.loads(out.read_bytes())['objects'][0]); q=fields(analytic(t,wide=False)['objects'][0]); assert p==q,(t,p,q)
        frames.append((t,sha(out.read_bytes())))
    anim=room/'control.png'; clip=good(play(issued,r,anim)); rgb=apng(anim,W,H,FPS)
    assert clip['times_seconds']==list(FRAMES) and len(set(rgb))==len(rgb)
    result={'frozen_sha256':sha(issued.read_bytes()),'source':{'bytes':art.stat().st_size,'sha256':sha(art.read_bytes())},
            'frozen_red':why,'all_legacy_poses':frames,'legacy_apng':{'rgb':rgb,'sha256':sha(anim.read_bytes())},'legacy_report':yes}
    if bo: result['untouched_bo_holdout']=audit_bo(issued,bo,room)
    return result


def envelope(raw,wide=False):
    d={'version':2 if wide else 1,'kind':'external_rig'}
    if wide:d['weight_mode']='blend_four'
    d['glb_base64']=base64.b64encode(raw).decode()
    return json.dumps(d,separators=(',',':')).encode()+b'\n'


def same_receipt(x,y,*variable):
    return {k:v for k,v in x.items() if k not in variable}=={k:v for k,v in y.items() if k not in variable}


def render(engine,path,expected):
    native=path.with_suffix('.scene.json'); native.write_text(json.dumps(expected,separators=(',',':'))+'\n')
    good(run(engine,'render','--scene',native,'--backend','cpu','--width',W,'--height',H,'--out',path))
    return inspect_png(path,W,H)['pixel_sha256']


def exact(a,b):
    p=fields(a['objects'][0]); q=fields(b['objects'][0]); assert p==q,(p,q)


def positives(issued,engine,room,prior,baseline):
    room.mkdir(exist_ok=True,parents=True)
    src=room/'authored-wide.glb'; make(src); raw=src.read_bytes()
    narrow=room/'authored-narrow.glb'; make(narrow,wide=False)
    native=room/'wide.rig.scene.json'; denied=room/'never-infer.rig.scene.json'
    err=refused(package(engine,src,denied),'unsupported_skeletal_snapshot','WEIGHTS_0')
    assert err==baseline['frozen_red'] and not denied.exists()
    p=good(package(engine,src,native,OPT)); wide={'weight_mode':'blend_four','three_weight_vertices':4,'four_weight_vertices':4}
    for k,v in wide.items():assert p[k]==v
    assert native.read_bytes()==envelope(raw,wide=True) and p['blended_vertices']==12
    r=room/'moved and reopened'; r.mkdir(); moved=r/native.name; native.rename(moved); src.unlink()
    extracted=r/'exact original.glb'; reply=good(run(engine,'export-external-rig','--scene',moved,'--out',extracted))
    assert {k:reply.get(k) for k in wide}==wide and extracted.read_bytes()==raw
    anim=r/'selected.png'; played=good(play(engine,moved,anim)); observed=apng(anim,W,H,FPS)
    assert {k:played.get(k) for k in wide}==wide and played['times_seconds']==list(FRAMES)
    assert (played['work']['profile_parses'],played['work']['renderers'],played['work']['vertex_rows_validated'])==(1,1,16)
    phases=[]; expected_rgb=[]
    for i,t in enumerate(FRAMES):
        pose=r/f'actual-{t}.scene.json'
        flag,v=('--key',TIMES.index(t)) if t in TIMES else ('--time',t)
        receipt=good(sample(engine,moved,flag,v,pose)); saved=json.loads(pose.read_bytes())
        need=analytic(t); exact(saved,need)
        assert {k:receipt.get(k) for k in wide}==wide
        prev=json.loads((prior/f'legacy-{t}.scene.json').read_bytes())
        actual_fields=fields(saved['objects'][0]); old_fields=fields(prev['objects'][0])
        # When three/four lanes are enabled, the existing single/two
        # lanes must still be bit-exact, in the same actual mesh/vertex order.
        assert [x[:96] for x in actual_fields[:2]]==[x[:96] for x in old_fields[:2]]
        assert actual_fields[2:]==old_fields[2:]
        need['camera'],need['light']=played['camera'],played['light']
        expected_rgb.append(render(issued,r/f'rational-author-{i}.png',need))
        phases.append(dict(time=t,interval=receipt['interval'],native_sha256=sha(pose.read_bytes())))
    assert observed==expected_rgb and len(set(observed))==5 and observed!=baseline['legacy_apng']['rgb']

    # Opt-in without any real wide vertex is not an envelope upgrade nor a
    # rounding mode upgrade. Compare entire v1, sample and APNG files.
    n=room/'low-flag.rig.scene.json'; old=prior/'control.rig.scene.json'; usual=room/'low-default.rig.scene.json'
    f=good(package(engine,narrow,n,OPT)); default=good(package(engine,narrow,usual))
    assert n.read_bytes()==usual.read_bytes()==old.read_bytes()
    assert same_receipt(f,baseline['legacy_report'],'out') and same_receipt(f,default,'out')
    for t in FRAMES:
        next=room/f'legacy-preserved-{t}.scene.json'; found=good(sample(engine,n,'--time',t,next))
        assert 'weight_mode' not in found and next.read_bytes()==(prior/f'legacy-{t}.scene.json').read_bytes()
    next=room/'legacy-preserved.png'; good(play(engine,n,next))
    assert next.read_bytes()==(prior/'control.png').read_bytes()

    return dict(extraction_bytes=len(raw),extraction_sha256=sha(raw),package_bytes=moved.stat().st_size,
                wide_counts=wide,phases=phases,apng_rgb=observed,apng_sha256=sha(anim.read_bytes())),extracted,narrow


def location(d,role,row,bytes_per_row):
    primitive=d['meshes'][0]['primitives'][0]; a=d['accessors'][primitive['attributes'][role]]; v=d['bufferViews'][a['bufferView']]
    return v.get('byteOffset',0)+a.get('byteOffset',0)+row*v.get('byteStride',bytes_per_row)


def typed_guards(issued,engine,room,asset,narrow,bo):
    room.mkdir(exist_ok=True,parents=True); errors={}
    none=room/'no.rig.scene.json'; no_static=room/'no.scene.json'; no_anim=room/'no.png'; no_glb=room/'no.glb'
    held=room/'existing.rig.scene.json'; old=b'not owned by the importer'; held.write_bytes(old)
    UNSUP='unsupported_skeletal_snapshot'; INVALID='invalid_skeletal_glb'; ENVELOPE='invalid_external_rig'
    def j(d,b,row,lane,value):struct.pack_into('<H',b,location(d,'JOINTS_0',row,8)+lane*2,value)
    def w(d,b,row,lane,value):struct.pack_into('<f',b,location(d,'WEIGHTS_0',row,16)+lane*4,value)
    def cancel(d,b,key,three):
        # root (and joint 3 for the four-lane variant) contributes +X with
        # total mass .5; nodes 2 and 4 turn by pi and contribute -.5 * X.
        # Stored unit normal is finite and valid; the posed direction alone
        # is the problem. Keep the affected lane layout real, not a mock.
        row=8 if three else 12
        struct.pack_into('<3f',b,location(d,'NORMAL',row,12),1.,0.,0.)
        if three:
            for i,x in enumerate((.25,.5,.25,0.)): w(d,b,row,i,x)
        else:
            for i in range(4): w(d,b,row,i,.25)
            # Keep the separate triple panel nonsingular and away from
            # cancellation so the four-lane proof really reaches that row.
            for other in range(8,12):
                for lane,bone in enumerate(row_weights(other)[0]):
                    weight=row_weights(other)[1][lane]
                    w(d,b,other,lane,0. if weight==0. else .625 if bone==JOINTS.index(1) else .1875)
        for node in ((2,4) if three else (2,3,4)):
            animation=d['animations'][0]; channel,=[c for c in animation['channels'] if c['target']['node']==node]
            a=d['accessors'][animation['samplers'][channel['sampler']]['output']]; view=d['bufferViews'][a['bufferView']]
            off=view['byteOffset']+key*16
            struct.pack_into('<4f',b,off,*( (0.,0.,0.,1.) if node==3 else (0.,1.,0.,0.) ))
    def bad_normal(d,b):struct.pack_into('<f',b,location(d,'NORMAL',15,12),float('nan'))
    def bad_late_track(d,b):
        a=d['accessors'][d['animations'][0]['samplers'][0]['output']]; v=d['bufferViews'][a['bufferView']]
        struct.pack_into('<f',b,v['byteOffset']+24,float('nan'))
    cases=[
        ('duplicate-third-joint', lambda d,b:j(d,b,8,2,JOINTS.index(2)),UNSUP,'JOINTS_0'),
        ('duplicate-fourth-joint', lambda d,b:j(d,b,12,3,JOINTS.index(3)),UNSUP,'JOINTS_0'),
        ('out-of-range-active-slot', lambda d,b:j(d,b,15,3,99),INVALID,'JOINTS_0'),
        ('out-of-range-dormant-slot', lambda d,b:j(d,b,8,3,4),INVALID,'JOINTS_0'),
        ('sum-above-tolerance', lambda d,b:w(d,b,8,1,.625+2**-21),UNSUP,'WEIGHTS_0'),
        ('sum-below-tolerance', lambda d,b:w(d,b,8,1,.625-2**-21),UNSUP,'WEIGHTS_0'),
        ('late-nan-wide-weight', lambda d,b:w(d,b,15,0,float('nan')),UNSUP,'WEIGHTS_0'),
        ('late-negative-wide-weight', lambda d,b:w(d,b,15,0,-.125),UNSUP,'WEIGHTS_0'),
        ('late-infinite-wide-weight', lambda d,b:w(d,b,15,0,float('inf')),UNSUP,'WEIGHTS_0'),
        ('no-exact-single-unit', lambda d,b:w(d,b,0,0,1.-2**-24),UNSUP,'WEIGHTS_0'),
        ('late-bad-source-normal',bad_normal,INVALID,'mesh attributes'),
        ('late-bad-animation-row',bad_late_track,INVALID,'animations.translation'),
        ('first-three-cancels',lambda d,b:cancel(d,b,0,True),INVALID,'NORMAL'),
        ('first-four-cancels',lambda d,b:cancel(d,b,0,False),INVALID,'NORMAL'),
        ('aliased-position-as-color',lambda d,b:d['meshes'][0]['primitives'][0]['attributes'].update(COLOR_0=0),INVALID,'COLOR_0'),
        ('texture-not-in-profile',lambda d,b:d['materials'][0]['pbrMetallicRoughness'].update(baseColorTexture={'index':0}),INVALID,'JSON'),
        ('too-many-clips',lambda d,b:d['animations'].extend([d['animations'][0]]*2),INVALID,'JSON')]
    for tag,inject,code,path in cases:
        doc,original=contents(asset); bin=bytearray(original); inject(doc,bin)
        changed=room/(tag+'.glb'); write_glb(changed,doc,bin); before=changed.read_bytes()
        errors[tag]=refused(package(engine,changed,none,OPT),code,path)
        assert changed.read_bytes()==before and not none.exists()
        refused(package(engine,changed,held,OPT),'output_conflict','--out'); assert held.read_bytes()==old
        if tag in ('late-bad-animation-row','first-four-cancels'):
            fake=room/(tag+'.rig.scene.json'); fake.write_bytes(envelope(before,wide=True))
            refused(run(engine,'export-external-rig','--scene',fake,'--out',no_glb),code,path)
            refused(sample(engine,fake,'--key',0,no_static),code,path)
            if tag=='late-bad-animation-row': refused(play(engine,fake,no_anim),code,path)
            assert not any(a.exists() for a in (no_glb,no_anim,no_static))
    # Strictly within the near-one tolerance: don't simply drop the
    # last lane or mistake the numerator for the homogeneous position.
    doc,original=contents(asset); bin=bytearray(original); changed=.625+2**-22
    w(doc,bin,8,1,changed); near=room/'valid-mass.glb'; write_glb(near,doc,bin)
    pack=room/'valid-mass.rig.scene.json'; good(package(engine,near,pack,OPT))
    n=room/'valid-mass.scene.json'; good(sample(engine,pack,'--key',1,n))
    joint,weights=row_weights(8); weights=list(weights); weights[1]=changed
    exact(json.loads(n.read_bytes()),analytic(.75,overrides={8:(joint,weights)}))

    # Unrequested late pose is not a property of the package: two real
    # earlier views work, then a later APNG frame cancels and never links.
    doc,original=contents(asset); b=bytearray(original); cancel(doc,b,1,True)
    late=room/'late-cancel.glb'; write_glb(late,doc,b); valid_at_start=room/'later-cancel.rig.scene.json'
    good(package(engine,late,valid_at_start,OPT))
    for t in (.25,.5):good(sample(engine,valid_at_start,'--time',t,room/f'good-{t}.scene.json'))
    errors['exact-late-cancel']=refused(sample(engine,valid_at_start,'--key',1,no_static),INVALID,'NORMAL')
    errors['late-apng-no-publication']=refused(play(engine,valid_at_start,no_anim),INVALID,'NORMAL')
    assert not no_static.exists() and not no_anim.exists()
    same=room/'late-extracted.glb'; good(run(engine,'export-external-rig','--scene',valid_at_start,'--out',same))
    assert same.read_bytes()==late.read_bytes()

    # Distinct geometry-only failure: at 1.25, nodes 2 and 4 both reverse
    # the pane's X direction. Their combined .5 exactly cancels the root's
    # .5 along that axis. Use valid +Y authored normals here so a normal
    # cancellation does not hide the requested topology refusal.
    d,original=contents(asset); b=bytearray(original)
    for row in range(8,12):
        slots,weights=row_weights(row)
        for lane,(slot,val) in enumerate(zip(slots,weights,strict=True)):
            w(d,b,row,lane,0. if val==0. else .5 if slot==JOINTS.index(1) else .25)
        struct.pack_into('<3f',b,location(d,'NORMAL',row,12),0.,1.,0.)
    collapsed=room/'collapsed-last-triangle.glb'; write_glb(collapsed,d,b)
    collapse_pack=room/'collapsed-last-triangle.rig.scene.json'; good(package(engine,collapsed,collapse_pack,OPT))
    for t in FRAMES[:-1]:good(sample(engine,collapse_pack,'--time',t,room/f'before-collapse-{t}.scene.json'))
    errors['last-triangle-degenerate']=refused(sample(engine,collapse_pack,'--key',2,no_static),'invalid_mesh','objects[0].geometry.indices[12]')
    errors['last-triangle-apng-atomic']=refused(play(engine,collapse_pack,no_anim),'invalid_mesh','objects[0].geometry.indices[12]')
    assert not no_static.exists() and not no_anim.exists()
    for path in (no_static,no_anim): path.write_bytes(old)
    refused(sample(engine,collapse_pack,'--key',2,no_static),'output_conflict','--out')
    refused(play(engine,collapse_pack,no_anim),'output_conflict','--out')
    assert no_static.read_bytes()==old and no_anim.read_bytes()==old
    no_static.unlink(); no_anim.unlink()

    raw=asset.read_bytes()
    raw_wide=envelope(raw,wide=True); raw_old=envelope(raw)
    candidates={
        'v1-is-not-opt-in':(raw_old,UNSUP,'WEIGHTS_0'),
        'markerless-v2':(raw_old.replace(b'"version":1',b'"version":2'),ENVELOPE,'--scene'),
        'marker-in-v1':(raw_wide.replace(b'"version":2',b'"version":1'),ENVELOPE,'--scene'),
        'unknown-mode-v2':(raw_wide.replace(b'"blend_four"',b'"maybe_four"'),ENVELOPE,'--scene'),
        'null-mode-v2':(raw_wide.replace(b'"blend_four"',b'null'),ENVELOPE,'--scene'),
        'duplicate-mode-v2':(raw_wide.replace(b'"weight_mode":',b'"weight_mode":"blend_four","weight_mode":'),ENVELOPE,'--scene'),
        'v2-without-any-wide-vertex':(envelope(narrow.read_bytes(),wide=True),ENVELOPE,'--scene')}
    for tag,(encoded,code,path) in candidates.items():
        fake=room/(tag+'.rig.scene.json'); fake.write_bytes(encoded)
        errors[tag]=refused(sample(engine,fake,'--key',0,no_static),code,path)
        refused(play(engine,fake,no_anim),code,path)
        refused(run(engine,'export-external-rig','--scene',fake,'--out',no_glb),code,path)
        assert not any(a.exists() for a in (no_static,no_anim,no_glb)) and fake.read_bytes()==encoded
    errors['duplicate-flag']=refused(package(engine,asset,none,OPT,OPT),'usage',OPT)
    assert not none.exists()
    for f in (narrow,asset):
        args=('import-skeletal-snapshot','--asset',f,'--key',1,'--blend-two-weights','--out')
        a,b=room/f'{f.stem}-old.scene.json',room/f'{f.stem}-new.scene.json'
        if f==asset:
            ra=refused(run(issued,*args,a),UNSUP,'WEIGHTS_0'); rb=refused(run(engine,*args,b),UNSUP,'WEIGHTS_0')
            assert ra==rb and not a.exists() and not b.exists()
        else:
            ra=good(run(issued,*args,a)); rb=good(run(engine,*args,b))
            assert a.read_bytes()==b.read_bytes() and same_receipt(ra,rb,'out')
    if bo:
        errors['untouched_bo_holdout']=audit_bo(engine,bo,room)
        errors['bo_with_explicit_wide_still_refused']=refused(package(engine,bo,none,OPT),'input_too_large','--asset')
        assert not none.exists()
    return errors


def blender_oracle(blender,asset,room):
    out=room/'blender-raw.json'; probe=Path(__file__).with_name('verify_external_rig_wide_blender.py')
    env=os.environ.copy(); env['BLENDER_USER_CONFIG']=env['XDG_CACHE_HOME']=str(room/'blender-cache')
    reply=subprocess.run([blender,'--background','--factory-startup','--threads','1','--python-exit-code','19',
                          '--python',probe,'--',asset,out],capture_output=True,timeout=60,env=env)
    assert reply.returncode==0,(reply.stdout,reply.stderr)
    got=json.loads(out.read_bytes()); phases=[]
    for t,row in zip(FRAMES,got['samples'],strict=True):
        art=analytic(t)['objects'][0]['geometry']; assert row['indices']==INDICES
        errors={role:max(math.dist(x,y) for x,y in zip(row[role],art[role],strict=True)) for role in ('positions','normals')}
        p=art['positions']
        expected_faces=[unit(cross(add(p[j],negate(p[i])),add(p[k],negate(p[i]))))
                        for i,j,k in zip(INDICES[::3],INDICES[1::3],INDICES[2::3],strict=True)]
        faces=max(math.dist(a,b) for a,b in zip(row['geometric_face_normals'],expected_faces,strict=True))
        assert errors['positions'] < 1e-6
        assert faces < 1e-5
        phases.append(dict(time=t,max_world_position_error=errors['positions'],max_geometric_face_normal_error=faces,
                           blender_evaluated_normal_delta=errors['normals']))
    return dict(version=got['blender'],action=got['action'],normal_comparison='diagnostic only: different Blender evaluated corner normals',phases=phases)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--issued',type=Path,required=True); p.add_argument('--work',type=Path,required=True)
    p.add_argument('--engine',type=Path,help='candidate engine; omit for frozen reference only')
    p.add_argument('--blender',type=Path,help='optional installed independent Blender executable')
    p.add_argument('--bo-holdout',type=Path); a=p.parse_args()
    issued=a.issued.resolve(); root=a.work.resolve(); prior=root/'frozen'; bo=a.bo_holdout.resolve() if a.bo_holdout else None
    baseline=frozen(issued,prior,bo); receipt={'frozen':baseline}
    if a.engine:
        engine=a.engine.resolve(); matched,source,narrow=positives(issued,engine,root/'green',prior,baseline)
        receipt.update(candidate_sha256=sha(engine.read_bytes()),matched=matched,refusals=typed_guards(issued,engine,root/'negative',source,narrow,bo))
    if a.blender: receipt['independent_blender']=blender_oracle(a.blender.resolve(),prior/'four-active.glb',root)
    print(json.dumps(receipt,indent=2))

if __name__=='__main__': main()
