#!/usr/bin/env python3
"""Independent articulated pane + marker, glTF and analytic lighting controls."""
import argparse
import base64
from copy import deepcopy
from fractions import Fraction as F
import json
from pathlib import Path
import struct

from reference_scene_png import inspect_png
from verify_external_rig_apng import apng
from verify_external_rig_clips import closed_subset, rational_rotation
from verify_external_rig_materials import fields
from verify_external_rig_stride import contents, layouts
from verify_external_skin_pose import Builder, add, cross, dot, good, negate, refused, run, sha, times, world_words, write_glb
from verify_static_vertex_colors import row_data
from verify_weighted_skin_pose import f32, unit

TURN='Turn pane'
SLIDE='Translate only'
TIMES={TURN:(.25,.75,1.25),SLIDE:(.125,.375,.625)}
ROOT={TURN:((0.,0.,0.),(.0625,.0625,0.),(-.0625,.125,0.)),SLIDE:((-.25,0.,0.),(0.,-.125,0.),(.1875,.125,0.))}
HINGE=(.125,0.,0.)
HINGE_ROWS=((.125,0.,0.),(.125,.0625,.125),(.125,-.125,.25))
ROTATIONS=((0.,0.,0.,1.),(.5,.5,.5,.5),(0.,1.,0.,0.))
PANE=[(-.625,-.5,0.),(.625,-.5,0.),(.5,.6875,0.),(-.5,.75,0.)]
NORMAL=[tuple(map(f32,v)) for v in [(0.,.6,.8),(.6,0.,.8),(0.,-.6,.8),(-.6,0.,.8)]]
MARKER=[(1.0,-.4375,0.),(1.4375,-.4375,0.),(1.375,.5,0.),(1.0625,.5,0.)]
I=[0,1,2,0,2,3]
A={'baseColorFactor':[.8125,.40625,.15625,1.], 'roughnessFactor':.4375,'metallicFactor':.125}
B={'baseColorFactor':[.1875,.59375,.8125,1.], 'roughnessFactor':.625,'metallicFactor':.1875}
FRAME_W,FRAME_H,FPS=195,153,4
HOLDOUT_SHA='23687b89ab7111a79e436361f0f7c4a9b594a138329be37a3d3678a6184dcd2d'


def author(path, *, sided=True, explicit_false=True):
    b=Builder()
    root_node={'name':'Marker slide','children':[2]}
    child_node={'name':'Moving pane hinge','translation':HINGE}
    doc={'asset':{'version':'2.0','generator':'Independent opaque animated pane authoring oracle'},'scene':0,
         'scenes':[{'nodes':[0,1]}], 'nodes':[{'mesh':0,'skin':0},root_node,child_node],
         'materials':[{'pbrMetallicRoughness':deepcopy(B),'alphaMode':'OPAQUE'},
                      {'pbrMetallicRoughness':deepcopy(A),'alphaMode':'OPAQUE'}]}
    if sided or explicit_false: doc['materials'][1]['doubleSided']=sided
    doc['materials'][0]['doubleSided']=False
    primitives=[]
    for ordinal,(p,n,slot) in enumerate(((PANE,NORMAL,0),(MARKER,[(0.,0.,1.)]*4,1))):
        attrs={'POSITION':b.rows(p,'VEC3',target=34962,bounds=True),'NORMAL':b.rows(n,'VEC3',target=34962)}
        j=[tuple(slot if i==r else 0 for i in range(4)) for r in range(4)]
        w=[tuple(1. if i==r else 0. for i in range(4)) for r in range(4)]
        attrs['JOINTS_0']=b.rows(j,'VEC4',5121,34962)
        attrs['WEIGHTS_0']=b.rows(w,'VEC4',5126,34962)
        primitives.append({'attributes':attrs,'indices':b.rows([(i,) for i in I],'SCALAR',5123,34963),'material':1-ordinal})
    doc['meshes']=[{'primitives':primitives}]
    identity=(1.,0.,0.,0., 0.,1.,0.,0., 0.,0.,1.,0., 0.,0.,0.,1.)
    inv=identity[:12]+tuple(-c for c in HINGE)+(1.,)
    doc['skins']=[{'joints':[2,1],'skeleton':1,'inverseBindMatrices':b.rows([inv,identity],'MAT4')}]
    clips=[]
    for name in (TURN,SLIDE):
        tracks=[(1,'translation',ROOT[name])]
        if name==TURN: tracks.extend(((2,'translation',HINGE_ROWS),(2,'rotation',ROTATIONS)))
        a=b.rows([(v,) for v in TIMES[name]],'SCALAR',bounds=True)
        clips.append({'name':name,
                      'samplers':[{'input':a,'output':b.rows(rows,'VEC4' if kind=='rotation' else 'VEC3'),'interpolation':'LINEAR'}
                                  for _,kind,rows in tracks],
                      'channels':[{'sampler':i,'target':{'node':node,'path':kind}} for i,(node,kind,_) in enumerate(tracks)]})
    doc['animations']=clips
    b.write(doc,path)


def fixture(root):
    root.mkdir(exist_ok=True,parents=True)
    files=[]
    for tag,flag,explicit in (('sided',True,True),('control',False,True),('default',False,False)):
        raw=root/(tag+'-split.glb'); output=root/(tag+'.glb')
        author(raw,sided=flag,explicit_false=explicit)
        layouts(raw,output,stride_groups=(0,))
        files.append(output)
    return files


def frames(name):
    start,end=TIMES[name][0],TIMES[name][-1]
    return [start+i/FPS for i in range(int((end-start)*FPS)+1)]


def pose(name,t,camera,light,*,sided=None):
    frame=TIMES[name]
    if t in frame:
        k=frame.index(t); rt=tuple(map(F,ROOT[name][k]))
        child=tuple(map(F,HINGE_ROWS[k] if name==TURN else HINGE)); q=ROTATIONS[k] if name==TURN else (0,0,0,1)
    else:
        assert name==TURN and t in (.5,1.)
        k=(.5,1.).index(t)
        def mid(rows):return times(add(tuple(map(F,rows[k])),tuple(map(F,rows[k+1]))),F(1,2))
        rt=mid(ROOT[name]); child=mid(HINGE_ROWS)
        # Short-arc midpoint is the normalized sum. Use exact integer
        # quaternion directions and an independent rational rotation matrix.
        q=((1,1,1,3),(1,3,1,1))[k]
    hinge=tuple(map(F,HINGE))
    def p_analytic(v):return tuple(f32(float(x)) for x in add(add(rt,child),rational_rotation(q,add(tuple(map(F,v)),negate(hinge)))))
    def n_analytic(v):return tuple(map(f32,unit(tuple(map(float,rational_rotation(q,tuple(map(F,v))))))))
    points=[p_analytic(v) for v in PANE]; nml=[n_analytic(v) for v in NORMAL]
    marker=[tuple(f32(float(v)) for v in add(rt,tuple(map(F,p)))) for p in MARKER]
    objects=[]
    for id,p,n,m in [('hinged-pane',points,nml,A),('marker',marker,[(0.,0.,1.)]*4,B)]:
        objects.append(dict(id=id,position=[0,0,0],geometry=dict(kind='mesh',positions=p,normals=n,indices=I),
                            material=dict(base_color=m['baseColorFactor'][:3],roughness=m['roughnessFactor'],metallic=m['metallicFactor'])))
    if sided: objects[0]['double_sided']=True
    return dict(version=1,camera=camera,light=light,objects=objects)


def facing(scene):
    p=scene['objects'][0]['geometry']['positions']; eye=scene['camera']['eye']
    signs=[]
    for a,b,c in zip(I[::3],I[1::3],I[2::3],strict=True):
        face=cross(add(p[b],negate(p[a])),add(p[c],negate(p[a])))
        d=dot(face,add(eye,negate(p[a]))); assert abs(d)>.5, d
        signs.append(d<0.)
    assert signs[0]==signs[1]
    return signs[0]


def lighting_control(scene, *, side=True, erroneous_flip_marker=False):
    back=facing(scene); out=deepcopy(scene)
    if side and back:
        g=out['objects'][0]['geometry']; g['normals']=[negate(v) for v in g['normals']]
    if erroneous_flip_marker:
        g=out['objects'][1]['geometry']; g['normals']=[negate(v) for v in g['normals']]
    for o in out['objects']: o.pop('double_sided',None)
    return out,back


def stage(path,scene):
    path.write_text(json.dumps(scene,separators=(',',':'),allow_nan=False)+'\n')
    return path


def render(exe,room,label,scene):
    native=stage(room/(label+'.scene.json'),scene); png=room/(label+'.png')
    good(run(exe,'render','--scene',native,'--backend','cpu','--width',FRAME_W,'--height',FRAME_H,'--out',png))
    return inspect_png(png,FRAME_W,FRAME_H)['pixel_sha256']


def pack(exe,asset,out):return run(exe,'import-external-rig','--asset',asset,'--out',out)


def sample(exe,path,name,flag,value,out):return run(exe,'sample-external-rig','--scene',path,'--clip',name,flag,value,'--out',out)


def play(exe,path,name,out):
    return run(exe,'play-external-rig','--scene',path,'--clip',name,'--fps',FPS,'--width',FRAME_W,'--height',FRAME_H,'--out',out)


def exact_geometry(a,b):
    x=[fields(o) for o in a['objects']]; y=[fields(o) for o in b['objects']]
    assert x==y,[(p,q) for p,q in zip(x,y,strict=True) if p!=q]


def audit_bo(exe,asset,out):
    raw=asset.read_bytes(); assert sha(raw)==HOLDOUT_SHA
    d,_=contents(asset)
    path=out/'must-not-import-holdout.rig.scene.json'
    error=refused(pack(exe,asset,path),'input_too_large','--asset')
    assert not path.exists() and asset.read_bytes()==raw
    return dict(bytes=len(raw),sha256=HOLDOUT_SHA,joints=len(d['skins'][0]['joints']),clips=[c['name'] for c in d['animations']],
            primitives=sum(len(m['primitives']) for m in d['meshes']),materials=len(d['materials']),
            double_sided=sum(m.get('doubleSided',False) for m in d['materials']),
            color_primitives=sum('COLOR_0' in q['attributes'] for m in d['meshes'] for q in m['primitives']),actual_refusal=error)


def frozen(issued,room,bo=None):
    sided,control,_=fixture(room)
    denied=room/'never.rig.scene.json'; red=refused(pack(issued,sided,denied),'unsupported_skeletal_snapshot','materials')
    assert not denied.exists()
    package=room/'same-artifact-without-sidedness.rig.scene.json'
    reply=good(pack(issued,control,package)); assert reply['material_order']==[1,0]
    report={'baseline_sha256':sha(issued.read_bytes()),'primary':{'bytes':sided.stat().st_size,'sha256':sha(sided.read_bytes())},
            'frozen_red':red,'clips':[]}
    for name in (TURN,SLIDE):
        seq=room/(name+'-old.png'); response=good(play(issued,package,name,seq)); old=apng(seq,FRAME_W,FRAME_H,FPS)
        assert response['times_seconds']==frames(name)
        camera,light=response['camera'],response['light']; corrected=[]; backfaces=[]
        for i,t in enumerate(frames(name)):
            actual=room/f'{name}-pose{i}.scene.json'
            flag,value=('--key',TIMES[name].index(t)) if t in TIMES[name] else ('--time',t)
            good(sample(issued,package,name,flag,value,actual))
            want=pose(name,t,camera,light); exact_geometry(json.loads(actual.read_bytes()),want)
            ref,back=lighting_control(want)
            corrected.append(render(issued,room,f'{name}-expected-sign-{i}',ref))
            oracle=render(issued,room,f'{name}-expected-untouched-{i}',want)
            authored=render(issued,room,f'{name}-expected-authored-sided-{i}',pose(name,t,camera,light,sided=True))
            assert authored==corrected[-1]
            assert oracle==old[i] and (old[i]!=corrected[-1])==back
            if back:
                wrong,_=lighting_control(want,erroneous_flip_marker=True)
                assert render(issued,room,f'{name}-wrong-broadcast-{i}',wrong)!=corrected[-1]
            backfaces.append(back)
        report['clips'].append(dict(name=name,times=frames(name),old_rgb=old,corrected_rgb=corrected,backfaces=backfaces,camera=camera,light=light))
    back=report['clips'][0]['backfaces']; assert any(back) and not all(back)
    if bo: report['unchanged_original_bo_holdout']=audit_bo(issued,bo,room)
    return report


def canonical_package(raw):
    doc={'version':1,'kind':'external_rig','glb_base64':base64.b64encode(raw).decode()}
    return json.dumps(doc,separators=(',',':')).encode()+b'\n'


def same_receipt(a,b,*ignore):
    return {k:v for k,v in a.items() if k not in ignore}=={k:v for k,v in b.items() if k not in ignore}


def projected_export(engine,posed,out,expected):
    good(run(engine,'export','--scene',posed,'--out',out))
    d,bin=contents(out)
    assert 'skins' not in d and 'animations' not in d
    primitives=[p for m in d['meshes'] for p in m['primitives']]
    assert [d['materials'][p['material']].get('doubleSided',False) for p in primitives]==[True,False]
    for data,body in zip(row_data(d,bin),expected['objects'],strict=True):
        p,n,i,material=fields(body)
        for key,literal in [('POSITION',p),('NORMAL',n)]:
            assert world_words(struct.iter_unpack('<3f',data[key]))==literal
        assert data['INDICES']==i
        mat=data['PBR']; assert mat['baseColorFactor']==material['base_color']+[1.]
        assert mat['roughnessFactor']==material['roughness'] and mat['metallicFactor']==material['metallic']


def positives(issued,engine,room,prior,baseline):
    asset,control,implicit=fixture(room)
    raw=asset.read_bytes()
    package=room/'pane.rig.scene.json'; p=good(pack(engine,asset,package))
    assert p['double_sided_primitives']==1 and p['material_order']==[1,0]
    assert package.read_bytes()==canonical_package(raw)
    moved=room/'reopened elsewhere'; moved.mkdir(); target=moved/package.name
    package.rename(target); asset.unlink()
    extracted=moved/'original.glb'
    e=good(run(engine,'export-external-rig','--scene',target,'--out',extracted))
    assert e['double_sided_primitives']==1 and extracted.read_bytes()==raw
    report={'source_bytes':len(raw),'source_sha256':sha(raw),'package_bytes':target.stat().st_size,'clips':[]}
    for reference in baseline['clips']:
        name=reference['name']; frames_done=[]; phases=[]
        for i,t in enumerate(reference['times']):
            out=moved/f'{name}-pose{i}.scene.json'
            flag,value=('--key',TIMES[name].index(t)) if t in TIMES[name] else ('--time',t)
            reply=good(sample(engine,target,name,flag,value,out)); assert reply['double_sided_primitives']==1
            native=json.loads(out.read_bytes()); assert [x.get('double_sided',False) for x in native['objects']]==[True,False]
            # Apart from the one visible bit, the saved native sample is
            # byte-for-byte the exact previously issued one-sided data.
            token=b'{"double_sided":true,'; assert out.read_bytes().count(token)==1
            assert out.read_bytes().replace(token,b'{',1)==(prior/f'{name}-pose{i}.scene.json').read_bytes()
            want=pose(name,t,reference['camera'],reference['light']); exact_geometry(native,want)
            native['camera'],native['light']=reference['camera'],reference['light']
            frames_done.append(render(engine,moved,f'{name}-native-render-{i}',native))
            if name==TURN and t==1.:
                projected=moved/'static projected.glb'; projected_export(engine,out,projected,want)
                report['static_glb_sha256']=sha(projected.read_bytes())
                for args,ext in ((['render','--backend','gpu'],'.png'),(['trace'],'.png')):
                    no=moved/('untouched-'+args[0]+ext)
                    error=run(engine,*args,'--scene',out,'--out',no)
                    assert error.returncode!=0 and not no.exists()
                    assert json.loads(error.stderr)['error']['code']=='unsupported_double_sided_backend'
            phases.append(dict(time=t,native_sha256=sha(out.read_bytes())))
        out=moved/(name+'.png'); receipt=good(play(engine,target,name,out))
        assert receipt['double_sided_primitives']==1 and receipt['times_seconds']==reference['times']
        assert receipt['camera']==reference['camera'] and receipt['light']==reference['light']
        decoded=apng(out,FRAME_W,FRAME_H,FPS)
        assert decoded==frames_done==reference['corrected_rgb']
        assert [x!=y for x,y in zip(decoded,reference['old_rgb'],strict=True)]==reference['backfaces']
        w=receipt['work']; assert (w['profile_parses'],w['timeline_rows_validated'],w['track_rows_validated'],w['renderers'])==(1,6,12,1)
        report['clips'].append(dict(name=name,times=receipt['times_seconds'],frames=phases,apng_sha256=sha(out.read_bytes()),
                                    rgb=decoded,affected_back_frames=sum(reference['backfaces'])))

    # Omitted alphaMode denotes OPAQUE; it isn't mandatory for the real
    # two-sided case, unlike an explicit MASK/BLEND (negative tests below).
    d,bin=contents(extracted); del d['materials'][1]['alphaMode']; alt=room/'default-opaque.glb'; write_glb(alt,d,bin)
    ap=room/'implicit-alpha.rig.scene.json'; good(pack(engine,alt,ap))
    implicit_pose=room/'default-opaque.scene.json'; good(sample(engine,ap,TURN,'--time',1.,implicit_pose))
    assert implicit_pose.read_bytes()==(moved/f'{TURN}-pose3.scene.json').read_bytes()

    for tag,a in [('explicit-false',control),('omitted',implicit)]:
        one=room/f'{tag}-old.rig.scene.json'; two=room/f'{tag}-new.rig.scene.json'
        r1=good(pack(issued,a,one)); r2=good(pack(engine,a,two))
        assert one.read_bytes()==two.read_bytes() and same_receipt(r1,r2,'out')
        assert 'double_sided_primitives' not in r2
        for name in (TURN,SLIDE):
            old=room/f'{tag}-{name}-old.png'; new=room/f'{tag}-{name}-new.png'
            a1=good(play(issued,one,name,old)); a2=good(play(engine,two,name,new))
            assert old.read_bytes()==new.read_bytes() and same_receipt(a1,a2,'out')
            old=room/f'{tag}-{name}-old.scene.json'; new=room/f'{tag}-{name}-new.scene.json'
            a1=good(sample(issued,one,name,'--key',1,old)); a2=good(sample(engine,two,name,'--key',1,new))
            assert old.read_bytes()==new.read_bytes() and same_receipt(a1,a2,'out')
    return report,extracted


def guards(issued,engine,room,extracted,bo):
    room.mkdir(exist_ok=True,parents=True); errors={}
    never=room/'never.rig.scene.json'; held=room/'held.rig.scene.json'; owner=b'previous owner content\n'; held.write_bytes(owner)
    BAD='invalid_skeletal_glb'; UNSUPPORTED='unsupported_skeletal_snapshot'
    def material(d):return d['materials'][1]
    def attrs(d):return d['meshes'][0]['primitives'][0]['attributes']
    def late_nan(d,b):
        a=d['accessors'][d['animations'][1]['samplers'][0]['output']]; v=d['bufferViews'][a['bufferView']]
        struct.pack_into('<f',b,v.get('byteOffset',0)+a.get('byteOffset',0)+24,float('nan'))
    variants=[('mask',lambda d,b:material(d).update(alphaMode='MASK'),UNSUPPORTED,'materials'),
              ('blend',lambda d,b:material(d).update(alphaMode='BLEND'),UNSUPPORTED,'materials'),
              ('nonunit-alpha',lambda d,b:material(d)['pbrMetallicRoughness']['baseColorFactor'].__setitem__(3,.875),UNSUPPORTED,'materials'),
              ('colored',lambda d,b:attrs(d).update(COLOR_0=attrs(d)['NORMAL']),BAD,'JSON'),
              ('mapped',lambda d,b:material(d)['pbrMetallicRoughness'].update(baseColorTexture={'index':0}),BAD,'JSON'),
              ('no-normals',lambda d,b:attrs(d).pop('NORMAL'),BAD,'JSON'),
              ('wrong-double-sided-type',lambda d,b:material(d).update(doubleSided=1),BAD,'JSON'),
              ('bad-late-second-clip',late_nan,BAD,'animations.translation')]
    for name,edit,code,path in variants:
        d,original=contents(extracted); bin=bytearray(original); edit(d,bin)
        test=room/(name+'.glb'); write_glb(test,d,bin); prior=test.read_bytes()
        errors[name]=refused(pack(engine,test,never),code,path)
        assert not never.exists() and test.read_bytes()==prior
        refused(pack(engine,test,held),'output_conflict','--out'); assert held.read_bytes()==owner
        if name=='bad-late-second-clip':
            fake=room/'must-revalidate.rig.scene.json'; fake.write_bytes(canonical_package(prior)); ext=room/'never-extract.glb'
            pose=room/'never-render.scene.json'; anim=room/'never-play.png'
            refused(run(engine,'export-external-rig','--scene',fake,'--out',ext),code,path)
            refused(sample(engine,fake,TURN,'--key',0,pose),code,path)
            refused(play(engine,fake,TURN,anim),code,path)
            assert not any(file.exists() for file in (ext,pose,anim)) and fake.read_bytes()==canonical_package(prior)

    # True is still out of scope for the dedicated direct legacy route, not
    # rejected earlier for unrelated layout, second clip or material slots.
    for flag in (True,False):
        raw=room/f'legacy-original-{flag}.glb'; author(raw,sided=flag)
        d,bin=contents(raw); p=d['meshes'][0]['primitives'][0]; p['material']=0
        d['materials']=[d['materials'][1]]; d['meshes'][0]['primitives']=[p]
        single=room/f'legacy-one-{flag}.glb'; closed_subset(single,d,bin,(0,))
        old=room/f'issued-legacy-{flag}.scene.json'; new=room/f'current-legacy-{flag}.scene.json'
        args=('import-skeletal-snapshot','--asset',single,'--key',2,'--out')
        if flag:
            a=refused(run(issued,*args,old),UNSUPPORTED,'materials'); b=refused(run(engine,*args,new),UNSUPPORTED,'materials')
            assert a==b and not old.exists() and not new.exists(); errors['legacy-still-refuses']=b
        else:
            a=good(run(issued,*args,old)); b=good(run(engine,*args,new))
            assert old.read_bytes()==new.read_bytes() and same_receipt(a,b,'out')
    if bo: errors['unchanged_original_bo_holdout']=audit_bo(engine,bo,room)
    return errors


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--issued',type=Path,required=True); p.add_argument('--work',type=Path,required=True)
    p.add_argument('--engine',type=Path,help='candidate engine; omit for the frozen reference only')
    p.add_argument('--bo-holdout',type=Path); a=p.parse_args()
    issued=a.issued.resolve(); root=a.work.resolve(); bo=a.bo_holdout.resolve() if a.bo_holdout else None
    prior=root/'frozen'; baseline=frozen(issued,prior,bo)
    receipt={'frozen':baseline}
    if a.engine:
        engine=a.engine.resolve(); matched,source=positives(issued,engine,root/'green',prior,baseline)
        receipt.update(candidate_sha256=sha(engine.read_bytes()),matched=matched,refusals=guards(issued,engine,root/'negative',source,bo))
    print(json.dumps(receipt,indent=2))

if __name__=='__main__': main()
