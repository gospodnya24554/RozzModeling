#!/usr/bin/env python3
"""Independent torso and dyed moving mantle; same closed skin, distinct roots."""
import argparse
import base64
from copy import deepcopy
from fractions import Fraction as F
import json
from pathlib import Path
import struct

from verify_external_rig_apng import apng
from verify_external_rig_clips import rational_rotation
from verify_external_rig_rgb import COLORS, native_rgb, raw_rgb
from verify_external_rig_sidedness import audit_bo, exact_geometry, FRAME_W, FRAME_H, FPS, render
from verify_external_rig_stride import contents
from verify_external_rig_wide import make as legacy_weight_author
from verify_external_skin_pose import Builder, add, good, negate, refused, run, sha, times, write_glb
from verify_weighted_skin_pose import f32, unit

TURN='Mantle turn'; STEP='Shoulder shift'
TIMES={TURN:(.25,.75,1.25),STEP:(.125,.375,.625)}
ROOT_T={TURN:((-.03125,.0625,.03125),(.09375,.125,.03125),(-.09375,.1875,.0625)),
        STEP:((-.28125,.0625,.03125),(-.03125,-.0625,.03125),(.171875,.15625,.09375))}
HINGE=(.25,.4375,.21875); HINGE_ROWS=(HINGE,(.3125,.5,.3125),(.21875,.375,.375))
ROTATIONS=((0.,0.,0.,1.),(.5,.5,.5,.5),(0.,1.,0.,0.))
OUTLINE=[(-.34375,-.75),(.34375,-.75),(.5,.375),(.3125,.6875),(-.3125,.6875),(-.5,.375)]
TORSO=[(x,y,-.25) for x,y in OUTLINE]+[(.875*x,y,-.4375) for x,y in OUTLINE]
TORSO_N=[tuple(map(f32,(.6 if x>0 else -.6,0.,z))) for z in (.8,-.8) for x,_ in OUTLINE]
FAN=[0,1,2,0,2,3,0,3,4,0,4,5]
TORSO_I=FAN+[p+6 for a,b,c in zip(FAN[::3],FAN[1::3],FAN[2::3],strict=True) for p in (a,c,b)]
for i in range(6):
    j=(i+1)%6; TORSO_I.extend((i,i+6,j+6,i,j+6,j))
MANTLE=[(-.25,-.4375,.0625),(1.,-.3125,.125),(.9375,.5625,.0625),(.625,.875,0.),(.0625,.8125,0.),(-.3125,.5,.125)]
MANTLE_N=[tuple(map(f32,n)) for n in [(0.,.6,.8),(.6,0.,.8),(0.,-.6,.8),(-.6,0.,.8),(0.,.6,.8),(.6,0.,.8)]]
MANTLE_COLORS=COLORS+[tuple(map(f32,c)) for c in [(.03133,.61519,.79183),(.75581,.15691,.04913)]]
MANTLE_RGB=raw_rgb(MANTLE_COLORS)
CLOTH={'baseColorFactor':[.6875,.8125,.9375,1.], 'roughnessFactor':.625,'metallicFactor':.0625}
BODY={'baseColorFactor':[.6875,.34375,.15625,1.], 'roughnessFactor':.5,'metallicFactor':.125}


def author(out,*,split=True,reverse=False):
    b=Builder(); root=1; hinge=3 if split else 2
    doc={'asset':{'version':'2.0','generator':'Independent torso and dyed mantle authoring oracle'},'scene':0,
         'materials':[{'pbrMetallicRoughness':deepcopy(CLOTH),'alphaMode':'OPAQUE','doubleSided':True},
                      {'pbrMetallicRoughness':deepcopy(BODY),'alphaMode':'OPAQUE'}]}
    torso={'name':'Torso body','mesh':1 if split else 0,'skin':0}
    cloth={'name':'Dyed skinned mantle','mesh':0,'skin':0}
    joint={'name':'Articulation root','children':[hinge]}
    child={'name':'Mantle hinge','translation':HINGE}
    doc['nodes']=[cloth,joint,torso,child] if split else [torso,joint,child]
    doc['scenes']=[{'nodes':([0,1,2] if reverse else [2,1,0]) if split else [0,1]}]
    parts=[]
    for ordinal,(p,n,i) in enumerate(((TORSO,TORSO_N,TORSO_I),(MANTLE,MANTLE_N,FAN))):
        j=[]; w=[]
        for row in range(len(p)):
            if ordinal:
                js=[0]*4; ws=[0.]*4; slot=row%4; other=(row+2)%4
                js[slot]=0; ws[slot]=.875; js[other]=1; ws[other]=.125
            else:
                js=[0,0,0,1]; ws=[0.,0.,0.,1.]
            j.append(tuple(js)); w.append(tuple(ws))
        a={'POSITION':b.rows(p,'VEC3',target=34962,bounds=True),'NORMAL':b.rows(n,'VEC3',target=34962),
           'JOINTS_0':b.rows(j,'VEC4',5123,34962),'WEIGHTS_0':b.rows(w,'VEC4',target=34962)}
        if ordinal:a['COLOR_0']=b.rows(MANTLE_COLORS,'VEC3',target=34962,bounds=True)
        parts.append({'attributes':a,'indices':b.rows([(k,) for k in i],'SCALAR',5123,34963),'material':1-ordinal,'mode':4})
    doc['meshes']=[{'primitives':[parts[1]]},{'primitives':[parts[0]]}] if split else [{'primitives':parts[::-1] if reverse else parts}]
    identity=(1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.)
    ib=b.rows([identity[:12]+negate(HINGE)+(1.,),identity],'MAT4')
    doc['skins']=[{'skeleton':root,'joints':[hinge,root],'inverseBindMatrices':ib}]
    clips=[]
    for name in (TURN,STEP):
        base=b.rows([(v,) for v in TIMES[name]],'SCALAR',bounds=True)
        tracks=[(root,'translation',ROOT_T[name])]
        if name==TURN: tracks.extend(((hinge,'translation',HINGE_ROWS),(hinge,'rotation',ROTATIONS)))
        clips.append({'name':name,
                     'samplers':[{'input':base,'output':b.rows(values,'VEC4' if role=='rotation' else 'VEC3'),'interpolation':'LINEAR'}
                                 for _,role,values in tracks],
                     'channels':[{'sampler':i,'target':{'node':node,'path':role}} for i,(node,role,_) in enumerate(tracks)]})
    doc['animations']=clips; b.write(doc,out)


def phase(name,t):
    a=TIMES[name]
    if t in a:
        i=a.index(t)
        return ROOT_T[name][i],HINGE_ROWS[i] if name==TURN else HINGE,ROTATIONS[i] if name==TURN else (0.,0.,0.,1.)
    assert name==TURN and t in (.5,1.)
    i=(.5,1.).index(t)
    def mid(x):return times(add(tuple(map(F,x[i])),tuple(map(F,x[i+1]))),F(1,2))
    return mid(ROOT_T[name]),mid(HINGE_ROWS),((1,1,1,3),(1,3,1,1))[i]


def analytic(name,t,camera,light,*,reverse=False):
    rt,child,q=phase(name,t); rt=tuple(map(F,rt)); child=tuple(map(F,child)); pivot=tuple(map(F,HINGE)); objects=[]
    for ordinal,(ident,positions,normals,indices,material) in enumerate((('torso',TORSO,TORSO_N,TORSO_I,BODY),('mantle',MANTLE,MANTLE_N,FAN,CLOTH))):
        p=[]; n=[]
        for pp,nn in zip(positions,normals,strict=True):
            v=tuple(map(F,pp)); direction=tuple(map(F,nn)); root=add(rt,v)
            if ordinal:
                hinge=add(add(rt,child),rational_rotation(q,add(v,negate(pivot))))
                point=add(times(root,F(1,8)),times(hinge,F(7,8)))
                direction=add(times(direction,F(1,8)),times(rational_rotation(q,direction),F(7,8)))
            else:point=root
            p.append(tuple(f32(float(v)) for v in point)); n.append(tuple(map(f32,unit(tuple(map(float,direction))))))
        objects.append(dict(id=ident,position=[0,0,0],material=dict(base_color=material['baseColorFactor'][:3],roughness=material['roughnessFactor'],metallic=material['metallicFactor']),
                            geometry=dict(kind='mesh',positions=p,normals=n,indices=indices)))
    objects[1]['double_sided']=True
    result=native_rgb(dict(version=1,camera=camera,light=light,objects=objects),1,MANTLE_RGB)
    if reverse: result['objects'].reverse()
    return result


def grid(name):
    start,end=TIMES[name][0],TIMES[name][-1]
    return [start+i/FPS for i in range(int((end-start)*FPS)+1)]


def pack(exe,a,n):return run(exe,'import-external-rig','--asset',a,'--out',n)


def sample(exe,path,name,flag,value,out):return run(exe,'sample-external-rig','--scene',path,'--clip',name,flag,value,'--out',out)


def play(exe,path,name,out):return run(exe,'play-external-rig','--scene',path,'--clip',name,'--fps',FPS,'--width',FRAME_W,'--height',FRAME_H,'--out',out)


def independent_fields(d,e):
    exact_geometry(d,e)
    for a,b in zip(d['objects'],e['objects'],strict=True):
        assert a.get('double_sided',False)==b.get('double_sided',False)
        ar,br=(o['geometry'].get('rgb_f32le') for o in (a,b)); assert ar==br


def frozen(engine,room,bo=None):
    room.mkdir(exist_ok=True,parents=True)
    main=room/'authored-torso-and-mantle.glb'; author(main)
    twin=room/'same-artifact-one-root.glb'; author(twin,split=False)
    absent=room/'not-published.rig.scene.json'; red=refused(pack(engine,main,absent),'invalid_skeletal_glb','JSON')
    assert not absent.exists()
    n=room/'same-data-flat.rig.scene.json'; imported=good(pack(engine,twin,n))
    assert imported['material_order']==[1,0] and imported['vertex_color_rows']==6 and imported['double_sided_primitives']==1
    report={'frozen_sha256':sha(engine.read_bytes()),'source':{'bytes':main.stat().st_size,'sha256':sha(main.read_bytes())},
            'frozen_red':red,'one_root_control':{'size':twin.stat().st_size,'sha256':sha(twin.read_bytes())},'clips':[]}
    for name in (TURN,STEP):
        anim=room/(name+'.png'); receipt=good(play(engine,n,name,anim)); observed=apng(anim,FRAME_W,FRAME_H,FPS)
        camera,light=receipt['camera'],receipt['light']; assert receipt['times_seconds']==grid(name)
        legacy=[]
        for i,t in enumerate(grid(name)):
            out=room/f'{name}-pose{i}.scene.json'
            flag,v=('--key',TIMES[name].index(t)) if t in TIMES[name] else ('--time',t)
            good(sample(engine,n,name,flag,v,out))
            e=analytic(name,t,camera,light); independent_fields(json.loads(out.read_bytes()),e)
            rgb=render(engine,room,f'{name}-independent{i}',e); assert rgb==observed[i]
            for k in range(2):
                removed=deepcopy(e); removed['objects'].pop(k)
                assert render(engine,room,f'{name}-without-{k}-{i}',removed)!=rgb
            legacy.append(dict(time=t,scene_sha256=sha(out.read_bytes()),rgb=rgb))
        report['clips'].append(dict(name=name,apng_sha256=sha(anim.read_bytes()),camera=camera,light=light,phases=legacy))
    if bo: report['unchanged_original_bo_holdout']=audit_bo(engine,bo,room)
    return report


def encoded(raw):
    return json.dumps({'version':1,'kind':'external_rig','glb_base64':base64.b64encode(raw).decode()},separators=(',',':')).encode()+b'\n'


def same_receipt(a,b,*ignore):
    return {k:v for k,v in a.items() if k not in ignore}=={k:v for k,v in b.items() if k not in ignore}


def positive(issued,engine,room,reference,baseline):
    room.mkdir(exist_ok=True,parents=True)
    authored=room/'split roots.glb'; author(authored); raw=authored.read_bytes()
    native=room/'body and mantle.rig.scene.json'; p=good(pack(engine,authored,native))
    assert (p['mesh_root_order'],p['material_order'],p['joints'],p['vertices'],p['triangles'],p['vertex_color_rows'],p['double_sided_primitives'],p['blended_vertices'])==([2,0],[1,0],2,18,24,6,1,6)
    assert native.read_bytes()==encoded(raw) and p['embedded_bytes']==len(raw)
    moved=room/'reopened project'; moved.mkdir(); reopened=moved/native.name; native.rename(reopened); authored.unlink()
    restored=moved/'restored authored roots.glb'; q=good(run(engine,'export-external-rig','--scene',reopened,'--out',restored))
    assert q['mesh_root_order']==[2,0] and restored.read_bytes()==raw
    result={'package_bytes':reopened.stat().st_size,'extracted_bytes':len(raw),'extracted_sha256':sha(raw),'clips':[]}
    for rec in baseline['clips']:
        name=rec['name']; phases=[]
        for i,t in enumerate(grid(name)):
            path=moved/f'{name}-pose{i}.scene.json'
            flag,value=('--key',TIMES[name].index(t)) if t in TIMES[name] else ('--time',t)
            r=good(sample(engine,reopened,name,flag,value,path)); assert (r['mesh_root_order'],r['material_order'])==([2,0],[1,0])
            assert path.read_bytes()==(reference/path.name).read_bytes()
            d=json.loads(path.read_bytes()); e=analytic(name,t,rec['camera'],rec['light']); independent_fields(d,e)
            phases.append(dict(time=t,scene_sha256=sha(path.read_bytes()),interval=r['interval']))
        out=moved/(name+'.png'); play_reply=good(play(engine,reopened,name,out))
        assert play_reply['mesh_root_order']==[2,0] and play_reply['material_order']==[1,0]
        assert play_reply['times_seconds']==grid(name) and play_reply['camera']==rec['camera']
        assert play_reply['work']['profile_parses']==1 and play_reply['work']['bind_rows_validated']==2 and play_reply['work']['renderers']==1
        assert apng(out,FRAME_W,FRAME_H,FPS)==[p['rgb'] for p in rec['phases']]
        assert out.read_bytes()==(reference/out.name).read_bytes()
        result['clips'].append(dict(name=name,apng_sha256=sha(out.read_bytes()),phases=phases))

    # Reverse only the scene-root order. Body/mantle source definitions
    # stay unchanged. Compare against an independently authored flat control
    # with naturally reversed part/material/vertex-color order in frozen R122.
    reverse=room/'same definitions reversed roots.glb'; author(reverse,reverse=True)
    reverse_flat=room/'older one-root naturally reversed.glb'; author(reverse_flat,split=False,reverse=True)
    r1=room/'reverse rooted.rig.scene.json'; r2=room/'reverse flat.rig.scene.json'
    a=good(pack(engine,reverse,r1)); b=good(pack(issued,reverse_flat,r2))
    assert a['mesh_root_order']==[0,2] and a['material_order']==b['material_order']==[0,1] and 'mesh_root_order' not in b
    for flag,v,t in (('--key',1,.75),('--time',1.,1.)):
        p1=room/f'reversed-roots-{t}.scene.json'; p2=room/f'reversed-flat-{t}.scene.json'
        good(sample(engine,r1,TURN,flag,v,p1)); good(sample(issued,r2,TURN,flag,v,p2))
        assert p1.read_bytes()==p2.read_bytes()
        d=json.loads(p1.read_bytes()); assert [x.get('double_sided',False) for x in d['objects']]==[True,False]
        assert ['rgb_f32le' in x['geometry'] for x in d['objects']]==[True,False]
    a=room/'reversed-roots.png'; b=room/'reversed-flat.png'
    good(play(engine,r1,TURN,a)); good(play(issued,r2,TURN,b)); assert a.read_bytes()==b.read_bytes()
    result['reversed_root_order']={'mesh_root_order':[0,2],'material_order':[0,1],'apng_sha256':sha(a.read_bytes())}

    # Existing one-root format including effects remains exact, with no
    # newly added receipt keys on old input.
    base=room/'previous one-root.glb'; author(base,split=False)
    old_pkg=room/'previous-old.rig.scene.json'; new_pkg=room/'previous-new.rig.scene.json'
    a=good(pack(issued,base,old_pkg)); b=good(pack(engine,base,new_pkg))
    assert old_pkg.read_bytes()==new_pkg.read_bytes() and same_receipt(a,b,'out')
    for name in (TURN,STEP):
        a,b=room/f'old-{name}.png',room/f'current-{name}.png'
        p=good(play(issued,old_pkg,name,a)); q=good(play(engine,new_pkg,name,b))
        assert a.read_bytes()==b.read_bytes() and same_receipt(p,q,'out')
        a,b=room/f'old-{name}.scene.json',room/f'current-{name}.scene.json'
        p=good(sample(issued,old_pkg,name,'--key',1,a)); q=good(sample(engine,new_pkg,name,'--key',1,b))
        assert a.read_bytes()==b.read_bytes() and same_receipt(p,q,'out')
    return result,restored,base


def capped(asset,out,add=62):
    d,original=contents(asset); b=bytearray(original)
    start=len(d['nodes']); d['nodes'].extend({'name':f'dedicated checked joint {i}'} for i in range(add))
    skin=d['skins'][0]; extra=list(range(start,start+add)); skin['joints'].extend(extra)
    d['nodes'][skin['skeleton']]['children'].extend(extra)
    a=d['accessors'][skin['inverseBindMatrices']]; v=d['bufferViews'][a['bufferView']]
    start=v['byteOffset']; length=v['byteLength']; old=bytes(b[start:start+length]); b[start:start+length]=b'\0'*length
    identity=struct.pack('<16f',1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.)
    v['byteOffset']=len(b); v['byteLength']=length+add*64; a['count']+=add; b.extend(old+identity*add)
    d['buffers'][0]['byteLength']=len(b); write_glb(out,d,b)


def guards(issued,engine,room,source,flat,ref,bo):
    room.mkdir(exist_ok=True,parents=True); errors={}
    core='invalid_skeletal_glb'; unsupported='unsupported_skeletal_snapshot'
    deny=room/'never.rig.scene.json'; held=room/'occupied.rig.scene.json'; owner=b'known existing owner bytes\n'; held.write_bytes(owner)
    wide=room/'real-64-joint-66-node-two-roots.glb'; capped(source,wide)
    d,_=contents(wide); assert len(d['nodes'])==66 and len(d['skins'][0]['joints'])==64
    complete=room/'real-64-joint-66-node-two-roots.rig.scene.json'; p=good(pack(engine,wide,complete))
    assert p['joints']==64 and p['mesh_root_order']==[2,0] and p['vertices']==18
    out=room/'64-joint-mantle.scene.json'; good(sample(engine,complete,TURN,'--time',1.,out))
    assert out.read_bytes()==(ref/f'{TURN}-pose3.scene.json').read_bytes()
    anim=room/'64-joint-mantle.png'; work=good(play(engine,complete,TURN,anim)); assert work['work']['bind_rows_validated']==64
    assert anim.read_bytes()==(ref/(TURN+'.png')).read_bytes()
    exact_load=room/'64-joint-extracted.glb'; good(run(engine,'export-external-rig','--scene',complete,'--out',exact_load))
    assert exact_load.read_bytes()==wide.read_bytes()
    flat65=room/'real-65-node-one-root.glb'; capped(flat,flat65)
    p=good(pack(engine,flat65,room/'real-65-node-one-root.rig.scene.json')); assert 'mesh_root_order' not in p and p['joints']==64
    d,bin=contents(flat65); d['nodes'].append({'name':'unclaimed 66th node on old shape'})
    invalid_single=room/'one-root-66-must-refuse.glb'; write_glb(invalid_single,d,bin)
    errors['single-root-does-not-gain-extra-node']=refused(pack(engine,invalid_single,deny),unsupported,'scene')
    def roots(d):return d['scenes'][0]['nodes']
    def prim(d,i):return d['meshes'][i]['primitives'][0]
    def combined(d,b):
        for i in (0,1):d['accessors'][prim(d,i)['attributes']['POSITION']]['count']=20_000
    mutations=[
        ('duplicate-root',source,lambda d,b:roots(d).__setitem__(2,2),core,'scenes.nodes'),
        ('missing-root',source,lambda d,b:roots(d).pop(),unsupported,'scene'),
        ('no-skeleton-root',source,lambda d,b:roots(d).__setitem__(1,3),core,'scenes.nodes'),
        ('joint-root-alias',source,lambda d,b:roots(d).__setitem__(2,3),core,'scenes.nodes'),
        ('invalid-node-root-index',source,lambda d,b:roots(d).__setitem__(2,100),core,'scenes.nodes'),
        ('nested-mesh-root',source,lambda d,b:d['nodes'][1]['children'].append(0),core,'nodes.children'),
        ('mesh-root-has-child',source,lambda d,b:d['nodes'][2].update(children=[3]),unsupported,'nodes.mesh'),
        ('duplicate-mesh-reference',source,lambda d,b:d['nodes'][2].update(mesh=0),core,'nodes.mesh'),
        ('invalid-mesh-reference',source,lambda d,b:d['nodes'][2].update(mesh=2),unsupported,'nodes.mesh'),
        ('foreign-skin-index',source,lambda d,b:d['nodes'][0].update(skin=1),unsupported,'nodes.mesh'),
        ('second-skin',source,lambda d,b:d['skins'].append(d['skins'][0]),core,'JSON'),
        ('translated-root',source,lambda d,b:d['nodes'][0].update(translation=[0.125,0.,0.]),unsupported,'nodes.mesh'),
        ('rotated-root',source,lambda d,b:d['nodes'][0].update(rotation=[0.,0.,1.,0.]),unsupported,'nodes.mesh'),
        ('scaled-root',source,lambda d,b:d['nodes'][0].update(scale=[1.,2.,1.]),unsupported,'nodes.scale'),
        ('late-mesh-root-motion-target',source,lambda d,b:d['animations'][1]['channels'][0]['target'].update(node=0),core,'animations.target'),
        ('third-primitive-total',source,lambda d,b:d['meshes'][0]['primitives'].append(prim(d,0)),unsupported,'meshes'),
        ('third-mesh-total',source,lambda d,b:d['meshes'].append(d['meshes'][0]),core,'JSON'),
        ('part-accessor-alias',source,lambda d,b:prim(d,0)['attributes'].update(NORMAL=prim(d,1)['attributes']['NORMAL']),core,'NORMAL'),
        ('material-alias',source,lambda d,b:prim(d,0).update(material=1),core,'materials'),
        ('aggregate-declared-geometry',source,combined,'external_rig_budget','meshes'),
        ('illegal-65th-joint-same-containers',wide,lambda d,b:d['skins'][0]['joints'].append(2),core,'JSON'),
        ('illegal-67th-node',wide,lambda d,b:d['nodes'].append({'name':'unclaimed'}),core,'JSON')]
    for tag,template,edit,code,path in mutations:
        d,original=contents(template); bin=bytearray(original); edit(d,bin)
        a=room/(tag+'.glb'); write_glb(a,d,bin); prior=a.read_bytes()
        errors[tag]=refused(pack(engine,a,deny),code,path)
        assert not deny.exists() and a.read_bytes()==prior
        refused(pack(engine,a,held),'output_conflict','--out'); assert held.read_bytes()==owner
        if tag in ('duplicate-mesh-reference','late-mesh-root-motion-target'):
            fake=room/(tag+'.rig.scene.json'); fake.write_bytes(encoded(prior))
            native,anim,ex=(room/'never.scene.json',room/'never.png',room/'never.glb')
            refused(sample(engine,fake,TURN,'--key',1,native),code,path)
            refused(play(engine,fake,TURN,anim),code,path)
            refused(run(engine,'export-external-rig','--scene',fake,'--out',ex),code,path)
            assert not any(p.exists() for p in (native,anim,ex)) and fake.read_bytes()==encoded(prior)

    old_control=room/'legacy-direct-positive.glb'; legacy_weight_author(old_control,wide=False)
    args=('import-skeletal-snapshot','--asset',old_control,'--blend-two-weights','--key',1,'--out')
    a,b=room/'legacy-old.scene.json',room/'legacy-new.scene.json'
    old=good(run(issued,*args,a)); new=good(run(engine,*args,b)); assert same_receipt(old,new,'out') and a.read_bytes()==b.read_bytes()
    args=('import-skeletal-snapshot','--asset',source,'--key',1,'--out')
    a,b=room/'legacy-two-roots-old.scene.json',room/'legacy-two-roots-new.scene.json'
    old=refused(run(issued,*args,a),core,'JSON'); new=refused(run(engine,*args,b),core,'JSON')
    assert old==new and not a.exists() and not b.exists()
    errors['legacy-still-refuses-multiple-roots']=new
    if bo: errors['unchanged_original_bo_holdout']=audit_bo(engine,bo,room)
    return {'64_joint_boundary':{'nodes':66,'joints':64,'apng_sha256':sha((room/'64-joint-mantle.png').read_bytes())},'refusals':errors}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--issued',type=Path,required=True); p.add_argument('--work',type=Path,required=True)
    p.add_argument('--engine',type=Path,help='candidate engine; omit for frozen reference only')
    p.add_argument('--bo-holdout',type=Path); a=p.parse_args()
    issued=a.issued.resolve(); root=a.work.resolve(); prior=root/'frozen'; bo=a.bo_holdout.resolve() if a.bo_holdout else None
    reference=frozen(issued,prior,bo); receipt={'frozen':reference}
    if a.engine:
        engine=a.engine.resolve(); matched,source,flat=positive(issued,engine,root/'green',prior,reference)
        receipt.update(candidate_sha256=sha(engine.read_bytes()),matched=matched,guards=guards(issued,engine,root/'negative',source,flat,prior,bo))
    print(json.dumps(receipt,indent=2))

if __name__=='__main__': main()
