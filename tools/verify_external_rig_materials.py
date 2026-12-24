#!/usr/bin/env python3
"""Independent two-material hinged ribbon/fin GLB and authored phase oracle."""
import argparse
import base64
from copy import deepcopy
import json
from pathlib import Path
import struct

from verify_external_skin_pose import (Builder, add, compose, good, json_file, native_indices, native_rows, negate, refused, render, run, sha, times, world_words, write_glb)
from verify_external_rig_apng import apng
from fractions import Fraction
from verify_weighted_skin_pose import (
    AUTHORED_NORMAL, BIND_TURN, CHILD_T, INDICES, MATERIAL as RIBBON,
    POSITIONS, ROOT_T, SPINS, TIMES, WEIGHT_ROOT, child_spin, f32,
    inverse_bind_rows, pose_at, unit,
)

CLIP = 'RibbonAndFin'
FIN = {'baseColorFactor':[.78125,.3125,.09375,1.], 'roughnessFactor':.6875, 'metallicFactor':.125}
FIN_NORMAL = (0.,0.,1.)
FIN_P = [(1.125,-.3125,.3125), (1.6875,-.3125,.3125), (1.625,.3125,.3125), (1.1875,.375,.3125)]
FIN_I = [0,1,2,0,2,3]


def expected_fin(time):
    if time in TIMES:
        k=TIMES.index(time)
        rt,ct=ROOT_T[k],CHILD_T[k]
        rotate=lambda v:child_spin(k,v)
    else:
        assert time==.625
        # Midpoint of q1=(.5,.5,.5,.5),q2=(-.5,.5,.5,.5) is
        # (0,1,1,1)/sqrt(3), after factoring out the encoded Rz(pi) bind.
        rt=tuple((a+b)*.5 for a,b in zip(ROOT_T[1],ROOT_T[2],strict=True))
        ct=tuple((a+b)*.5 for a,b in zip(CHILD_T[1],CHILD_T[2],strict=True))
        def rotate(v):
            x,y,z=v
            return ((-x-2*y+2*z)/3,(2*x+y+2*z)/3,(-2*x+2*y+z)/3)
    bind=add(ROOT_T[0],CHILD_T[0]); posed=add(rt,ct)
    return [tuple(map(f32,add(posed,rotate(add(p,negate(bind)))))) for p in FIN_P], [tuple(map(f32,rotate(FIN_NORMAL)))]*4


def source(path, which='both', *, material_order=(1,0), repeats=1):
    """Two authored bodies with independent local indices and active weight slots.

    Vertex repetition is for boundary tests only; default real proof has 14V.
    """
    build=Builder()
    surfaces=[]
    if which in ('both','ribbon'):
        joint=[]; weight=[]
        for i,w in enumerate(WEIGHT_ROOT):
            a,z=(1,3) if i%2 else (0,2)
            row_j=[0]*4; row_w=[0.]*4
            if w:
                row_j[a]=1; row_w[a]=w
            if w<1.:
                row_j[z]=0; row_w[z]=1.-w
            joint.append(tuple(row_j)); weight.append(tuple(row_w))
        surfaces.append((POSITIONS,[AUTHORED_NORMAL]*len(POSITIONS),INDICES,joint,weight,RIBBON))
    if which in ('both','fin'):
        # The fin uses only child skin slot 0, with active weight in lane 3.
        surfaces.append((FIN_P,[FIN_NORMAL]*4,FIN_I,[(0,)*4]*4,[(0.,0.,0.,1.)]*4,FIN))
    materials=[FIN,RIBBON] if which=='both' else [surfaces[0][-1]]
    doc={'asset':{'version':'2.0','generator':'Independent colored linkage authoring oracle'}, 'scene':0,
         'scenes':[{'nodes':[0,1]}],
         'nodes':[{'mesh':0,'skin':0,'name':'Ribbon and fin'},
                  {'name':'external root','translation':ROOT_T[0],'children':[2]},
                  {'name':'external hinge','translation':CHILD_T[0],'rotation':BIND_TURN}],
         'materials':[{'pbrMetallicRoughness':deepcopy(m),'alphaMode':'OPAQUE'} for m in materials]}
    primitives=[]
    for i,(p,n,ix,j,w,_) in enumerate(surfaces):
        nn=len(p)
        attrs={'POSITION':build.rows(tuple(p)*repeats,'VEC3',target=34962,bounds=True),
               'NORMAL':build.rows(tuple(n)*repeats,'VEC3',target=34962),
               'JOINTS_0':build.rows(tuple(j)*repeats,'VEC4',5121,34962),
               'WEIGHTS_0':build.rows(tuple(w)*repeats,'VEC4',target=34962)}
        index=build.rows([(k+nn*r,) for r in range(repeats) for k in ix],'SCALAR',5123,34963)
        primitives.append({'attributes':attrs,'indices':index,'material':material_order[i] if which=='both' else 0,'mode':4})
    doc['meshes']=[{'primitives':primitives}]
    doc['skins']=[{'skeleton':1,'joints':[2,1],'inverseBindMatrices':build.rows(inverse_bind_rows(),'MAT4')}]
    timeline=build.rows([(v,) for v in TIMES],'SCALAR',bounds=True)
    tracks=((1,'translation',ROOT_T),(2,'translation',CHILD_T),(2,'rotation',[compose(q,BIND_TURN) for q in SPINS]))
    samplers=[]; channels=[]
    for node,kind,values in tracks:
        channels.append({'sampler':len(samplers),'target':{'node':node,'path':kind}})
        samplers.append({'input':timeline,'output':build.rows(values,'VEC4' if kind=='rotation' else 'VEC3'),'interpolation':'LINEAR'})
    doc['animations']=[{'name':CLIP,'samplers':samplers,'channels':channels}]
    build.write(doc,path)

SOURCE_SHA = 'a247cd093404a5b1350c8c40d7e09512dbb36a9229d30a89bba9f2d7e29052d7'
TWO = {'primitives':2,'material_order':[1,0]}
CAMERA = {'eye':[2.675,2.155,4.25], 'target':[.45,.42,.25], 'fov_y_deg':40.}
LIGHT = {'direction':[.31,.72,.52], 'color':[.89,.96,1.], 'intensity':3.}


def expected_ribbon(time):
    if time in TIMES:
        return pose_at(TIMES.index(time))
    assert time==.625
    f = Fraction
    bind_root=tuple(map(f,ROOT_T[0])); bind_child=add(bind_root,tuple(map(f,CHILD_T[0])))
    root=times(add(tuple(map(f,ROOT_T[1])),tuple(map(f,ROOT_T[2]))),f(1,2))
    child=add(root,times(add(tuple(map(f,CHILD_T[1])),tuple(map(f,CHILD_T[2]))),f(1,2)))
    def rot(p):
        x,y,z=p
        return ((-x-2*y+2*z)/3,(2*x+y+2*z)/3,(-2*x+2*y+z)/3)
    n=tuple(map(f,AUTHORED_NORMAL)); nr=rot(n)
    p_out=[]; n_out=[]
    for pp,w in zip(POSITIONS,WEIGHT_ROOT,strict=True):
        p=tuple(map(f,pp)); w=f(w)
        pa=add(root,add(p,negate(bind_root))); pb=add(child,rot(add(p,negate(bind_child))))
        p_out.append(tuple(f32(float(v)) for v in add(times(pa,w),times(pb,1-w))))
        n_out.append(tuple(map(f32,unit(tuple(map(float,add(times(n,w),times(nr,1-w))))))))
    return p_out,n_out


def independent_scene(time):
    objects=[]
    for id, (p,n), indices, factor in [('ribbon',expected_ribbon(time),INDICES,RIBBON),('fin',expected_fin(time),FIN_I,FIN)]:
        objects.append(dict(id=id,position=[0,0,0],geometry=dict(kind='mesh',positions=p,normals=n,indices=indices),
                            material=dict(base_color=factor['baseColorFactor'][:3],roughness=factor['roughnessFactor'],metallic=factor['metallicFactor'])))
    return dict(version=1,camera=CAMERA,light=LIGHT,objects=objects)


def fields(obj):
    g=obj['geometry']
    assert not g.get('uv') and not any('texture' in k for k in obj)
    return (world_words([add(p,obj['position']) for p in native_rows(g['positions'],3)]),
            world_words(native_rows(g['normals'],3)),list(native_indices(g['indices'])),obj['material'])


def sample(engine,path,time,out):
    return good(run(engine,'sample-external-rig','--scene',path,'--time',time,'--out',out))


def validate_two(reply):
    assert {k:reply.get(k) for k in TWO}==TWO
    assert (reply['animation'],reply['keys'],reply['joints'],reply['vertices'],reply['triangles'],reply['blended_vertices'])==(CLIP,3,2,14,10,6)


def frozen(engine,room,asset):
    out=room/'no.rig.scene.json'
    prior=room/'held.rig.scene.json'; prior.write_bytes(b'owner destination')
    red = refused(run(engine,'import-external-rig','--asset',asset,'--out',out),'invalid_skeletal_glb','JSON')
    refused(run(engine,'import-external-rig','--asset',asset,'--out',prior),'output_conflict','--out')
    assert not out.exists() and prior.read_bytes()==b'owner destination'
    controls=[]
    for part in ('ribbon','fin'):
        path=room/(part+'.glb'); package=room/(part+'.rig.scene.json')
        source(path,part)
        answer=good(run(engine,'import-external-rig','--asset',path,'--out',package))
        assert 'primitives' not in answer and 'material_order' not in answer
        controls.append(package)
    for label,time in [('key',.375),('middle',.625)]:
        expected=independent_scene(time)
        for i, p in enumerate(controls):
            out=room/f'{p.stem}-{label}.scene.json'
            sample(engine,p,time,out)
            obj,=json.loads(out.read_bytes())['objects']
            assert fields(obj)==fields(expected['objects'][i])
    return red,controls


def mutated(raw,folder):
    count=struct.unpack_from('<I',raw,12)[0]
    meta=json.loads(raw[20:20+count]); bin=raw[28+count:]
    def save(name,defect,code,path):
        d=deepcopy(meta); prim=d['meshes'][0]['primitives'];defect(d,prim)
        out=folder/(name+'.glb'); write_glb(out,d,bin)
        return out,code,path
    # The current 1 MiB physical cap precludes a real dense 32k-vertex
    # attribute payload. Deliberately test declared *logical* overages
    # separately from malformed/out-of-range views.
    def over(attribute,count):
        def change(d,p):
            for prim in p:
                i=prim[attribute] if attribute=='indices' else prim['attributes'][attribute]
                d['accessors'][i]['count']=count
        return change
    candidates=[
        ('aliased material',lambda d,p:p[1].update(material=1),'invalid_skeletal_glb','materials'),
        ('other alpha',lambda d,p:d['materials'][0].update(alphaMode='BLEND'),'unsupported_skeletal_snapshot','materials'),
        ('other color attr',lambda d,p:p[1]['attributes'].update(COLOR_0=p[1]['attributes']['NORMAL']),'invalid_skeletal_glb','JSON'),
        ('other UV attr',lambda d,p:p[1]['attributes'].update(TEXCOORD_0=p[1]['attributes']['NORMAL']),'invalid_skeletal_glb','JSON'),
        ('other view alias',lambda d,p:p[1]['attributes'].update(NORMAL=p[0]['attributes']['NORMAL']),'invalid_skeletal_glb','NORMAL'),
        ('vertices aggregate',over('POSITION',20_000),'external_rig_budget','meshes'),
        ('triangles aggregate',over('indices',100_002),'external_rig_budget','meshes'),
        ('third primitive',lambda d,p:p.append(p[-1]),'invalid_skeletal_glb','JSON'),
    ]
    for case in candidates:
        yield save(*case)
    # Genuine late bad data in the *second* body, before rendering or publishing.
    target=meta['meshes'][0]['primitives'][1]['attributes']['NORMAL']
    access=meta['accessors'][target]; view=meta['bufferViews'][access['bufferView']]
    offset=view.get('byteOffset',0)+access.get('byteOffset',0)
    bad=bytearray(bin); struct.pack_into('<I',bad,offset,0x7fc00000)
    path=folder/'NaN authored fin.glb'; write_glb(path,meta,bad)
    yield path,'invalid_skeletal_glb','mesh attributes'


def candidate(engine,issued,room,asset,controls):
    orig=asset.read_bytes()
    imported=room/'new.rig.scene.json'
    validate_two(good(run(engine,'import-external-rig','--asset',asset,'--out',imported)))
    assert base64.b64decode(json.loads(imported.read_bytes())['glb_base64'],validate=True)==orig
    portable=room/'only project'; portable.mkdir()
    saved=portable/'new.rig.scene.json'; imported.rename(saved); asset.unlink()
    parsed={}
    for label,k in [('key',.375),('middle',.625)]:
        out=portable/f'{label}.scene.json'
        if label=='key':
            answer=good(run(engine,'sample-external-rig','--scene',saved,'--key',1,'--out',out))
        else:
            answer=sample(engine,saved,k,out)
        validate_two(answer)
        doc=json.loads(out.read_bytes()); assert [x['id'] for x in doc['objects']]==['skeletal-snapshot-1','skeletal-snapshot-2']
        assert [fields(x) for x in doc['objects']]==[fields(x) for x in independent_scene(k)['objects']]
        expected=independent_scene(k)
        doc['camera']=CAMERA; doc['light']=LIGHT
        fixed=portable/f'{label} fixed.scene.json'; json_file(fixed,doc)
        expected_path=portable/f'{label} math.scene.json'; json_file(expected_path,expected)
        actual=render(engine,fixed,portable/f'{label} fixed.png')
        math=render(issued,expected_path,portable/f'{label} math.png')
        assert actual==math
        negative={}
        for variant in ('swap','flatten','omit fin','omit ribbon'):
            alternative=deepcopy(expected); a,b=alternative['objects']
            if variant=='swap': a['material'],b['material']=b['material'],a['material']
            if variant=='flatten': b['material']=a['material']
            if variant.startswith('omit'): alternative['objects'].remove(b if variant=='omit fin' else a)
            control=portable/f'{label} {variant}.scene.json'; json_file(control,alternative)
            negative[variant]=render(issued,control,portable/f'{label} {variant}.png')
        assert len(set([actual,*negative.values()]))==5
        parsed[label]=dict(pixel_sha=actual,controls=negative)
    extracted=portable/'original extracted.glb'
    validate_two(good(run(engine,'export-external-rig','--scene',saved,'--out',extracted)))
    assert extracted.read_bytes()==orig
    anim=portable/'two-material motion.png'
    receipt=good(run(engine,'play-external-rig','--scene',saved,'--fps',8,'--width',195,'--height',153,'--out',anim))
    validate_two(receipt)
    times_grid=[i/8 for i in range(8)]
    assert receipt['times_seconds']==times_grid and receipt['work']['profile_parses']==1 and receipt['work']['renderers']==1
    assert [receipt['work'][k] for k in ['timeline_rows_validated','track_rows_validated','vertex_rows_validated','bind_rows_validated','index_rows_validated']]==[3,9,14,2,30]
    controls_rgb=[]
    for i, t in enumerate(times_grid):
        combined={}
        for j, p in enumerate(controls):
            out=portable/f'frozen pose {i} part {j}.scene.json';source_control=sample(issued,p,t,out)
            d=json.loads(out.read_bytes());d['objects'][0]['id']=f'control-{j}'
            if j: combined['objects']+=d['objects']
            else: combined=d
            if t==.375 or t==.625:
                newest=portable/f'legacy candidate {i}-{j}.scene.json'; reply=sample(engine,p,t,newest)
                assert newest.read_bytes()==out.read_bytes()
                assert {k:v for k,v in reply.items() if k!='out'}=={k:v for k,v in source_control.items() if k!='out'}
        combined['camera']=receipt['camera']; combined['light']=receipt['light']
        file=portable/f'assembled native {i}.scene.json'; json_file(file,combined)
        controls_rgb.append(render(issued,file,portable/f'assembled native {i}.png'))
    assert apng(anim,195,153,8)==controls_rgb and len(set(controls_rgb))==8

    hostile=room/'closed role controls'; hostile.mkdir()
    refused_codes={}
    absent=hostile/'no output.rig.scene.json'
    existing=hostile/'prior.rig.scene.json'; existing.write_bytes(b'retain old leaf')
    for bad,code,path in mutated(orig,hostile):
        refused_codes[bad.stem]=refused(run(engine,'import-external-rig','--asset',bad,'--out',absent),code,path)['code']
        refused(run(engine,'import-external-rig','--asset',bad,'--out',existing),'output_conflict','--out')
        assert not absent.exists() and existing.read_bytes()==b'retain old leaf'
    static_bad=refused(run(issued,'import-skeletal-snapshot','--asset',extracted,'--key',0,'--out',hostile/'prior-static.scene.json'),
                       'invalid_skeletal_glb','JSON')
    assert static_bad==refused(run(engine,'import-skeletal-snapshot','--asset',extracted,'--key',0,'--out',hostile/'candidate-static.scene.json'),
                               'invalid_skeletal_glb','JSON')
    return dict(sample=parsed,apng_sha=sha(anim.read_bytes()),apng_frames=controls_rgb,legacy_exact=True,
                rejected=refused_codes,original_glb_sha=sha(orig),package_bytes=saved.stat().st_size)


def main():
    if not __debug__:
        raise SystemExit('run without Python optimization')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--issued',type=Path,required=True,help='frozen R116')
    p.add_argument('--engine',type=Path,help='candidate or only run the frozen red')
    p.add_argument('--work',type=Path,required=True,help='fresh scratch directory')
    a=p.parse_args();root=a.work.resolve();root.mkdir()
    asset=root/'authored ribbon and fin.glb'; source(asset)
    assert sha(asset.read_bytes())==SOURCE_SHA
    red,controls=frozen(a.issued.resolve(),root,asset)
    result=dict(source_sha=SOURCE_SHA,frozen_red=red)
    if a.engine:
        result['candidate']=candidate(a.engine.resolve(),a.issued.resolve(),root,asset,controls)
    print(json.dumps(result,sort_keys=True))


if __name__=='__main__': main()
