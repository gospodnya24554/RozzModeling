#!/usr/bin/env python3
"""Independent recipe/silhouette/rig witnesses for two bounded native creatures."""
import argparse
import copy
import hashlib
import itertools
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import zlib

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OLD='601be24fdf90b2b48b63ecc3a02583aae98f5bd2b53465de8018f864ec9321f8'
FAMILIES=('dune_runner','ridge_stalker')
SEEDS=(48291,81537)
LO=(-.48,-.10,-.83); HI=(.48,.76,.62); CELLS=(36,34,56)
W,H=237,151


def sha(b):return hashlib.sha256(b).hexdigest()


def dump(path,obj):path.write_text(json.dumps(obj,separators=(',',':'),allow_nan=False));return path


def rng(seed):
    n=seed
    while True:
        n=(n+0x9e3779b9)&0xffffffff
        z=((n^(n>>16))*0x85ebca6b)&0xffffffff
        z=((z^(z>>13))*0xc2b2ae35)&0xffffffff
        yield ((z^(z>>16))>>8)/16777216


def blueprint(family,seed,length,build,span,tail):
    r=family=='ridge_stalker'; it=rng(seed); u=[next(it)-.5 for k in range(7)]
    body_y=(.352 if r else .388)+.045*u[1]
    width=(.144 if r else .112)*(1+.23*build+.34*u[0]); depth=(.295 if r else .259)*(1+.13*u[2])
    height=(.119 if r else .112)*(1+.12*build+.14*u[4])
    root=(0.,body_y,-.035); head=(0.,body_y+(.048 if r else .090)+.034*u[3],.320+.034*u[2])
    points=[('root',None,root),('head',0,head)]; lobes=[]; legs=[]
    def ell(c,d):lobes.append(('ell',c,d,0.,0.))
    def tube(a,b,r0,r1):lobes.append(('tube',a,b,r0,r1))
    def node(n,parent,xyz): points.append((n,parent,xyz));return len(points)-1
    ell(root,(width,height,depth))
    ell((0.,body_y+.010,.126 if r else .114),(width*1.14,height*1.13,.151))
    ell((0.,body_y-.014,-.180),(width*.94,height*.93,.132))
    tube((0.,body_y+.018,.161),head,.081 if r else .069,.061 if r else .056)
    ell(head,((.078 if r else .058)*(1+.30*u[4]),.068 if r else .063,.105 if r else .083))
    ell((0.,head[1]-.024,head[2]+(.113 if r else .107)),(.045+.009*u[5],.032,.073 if r else .062))
    for side in (-1,1):
        ell((side*(.064 if r else .046),head[1]+.018,head[2]+.025),(.032,.033,.049))
        a=(side*(.059 if r else .044),head[1]+.037,head[2]-.014)
        b=(side*(.105 if r else .081),head[1]+(.124 if r else .144)+.043*u[5],head[2]-(.064 if r else .033))
        tube(a,b,.031 if r else .028,.024)
    if r:
        for k,z in enumerate((-.174,-.086,.008,.102)):
            y=body_y+height*(.73 if k==0 else .92)
            tube((0.,y,z),(.02*u[6],y+.068+.027*u[5],z-.051),.043,.024)
    stations=[-.207,0.,.192] if r else [-.183,.168]
    for station,z in enumerate(stations):
        front=station==len(stations)-1
        for k,side in enumerate((-1,1)):
            sign='R' if side<0 else 'L'
            hip=(side*width*.70,body_y-.048,z)
            knee=(side*(width*.70+.059*span),body_y*.52,z+(.061 if front else -.073)+.014*u[4])
            paw=(side*(width*.70+.103*span),.038,z+(.044 if front else -.056)+.014*u[5])
            i=node(f'hip{station+1}.{sign}',0,hip);j=node(f'knee{station+1}.{sign}',i,knee);a=node(f'paw{station+1}.{sign}',j,paw)
            legs.append((i,j,a))
            tube(hip,knee,(.068 if r else .071)*(1+.15*build),.040);tube(knee,paw,.044,.024)
            ell((paw[0],.027,paw[2]+.022),(.041,.032,.069 if r else .060))
    back=(0.,body_y+.006,-.260 if r else -.238); prev=back; parent=0
    for k in range(1,4):
        t=k/3; f=(.38 if r else .34)*tail
        tip=((.091+u[6]*.14)*t*t,body_y+.020+.083*t*t-.049*t,back[2]-f*t)
        i=node('tail'+str(k),parent,prev);tube(prev,tip,[.068,.048,.036][k-1],[.048,.036,.025][k-1]);parent=i;prev=tip
    return points,lobes,legs


def params(family='dune_runner',seed=48291,**kw):
    return dict(kind='creature',family=family,seed=seed,length=2.4,build=0.,limb_span=1.,tail_ratio=1.)|kw


def sdf(lobes,p):
    d=np.full(p.shape[:-1],100.,dtype='f8')
    for role,a,b,r0,r1 in lobes:
        a=np.array(a); b=np.array(b)
        if role=='ell':
            q=(np.linalg.norm((p-a)/b,axis=-1)-1)*min(b)
        else:
            ab=b-a; v=p-a; t=np.clip((v*ab).sum(-1)/(ab@ab),0,1)
            q=np.linalg.norm(v-t[...,None]*ab,axis=-1)-(r0+(r1-r0)*t)
        k=.024; blend=np.maximum(k-np.abs(d-q),0)/k
        d=np.minimum(d,q)-blend*blend*k*.25
    return d


def shape_recipe(g):return blueprint(g['family'],g['seed'],g['length'],g['build'],g['limb_span'],g['tail_ratio'])


def math_red(out):
    from scipy.ndimage import label
    grid=np.stack(np.meshgrid(*[np.linspace(a,b,n+1) for a,b,n in zip(LO,HI,CELLS)],indexing='ij'),axis=-1)
    proof={}
    for family in FAMILIES:
        for seed in SEEDS:
            g=params(family,seed); points,lobes,legs=shape_recipe(g)
            p=sdf(lobes,grid); field=p<0.;n=label(field)[1];assert n==1,(family,seed,n)
            assert all((p.take(i,axis=ax)>0).all() for ax,size in enumerate(CELLS) for i in [0,size])
            coords=grid[field]
            proof[f'{family}/{seed}']={'shape':g,'joint_blueprint_normalized':points,'leg_count':len(legs),
              'inside_lattice_samples':len(coords),'exactly_one_source_field_component':True,
              'source_field_centroid':coords.mean(0).tolist(),'source_body_fill_bbox':[coords.min(0).tolist(),coords.max(0).tolist()],
              'normalized_sample_bits_sha256':sha(field.tobytes())}
        p0=proof[f'{family}/{SEEDS[0]}'];p1=proof[f'{family}/{SEEDS[1]}']
        assert p0['normalized_sample_bits_sha256']!=p1['normalized_sample_bits_sha256'] and p0['joint_blueprint_normalized']!=p1['joint_blueprint_normalized']
    checks={}
    for family in FAMILIES:
        zero=params(family)
        def recipe(**ed):return shape_recipe(zero|ed)
        def delta(name,a,b):return abs(recipe(**{name:a})[1][0][2][0]-recipe(**{name:b})[1][0][2][0])
        assert delta('build',-1,1)>.045
        ll,_,legs_l=recipe(limb_span=.8);hh,_,legs_h=recipe(limb_span=1.2)
        width=lambda pts, leg: max(abs(pts[a][2][0]) for i,j,a in leg)
        assert width(hh,legs_h)-width(ll,legs_l)>.040
        lo_tail=recipe(tail_ratio=.8)[1][-1][2][2]; hi_tail=recipe(tail_ratio=1.2)[1][-1][2][2]; assert lo_tail-hi_tail>.13
        checks[family]={'full_build_width_component':delta('build',-1,1),'full_span_foot_width_component':width(hh,legs_h)-width(ll,legs_l),'full_tail_tip_z':lo_tail-hi_tail}
    assert proof['dune_runner/48291']['leg_count']==4 and proof['ridge_stalker/48291']['leg_count']==6
    dump(out,{'exact_profile_recipe_checks':proof,'analytic_control_responses':checks,'scope':'independent occupancy and anatomical skeleton analytic RED, not candidate output'});print(sha(out.read_bytes()),out)


def check_reach_and_profile_corners(out):
    from scipy.ndimage import label
    grid=np.stack(np.meshgrid(*[np.linspace(a,b,n+1) for a,b,n in zip(LO,HI,CELLS)],indexing='ij'),axis=-1)
    t=np.linspace(0,1,1001); d=.66; step=(t-d)/(1-d);step3=step*step*(3-2*step)
    results=[]
    for fam,seed in itertools.product(FAMILIES,(0,48291,81537,0xffffffff)):
        stride=.090 if fam=='dune_runner' else .080
        dz=np.where(t<d,stride*(d*.5-t),-stride*d*.5+stride*d*step3+(1-d)*stride*step*(1-step)*(2*step-1));dy=np.where(t<d,0.,.038*np.sin(np.pi*step)**2)
        path=np.stack((np.zeros_like(t),dy,dz),axis=1)
        for build,span,tail in itertools.product((-1.,1.),(.8,1.2),(.8,1.2)):
            points,lobes,legs=shape_recipe(params(fam,seed,build=build,limb_span=span,tail_ratio=tail))
            value=sdf(lobes,grid); n=label(value<0)[1]; outside=label(value>=0)[1]
            assert (n,outside)==(1,1),(fam,seed,build,span,tail,n,outside)
            assert all((value.take(i,axis=ax)>0).all() for ax,size in enumerate(CELLS) for i in [0,size])
            reach=[]
            for i,j,k in legs:
                h,b,f=[np.asarray(points[u][2]) for u in (i,j,k)]
                up=np.linalg.norm(b-h); lo=np.linalg.norm(f-b); d1=np.linalg.norm(f-h+path,axis=1)
                reach.append(float(min((up+lo-d1).min(),(d1-abs(up-lo)).min())))
            assert min(reach)>.002
            results.append({'family':fam,'seed':seed,'build':build,'limb_span':span,'tail_ratio':tail,
                            'field_inside_and_outside_connected':[n,outside],'min_reach_margin_normalized':min(reach)})
    dump(out,{'scope':'independent source fields and limb authored reach, not compiled candidate','cases':results,'steps_per_leg':1001});print(sha(out.read_bytes()),out)


def scene(geometry,position=(0,0,0),ground=False):
    obj={'id':'specimen','position':list(position),'geometry':geometry,
          'material':{'base_color':[.29,.43,.36],'roughness':.69,'metallic':.04}}
    world={'version':1,'camera':{'eye':[2.45,1.42,3.8],'target':[0,.56,-.1],'fov_y_deg':42},
           'light':{'direction':[-.55,.9,.42],'color':[1.,.93,.84],'intensity':3.3},'objects':[obj]}
    if ground:world['objects'].append({'id':'studio-ground','position':[0,-.08,0],
        'geometry':{'kind':'box','size':[12,.16,12]},'material':{'base_color':[.24,.26,.30],'roughness':.81,'metallic':0}})
    return world


def run(exe,*args,ok=True):
    p=subprocess.run([exe,*map(str,args)],capture_output=True,timeout=60)
    assert (p.returncode==0)==ok,(args,p.returncode,p.stdout,p.stderr)
    assert not (p.stderr if ok else p.stdout),(args,p.stdout,p.stderr)
    data=json.loads(p.stdout if ok else p.stderr);assert data['ok']==ok
    return data


def glb(file):
    raw=file.read_bytes(); magic,ver,n,jl,jtag=struct.unpack_from('<4sIII4s',raw)
    assert (magic,ver,n,jtag)==(b'glTF',2,len(raw),b'JSON')
    doc=json.loads(raw[20:20+jl]); bl,bt=struct.unpack_from('<I4s',raw,20+jl)
    assert bt==b'BIN\0' and bl+28+jl==len(raw)
    def ac(k):
        a=doc['accessors'][k]; b=doc['bufferViews'][a['bufferView']]
        dtype=np.dtype({5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']]);
        n={'SCALAR':1,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']]
        at=28+jl+b.get('byteOffset',0)+a.get('byteOffset',0)
        return np.ndarray((a['count'],n),dtype,buffer=raw,offset=at,strides=(b.get('byteStride',n*dtype.itemsize),dtype.itemsize)).copy()
    return doc,ac


def prim(doc,ac):
    p,=doc['meshes'][0]['primitives']; a=p['attributes']
    return ac(a['POSITION']),ac(a['NORMAL']),ac(p['indices']).reshape(-1,3)


def assert_skin(points,norms,faces):
    assert len(points)<16384 and len(faces)<32768 and len(points)>400 and len(faces)>1000
    assert np.isfinite(points).all() and np.max(np.abs(np.linalg.norm(norms.astype('f8'),axis=1)-1))<2e-6
    assert (faces.max()+1)==len(points) and np.unique(faces).size==len(points)
    t=points[faces].astype('f8'); areas=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]); assert np.min(np.sum(areas**2,axis=1))>0
    volume=np.einsum('ij,ij->i',t[:,0],np.cross(t[:,1],t[:,2])).sum()/6; assert volume>0.
    raw=np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]); edges,which,count=np.unique(np.sort(raw,axis=1),axis=0,return_counts=True,return_inverse=True)
    direction=np.where(raw[:,0]<raw[:,1],1,-1); signs=np.zeros(len(edges),dtype=int);np.add.at(signs,which,direction)
    assert (count==2).all() and (signs==0).all()
    link=np.arange(len(points));
    def found(i):
        while link[i]!=i:link[i]=link[link[i]];i=link[i]
        return i
    for a,b in edges:
        x,y=found(a),found(b);link[max(x,y)]=min(x,y)
    assert len({found(i) for i in range(len(points))})==1
    return {'vertices':len(points),'faces':len(faces),'edges':len(edges),'euler':len(points)-len(edges)+len(faces),'volume_m3':float(volume),
            'one_closed_oriented_connected_shell':True,'least_Y_m':float(points[:,1].min())}


def compare_blueprint(g,p,report):
    points,lobes,legs=shape_recipe(g); actual=report['rig']; assert actual['rig_kind']=='procedural_creature_v1'
    recipe=actual['recipe']; assert set(recipe)==set(g)-{'kind'}
    for key in ('family','seed'): assert recipe[key]==g[key]
    for key in ('length','build','limb_span','tail_ratio'): assert np.float32(recipe[key]).tobytes()==np.float32(g[key]).tobytes()
    j=actual['joints'];assert actual['legs']==len(legs) and actual['joint_count']==len(points)==len(j)
    shift=points[0][2][1]-j[0]['bind_head_object_m'][1]/g['length'];assert abs(shift)<.026, shift
    for i,((name,parent,pos),real) in enumerate(zip(points,j)):
        expect=(np.array(pos)-[0,shift,0])*g['length']
        assert real['name']==name and real['parent_index']==parent and real['index']==i
        assert np.max(np.abs(expect-np.array(real['bind_head_object_m'])))<3e-6,(name,expect,real)
    field=sdf(lobes,p.astype('f8')/g['length']+[0,shift,0]); error=float(np.max(np.abs(field)))
    assert error<.024,(g,error)
    return {'family':g['family'],'seed':g['seed'],'independent_named_bind_heads':len(j),'rig_leg_count':len(legs),
            'sampled_field_iso_max_error_normalized':error,'normalized_origin_shift_y':shift}


def png(exe,src,out,*options):
    run(exe,'render','--backend','cpu','--scene',src,'--width',W,'--height',H,'--out',out,*options)
    b=out.read_bytes(); assert b[:8]==b'\x89PNG\r\n\x1a\n'; at=8; chunks=[]
    while at<len(b):
        n,tag=struct.unpack_from('>I4s',b,at);data=b[at+8:at+8+n]
        assert zlib.crc32(tag+data)==struct.unpack_from('>I',b,at+8+n)[0]
        if tag==b'IHDR': assert struct.unpack('>IIBBBBB',data)==(W,H,8,2,0,0,0)
        if tag==b'IDAT':chunks.append(data)
        at+=12+n
    rows=zlib.decompress(b''.join(chunks)); assert len(rows)==H*(W*3+1)
    prior=bytearray(W*3); rgb=bytearray()
    for y in range(H):
        at=y*(W*3+1);f=rows[at];cur=bytearray()
        for i,v in enumerate(rows[at+1:at+1+W*3]):
            a=cur[i-3] if i>=3 else 0; d=prior[i]; c=prior[i-3] if i>=3 else 0
            if f==4:
                q=[abs(d-c),abs(a-c),abs(a+d-2*c)]; delta=(a,d,c)[q.index(min(q))]
            else:delta=(0,a,d,(a+d)//2)[f]
            cur.append((v+delta)&255)
        rgb.extend(cur);prior=cur
    return np.frombuffer(bytes(rgb),'u1').reshape(H,W,3)


def same_shape_after_similarity(a,b):
    from scipy.spatial import cKDTree
    a=a.astype('f8');b=b.astype('f8')
    a-=a.mean(0);b-=b.mean(0);a/=np.linalg.norm(a,axis=1).mean();b/=np.linalg.norm(b,axis=1).mean()
    index=cKDTree(b)
    for _ in range(10):
        _,idx=index.query(a);p=b[idx];u,s,vt=np.linalg.svd(a.T@p)
        rot=u@vt
        if np.linalg.det(rot)<0:u[:,-1]*=-1;rot=u@vt
        a=a@rot;a*=s.sum()/np.sum(a*a)
    return float((index.query(a)[0].mean()+cKDTree(a).query(b)[0].mean())*.5)


def quaternion(q):
    q=q/np.linalg.norm(q);x,y,z,w=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]],dtype='f8')


def anim_fit(file, bind_points, faces, head_count, recipe):
    doc,ac=glb(file); p,n,bf=prim(doc,ac)
    assert p.tobytes()==bind_points.tobytes() and np.array_equal(bf,faces)
    skin,=doc['skins']; clip,=doc['animations']; assert clip['name']=='Walk'
    bones=skin['joints']; assert len(bones)==head_count
    as_id={node:i for i,node in enumerate(bones)}; parents=[-1]*len(bones); nodes=doc['nodes']
    for j,key in enumerate(bones):
        for child in nodes[key].get('children',[]):parents[as_id[child]]=j
    assert parents[0]<0 and all(0<=p<i for i,p in enumerate(parents[1:],1))
    pos=np.array([nodes[i].get('translation',[0,0,0]) for i in bones],dtype='f8');rot=np.array([nodes[i].get('rotation',[0,0,0,1]) for i in bones],dtype='f8')
    first=clip['samplers'][0]['input']; times=ac(first).ravel(); assert len(times)>=9 and times[0]==0
    a=doc['meshes'][0]['primitives'][0]['attributes']; ids=ac(a['JOINTS_0']); weights=ac(a['WEIGHTS_0']);
    assert (np.max(np.abs(weights.sum(1)-1))<2e-6) and (weights>=0).all() and (ids.max()<len(bones))
    inverses=ac(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1).astype('f8'); rows={}
    for target in clip['channels']:
        s=clip['samplers'][target['sampler']]; key=target['target']; assert s['input']==first
        rows[as_id[key['node']],key['path']]=ac(s['output']).astype('f8')
    assert 0<np.max(np.abs(rows[0,'translation'][-1]-rows[0,'translation'][0]))
    assert len(rows)>=len(bones)-2
    points=[]; paws=[]; min_areas=[]
    for k in range(len(times)):
        links=[]
        for j,parent in enumerate(parents):
            local=np.eye(4);local[:3,:3]=quaternion(rows[j,'rotation'][k] if (j,'rotation') in rows else rot[j]);local[:3,3]=rows[j,'translation'][k] if (j,'translation') in rows else pos[j]
            links.append(local if parent<0 else links[parent]@local)
        worlds=np.array(links); skinning=(worlds@inverses)[ids]
        pp=np.sum((np.einsum('nvij,nj->nvi',skinning[:,:,:3,:3],p)+skinning[:,:,:3,3])*weights[:,:,None],axis=1)
        assert np.isfinite(pp).all();t=pp[faces]; area=np.min(np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1));assert area>1e-12,(recipe,k,area)
        min_areas.append(float(area));points.append(pp);paws.append([worlds[j,:3,3] for j,b in enumerate(bones) if nodes[b]['name'].startswith('paw')])
    travel=rows[0,'translation'][-1,2]-rows[0,'translation'][0,2]; expected=(.090 if recipe['family']=='dune_runner' else .080)*recipe['length']
    assert abs(travel-expected)<1e-6
    residual=np.linalg.norm(points[0]-(points[len(points)//2]-[0,0,travel*.5]),axis=1);assert np.count_nonzero(residual>.015)>120
    paw=np.array(paws); assert np.max(paw[:,:,1]-paw[0,:,1])>.03
    planted_y=paw[:,:,1].min(0);assert np.all((np.abs(paw[:,:,1]-planted_y[None,:])<2e-6).sum(0)>=3)
    return {'clip':clip['name'],'keys':len(times),'root_travel_m':float(travel),
            'all_exported_keys_finite_min_double_area_m2':min(min_areas),'declared_joints':len(bones),
            'free_moving_skin_rows_over_1_5cm':int(np.count_nonzero(residual>.015)),
            'paw_name_rows':paw.shape[1],'minmeasured_paw_target_y_m':planted_y.tolist(),
            'native_GLBFK_and_skinning':'independent float64 evaluator at every emitted key; not collision/support certificate'}


def actual(exe,old,work):
    previous={}
    for title in ('human','amberback'):
        src=ROOT/('examples/'+title+'.scene.json');x=work/(title+'-r134.glb');y=work/(title+'-candidate.glb')
        run(old,'export','--scene',src,'--out',x);run(exe,'export','--scene',src,'--out',y);assert x.read_bytes()==y.read_bytes()
        previous[title]=sha(x.read_bytes());x.unlink();y.unlink()
    for clip in ('walk','run'):
        src=ROOT/'examples/human.scene.json';x=work/(clip+'-r134.glb');y=work/(clip+'-candidate.glb')
        run(old,'export-animation','--scene',src,'--clip',clip,'--fps',24,'--out',x)
        run(exe,'export-animation','--scene',src,'--clip',clip,'--fps',24,'--out',y);assert x.read_bytes()==y.read_bytes()
        previous['human-'+clip]=sha(x.read_bytes());x.unlink();y.unlink()
    witnessed={}; points={};rgb={}
    empty=scene(params(),ground=True);empty['objects'].pop(0);empty=png(exe,dump(work/'only-ground.json',empty),work/'only-ground.png')
    for fam in FAMILIES:
        for seed in SEEDS:
            geo=params(fam,seed);name=f'{fam}-{seed}';path=dump(work/(name+'.json'),scene(geo)); dest=work/(name+'.glb')
            run(exe,'export','--scene',path,'--out',dest); repeat=work/'again.glb'; run(exe,'export','--scene',path,'--out',repeat)
            assert dest.read_bytes()==repeat.read_bytes()
            doc,ac=glb(dest); p,n,faces=prim(doc,ac)
            w=assert_skin(p,n,faces); report=run(exe,'inspect-rig','--scene',path,'--actor','specimen');w.update(compare_blueprint(geo,p,report))
            w['static_glb_sha256']=sha(dest.read_bytes());assert abs(w['least_Y_m'])<1e-6
            dest.unlink();repeat.unlink()
            t=dump(work/'shot.json',scene(geo,ground=True));aft=png(exe,t,work/'shot.png');assert np.any(aft!=empty,2).sum()>850
            again=png(exe,t,work/'shot-repeat.png'); assert np.array_equal(aft,again)
            w['visible_cpu_rgb_SHA']=sha(aft.tobytes());w['visible_with_ground_equal_light_pixels_changed']=int(np.any(aft!=empty,2).sum())
            points[(fam,seed)]=p;rgb[(fam,seed)]=aft
            if seed==SEEDS[0]:
                ani=work/'walk.glb';run(exe,'export-animation','--scene',path,'--actor','specimen','--clip','Walk','--fps',18,'--out',ani)
                w['walk']=anim_fit(ani,p,faces,report['rig']['joint_count'],geo);w['walk']['animated_glb_sha256']=sha(ani.read_bytes());ani.unlink()
                first=png(exe,t,work/'walk-start.png','--actor','specimen','--clip','Walk','--time',0)
                later=png(exe,t,work/'walk-test.png','--actor','specimen','--clip','Walk','--time',.44)
                w['walk']['distinct_actual_CPURGB_pixels_between_two_poses']=int(np.any(first!=later,2).sum());assert w['walk']['distinct_actual_CPURGB_pixels_between_two_poses']>180
            witnessed[name]=w
    variation={}
    for f in FAMILIES:
        a,b=[(f,s) for s in SEEDS]; d=same_shape_after_similarity(points[a],points[b]); diff=int(np.any(rgb[a]!=rgb[b],2).sum())
        assert d>.006 and diff>350,(f,d,diff)
        variation[f]={'mean_symmetric_cloud_residual_after_similarity_alignment':d,'same_view_actual_seed_RGB_pixels_changed':diff}
    families_d=same_shape_after_similarity(points[FAMILIES[0],SEEDS[0]],points[FAMILIES[1],SEEDS[0]])
    assert families_d>.05
    g=params(); original=dump(work/'input.json',scene(g));snap=original.read_bytes();
    out=work/'program.json'; script=work/'creature.rozz'; script.write_text('creature "specimen" { family: dune_runner, seed: 48291, length: 2.4m, build: 0, limb_span: 1, tail_ratio: 1, material: {base_color:[.29,.43,.36],roughness:.69,metallic:.04} }\n');
    run(exe,'apply','--preset','empty','--script',script,'--out',out)
    saved=json.loads(out.read_bytes()); assert saved['objects']==scene(g)['objects'] and original.read_bytes()==snap
    target=work/'reopened';target.mkdir(); saved_path=target/'program.json';out.rename(saved_path);original.unlink();script.unlink()
    atlas=target/'same.glb';run(exe,'export','--scene',saved_path,'--out',atlas)
    assert sha(atlas.read_bytes())==witnessed['dune_runner-48291']['static_glb_sha256']
    validations={}
    def bad(tag,geo,command):
        pos=([0,8.1,0] if tag=='placement' else [0,0,0]); s=dump(work/'bad.json',scene(geo,pos))
        suffix='.png' if command[0]=='render' else '.glb';d=work/('keep'+suffix);d.write_bytes(b'protected prior');absent=work/('no-file'+suffix)
        for dest in (d,absent):
            e=run(exe,*command,'--scene',s,'--out',dest,ok=False)['error'];assert not absent.exists() and d.read_bytes()==b'protected prior';validations[tag]=e
    for k,y in [('family','fictional_unbounded'),('seed',-1),('limb_span',1.21),('length',.7),('build',1.01),('tail_ratio',.7)]:
        bad(k,g|{k:y},['export']);assert validations[k]['code'] in ('invalid_json','invalid_range')
    bad('placement',g,['export']);assert validations['placement']['code']=='creature_precision'
    bad('unsupported-clip',g,['export-animation','--clip','Run']);assert validations['unsupported-clip']['code']=='creature_clip'
    bad('unsupported-time',g,['render','--clip','Walk','--time','2.1']);assert validations['unsupported-time']['code']=='creature_time'
    response={}
    for key,lo,hi in [('build',-1.,1.),('limb_span',.8,1.2),('tail_ratio',.8,1.2),('length',1.4,2.8)]:
        shapes=[]
        for x in (lo,hi):
            ref=g|{key:x}; s=dump(work/'parameter.json',scene(ref));q=work/'parameter.glb';run(exe,'export','--scene',s,'--out',q);gdoc,gac=glb(q);p,n,i=prim(gdoc,gac)
            settings=run(exe,'inspect-rig','--scene',s);w=compare_blueprint(ref,p,settings)
            shapes.append((p,w));q.unlink()
        p,q=([s[0] for s in shapes]);assert p.tobytes()!=q.tobytes()
        if key=='length':
            assert p.shape==q.shape and np.max(np.abs(q-2*p))<2e-6
        response[key]={'low_bounds_m':[p.min(0).tolist(),p.max(0).tolist()], 'high_bounds_m':[q.min(0).tolist(),q.max(0).tolist()], 'different_actual_P_and_predictable_rig_response':True}
    return {'issued_R134_legacy_exact':previous,'native_creatures':witnessed,'same_family_seed_non_similarity_variation':variation,
            'family_cloud_residual_after_alignment':families_d,'authored_control_responses':response,
            'script_retained_native_program_and_moved_source_free_reopen_exact':True,'refusals':validations}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--math-red',type=Path);p.add_argument('--corner-red',type=Path)
    p.add_argument('--exe',type=Path);p.add_argument('--old',type=Path);p.add_argument('--receipt',type=Path)
    args=p.parse_args()
    if args.math_red:
        assert not args.math_red.exists();math_red(args.math_red)
    if args.corner_red:
        assert not args.corner_red.exists();check_reach_and_profile_corners(args.corner_red)
    if args.exe:
        exe=args.exe.resolve();old=args.old.resolve();receipt=args.receipt.resolve()
        assert sha(old.read_bytes())==OLD and not receipt.exists()
        with tempfile.TemporaryDirectory(prefix='rozz-creature-',dir=receipt.parent) as temp:
            r={'exe_sha256':sha(exe.read_bytes()),'old_exe_sha256':OLD,'actual':actual(exe,old,Path(temp))}
        dump(receipt,r);print(sha(receipt.read_bytes()),receipt)


if __name__=='__main__':main()
