#!/usr/bin/env python3
"""Independent two-seed Island slope, topology, root, and native RGB/raw-depth replay.

Use a new proof directory. NumPy and Pillow are for this external proof only.
"""
from base64 import b64encode
import argparse
import copy
import hashlib
import json
from math import tan, radians
from pathlib import Path
import struct
import subprocess
import numpy as np
from PIL import Image

OLD_ELF='da4da466c7376f8712e191d0f90796e67c62ec14514ac6c02a0039936f9e8f60'
RAW_REFERENCE='f0a80807f1924a34846b7fbd5e17f15282e53a26a60d5bcd9e89e02b362f4309'
SEEDS=(48291,73129)
R=132
F32=np.float32
LOCK_NODATA_MIN=F32(0.)
DEG=32.
PASSES=8
HEIGHT_ABS=2e-7
NORMAL_ABS=2e-6
PALM_Y_ABS=2e-6
EXTRA_F64_SUM=1e-9


def sha(x):return hashlib.sha256(x.read_bytes() if isinstance(x,Path) else x).hexdigest()

def dump(p,data):
    with p.open('x') as out:json.dump(data,out,sort_keys=True,allow_nan=False,indent=2);out.write('\n')


def read_glb(p):
    b=p.read_bytes();assert struct.unpack_from('<4sII',b)==(b'glTF',2,len(b));jn,jt=struct.unpack_from('<I4s',b,12)
    bn,bt=struct.unpack_from('<I4s',b,20+jn);assert jt==b'JSON' and bt==b'BIN\0' and 28+jn+bn==len(b)
    doc=json.loads(b[20:20+jn]);raw=b[28+jn:];
    def accessor(i):
        a=doc['accessors'][i];v=doc['bufferViews'][a['bufferView']];component={5126:'<f4',5125:'<u4',5123:'<u2'}[a['componentType']]
        width={'VEC3':3,'SCALAR':1}[a['type']];assert not a.get('normalized') and v.get('buffer',0)==0
        s=np.dtype(component).itemsize;start=v.get('byteOffset',0)+a.get('byteOffset',0);stride=v.get('byteStride',s*width)
        n=a['count'];assert (n-1)*stride+width*s+start<=len(raw)
        return np.ndarray((n,width),component,buffer=raw,offset=start,strides=(stride,s)).copy()
    m=[]
    for i,node in enumerate(doc['nodes']):
        assert node=={'mesh':i};[q]=doc['meshes'][i]['primitives'];a=q['attributes'];assert set(a)=={'POSITION','NORMAL'}
        material=doc['materials'][q['material']];assert not material.get('doubleSided')
        mat=material['pbrMetallicRoughness'];assert mat['baseColorFactor'][-1]==1.
        f=np.asarray([*mat['baseColorFactor'][:3],mat['roughnessFactor'],mat['metallicFactor']],dtype='<f4')
        pos,nrm,ix=accessor(a['POSITION']),accessor(a['NORMAL']),accessor(q['indices']).astype('<u4').reshape(-1,3)
        assert np.isfinite(pos).all() and np.isfinite(nrm).all() and (ix<len(pos)).all()
        m.append((pos,nrm,ix,f))
    return m


def faces(side):
    k=np.arange(side*side,dtype='<u4').reshape(side,side)[:-1,:-1].ravel()
    return np.stack([k,k+side,k+1,k+1,k+side,k+side+1],axis=1).reshape(-1,3)


def sheet(meshes,n,palms):
    zone=meshes[:-(4 if palms else 1)]
    x=np.unique(np.concatenate([m[0][:,0] for m in zone]));z=np.unique(np.concatenate([m[0][:,2] for m in zone]));s=n+1
    assert len(x)==len(z)==s and (np.diff(x)>0).all() and (np.diff(z)>0).all()
    y=np.zeros((s,s),dtype='<f4');normal=np.zeros((s,s,3),dtype='<f4');seen=np.zeros((s,s),dtype=np.uint8)
    ff=[];duplicates=0
    for p,q,idx,mat in zone:
        cx=np.searchsorted(x,p[:,0]);cz=np.searchsorted(z,p[:,2]);assert np.array_equal(x[cx].view('<u4'),p[:,0].view('<u4')) and np.array_equal(z[cz].view('<u4'),p[:,2].view('<u4'))
        assert len(np.unique(cz*s+cx))==len(p)
        repeat=seen[cz,cx]!=0;duplicates+=int(repeat.sum())
        assert np.array_equal(y[cz[repeat],cx[repeat]].view('<u4'),p[repeat,1].view('<u4'))
        assert np.array_equal(normal[cz[repeat],cx[repeat]].view('<u4'),q[repeat].view('<u4'))
        y[cz,cx]=p[:,1];normal[cz,cx]=q;seen[cz,cx]+=1
        ff.append((cz*s+cx)[idx])
    assert np.min(seen)>0 and sum(len(q) for q in ff)==2*n*n
    canonical=faces(s).astype('<u4');candidate=np.concatenate(ff).astype('<u4');
    order=lambda f:f[np.lexsort((f[:,2],f[:,1],f[:,0]))]
    assert np.array_equal(order(candidate),order(canonical))
    return {'x':x,'z':z,'y':y,'normals':normal,'faces':ff,'canonical_faces':canonical,
            'material_part_sizes':[len(q) for q in ff], 'material_duplicate_exact_rows':duplicates}


def valid_edges(y,x,z):
    side=y.shape[0];assert y.shape==(side,side) and len(x)==len(z)==side
    locked=y<=LOCK_NODATA_MIN
    locked[[0,-1],:]=True;locked[:,[0,-1]]=True
    owners,targets,metres=[],[],[]
    for iz,ix in np.ndindex(y.shape):
        if locked[iz,ix]:continue
        for zz,xx,L in ((iz,ix+1,x[ix+1]-x[ix]),(iz+1,ix,z[iz+1]-z[iz])):
            if locked[zz,xx]:continue
            owners.append(iz*side+ix);targets.append(zz*side+xx);metres.append(L)
    return locked.ravel(),np.asarray(owners,dtype=np.intp),np.asarray(targets,dtype=np.intp),np.asarray(metres,dtype=np.float64)


def evolve(y,x,z,talus,passes):
    # Operate on lists of undirected edges; no production code, random function
    # or height expression is called. Spacing is measured from emitted axes.
    lock,a,b,length=valid_edges(y,x.astype(float),z.astype(float));start=y.astype(float).ravel();h=start.copy()
    slope=tan(radians(talus));threshold=slope*length
    def metric(inp):return float(np.square(np.maximum(np.abs(inp[a]-inp[b])/length-slope,0.)).sum())
    energy=[metric(h)];steps=[]
    for _ in range(passes):
        difference=h[a]-h[b];flow=np.copysign(np.maximum(np.abs(difference)-threshold,0.)*.125,difference)
        ds=np.zeros_like(h);np.add.at(ds,np.stack([a,b],-1).ravel(),np.stack([-flow,+flow],-1).ravel())
        before=h;h=before+ds
        high=before.copy();low=before.copy()
        np.maximum.at(high,b,before[a]);np.maximum.at(high,a,before[b]);np.minimum.at(low,b,before[a]);np.minimum.at(low,a,before[b])
        assert ((h>=low-1e-12)&(h<=high+1e-12)).all() and np.array_equal(h[lock],start[lock])
        assert (h[~lock]>0.).all() and np.isfinite(h).all()
        steps.append(int(np.count_nonzero(flow)));energy.append(metric(h))
        assert energy[-1]<=energy[-2]+1e-10
    mass=float(np.sum(h-start,dtype=float));assert abs(mass)<=EXTRA_F64_SUM
    y1=h.astype('<f4');err=float(np.abs(y1-h).sum())
    stats={'fixed_rows':int(lock.sum()),'mutable_rows':int((~lock).sum()),'valid_edges':len(a),
           'effective_edge_transfers_by_iteration':steps,'squared_excess_world_slope_by_iteration':energy,
           'float64_mass_error_m_sum':mass,'actual_individual_f32_rounding_sum_bound_m':err,
           'source_minmax_f32_m':[float(start.min()),float(start.max())],
           'local_output_minmax_f32_m':[float(y1.min()),float(y1.max())],
           'changed_lattice_rows':int(np.count_nonzero(y1.view('<u4')!=y.ravel().view('<u4')))}
    return y1.reshape(y.shape),lock.reshape(y.shape),stats


def hand_cases():
    axis=np.arange(5,dtype='<f4')
    a=np.full((5,5),8.,dtype='<f4');a[1:-1,1:-1]=2.;a[2,2]=10.;a[2,3]=0.;a[3,3]=-.5
    b=a.copy();b[2,2]=7.375;b[1,2]=b[3,2]=b[2,1]=2.875
    c=b.copy();c[2,2]=6.0625;c[1,2]=c[3,2]=c[2,1]=3.3125
    p=np.full((5,5),2.,dtype='<f4');p[2,2]=2.5;p[2,3]=-.25
    s=np.ones((5,5),dtype='<f4');s[2,2]=4.
    got,_,_=evolve(a,axis,axis,45,1);actual,l,stats=evolve(a,axis,axis,45,2)
    assert np.array_equal(got.view('<u4'),b.view('<u4')) and np.array_equal(actual.view('<u4'),c.view('<u4'))
    assert np.array_equal(evolve(p,axis,axis,45,16)[0].view('<u4'),p.view('<u4'))
    assert np.array_equal(evolve(s,axis*4,axis*4,45,16)[0].view('<u4'),s.view('<u4'))
    assert a.sum()==b.sum()==c.sum() and l[2,3] and l[3,3]
    return {'ridge_source':a.tolist(),'ridge_pass_1':b.tolist(),'ridge_pass_2':c.tolist(),'paused_below_talus':p.tolist(),
           'paused_four_metre_spacing':s.tolist(),'grid_halfspace_proof':'each transfer coefficient is in [0,1/8] and max 4 neighbors, so center weight >=1/2; no one-step overshoot/new global extrema',
           'actual_hand_grid_stats':stats}


def normals_and_zones(world,volume,height):
    v=np.stack([np.broadcast_to(world['x'],volume.shape),volume,np.broadcast_to(world['z'][:,None],volume.shape)],axis=2).reshape(-1,3).astype('<f4');f=world['canonical_faces']
    t=v[f];p,q=t[:,1]-t[:,0],t[:,2]-t[:,0];cross=np.cross(p,q)
    assert (cross[:,1]>0.).all()
    ag=np.zeros_like(v);np.add.at(ag,f.ravel(),np.repeat(cross,3,axis=0));d=ag[:,0]*ag[:,0]+ag[:,1]*ag[:,1]+ag[:,2]*ag[:,2]
    ag*= (F32(1.)/np.sqrt(d))[:,None]
    hei=(t[:,0,1]+t[:,1,1]+t[:,2,1])/(F32(3.)*F32(height))
    sm=ag[:,1][f];norm=(sm[:,0]+sm[:,1]+sm[:,2])/F32(3.)
    ridge=F32(.67)*hei+F32(.33)*(F32(1.)-norm)
    zone=np.where(hei<F32(.049),0,np.where(ridge>F32(.51),3,np.where(hei>F32(.16),2,1)))
    return ag.reshape(*volume.shape,3),zone


def surface(h,x,z,px,pz):
    u=np.clip(np.searchsorted(x,px,side='right')-1,0,len(x)-2);v=np.clip(np.searchsorted(z,pz,side='right')-1,0,len(z)-2)
    fx=(px-x[u])/(x[u+1]-x[u]);fz=(pz-z[v])/(z[v+1]-z[v])
    a,b,c,d=h[v,u],h[v,u+1],h[v+1,u],h[v+1,u+1]
    return np.where(fx+fz<=1.,a*(1.-fx-fz)+b*fx+c*fz, d*(fx+fz-1.)+b*(1.-fz)+c*(1.-fx))


def random(seed,x,z):
    mask=(1<<32)-1; v=(seed ^ (x*0x9e3779b9) ^ (z*0x85ebca6b))&mask
    v=((v ^ (v>>16))*0x7feb352d)&mask;v=((v ^ (v>>15))*0x846ca68b)&mask
    return (v ^ (v>>16))>>8


def palm_ground(meshes,lattice,seed,g):
    n=g['palms'];assert n>0;trunk=meshes[-4][0];assert len(trunk)==38*n
    roots=trunk[::38];hh=np.float64(g['size'])*(.058+.057*np.asarray([random(seed,i,43)*2**-24 for i in range(n)]))
    ground=surface(lattice['y'],lattice['x'].astype(float),lattice['z'].astype(float),roots[:,0],roots[:,2]);
    err=abs(roots[:,1]+hh*.025-ground)
    assert (err<=PALM_Y_ABS).all(),err
    return roots,err


def invoke(binary,args,out=None,code=None):
    p=subprocess.run([binary,*map(str,args)],capture_output=True,timeout=80);ok=code is None
    if ok:
        assert p.returncode==0 and not p.stderr,(args,p.returncode,p.stdout[-1200:],p.stderr[-1200:])
        outdata=json.loads(p.stdout)
        if out is not None:assert out.is_file() and out.stat().st_size>0
    else:
        assert p.returncode!=0 and not p.stdout,(args,p.returncode,p.stdout[-1200:],p.stderr[-1200:])
        outdata=json.loads(p.stderr);assert outdata['error']['code']==code,(args,outdata)
        if out is not None:assert not out.exists()
    return outdata


def capture_base(binary,work):
    assert sha(binary)==OLD_ELF;src=Path(__file__).resolve().parents[1]/'examples/island.scene.json'
    orig=json.loads(src.read_bytes());result={};
    for seed in SEEDS:
        j=copy.deepcopy(orig);j['objects'][0]['geometry']['seed']=seed
        x=work/f'{seed}.scene.json';dump(x,j);y=work/f'{seed}.base.glb';z=work/f'{seed}.base.png'
        invoke(binary,('export','--scene',x,'--out',y),y)
        invoke(binary,('render','--scene',x,'--width',96,'--height',72,'--backend','cpu','--out',z),z)
        if seed==SEEDS[0]:assert sha(z)=='9e28af306924e73e7e57bc425b8156e518109864f8fa703f41fb3d2abec7f706'
        g=j['objects'][0]['geometry'];assert g['resolution']==R
        m=read_glb(y);w=sheet(m,R,g['palms']);before,old_err=palm_ground(m,w,seed,g)
        h,l,s=evolve(w['y'],w['x'],w['z'],DEG,PASSES)
        assert s['changed_lattice_rows']>0 and s['squared_excess_world_slope_by_iteration'][-1]<s['squared_excess_world_slope_by_iteration'][0]
        assert np.all(h.max()<=w['y'].max()) and np.all(h.min()>=w['y'].min())
        old_ground=surface(w['y'],w['x'].astype(float),w['z'].astype(float),before[:,0],before[:,2]);pred=surface(h,w['x'].astype(float),w['z'].astype(float),before[:,0],before[:,2]);
        result[str(seed)]={'base_glb_sha256':sha(y),'base_png_sha256':sha(z),'descriptor_sha256':sha(x),
          'old_terrain_welded_rows':int(w['y'].size),'old_split_duplication_rows':w['material_duplicate_exact_rows'],
          'oracle_local_height_f32le_sha256':sha(h.tobytes()),'old_palm_max_triangle_seating_error_m':float(old_err.max()),
          'old_palm_positions_with_predicted_surface_change':int((abs(pred-old_ground)>PALM_Y_ABS).sum()),
          'max_surface_shift_under_old_palm_m':float(abs(pred-old_ground).max()),'oracle_f64_and_f32':s}
    return result



def same_mesh(m,n):
    return all(np.array_equal(a.view('<u4'),b.view('<u4')) for a,b in zip(m,n,strict=True))


def recipes_and_actual_profiles(old,new,work):
    r=[];original=work/'48291.scene.json';source=json.loads(original.read_bytes())
    base_geom=source['objects'][0]['geometry'];orig_sha=sha(original)
    opts={"iterations":PASSES,"talus_degrees":int(DEG)}
    def selected(o=opts):
        x=copy.deepcopy(source);x['objects'][0]['geometry']['thermal_erosion']=o;return x
    def no(path,obj,typ,cli='render'):
        dump(path,obj);leaf=work/'expected-not-published.png'; previous=work/'previous.png'
        if not previous.exists():previous.write_bytes(b'old immutable destination')
        a=(cli,'--scene',path,'--width',96,'--height',72) if cli=='render' else (cli,'--scene',path)
        fresh=invoke(new,(*a,'--out',leaf),leaf,typ)
        occupied=invoke(new,(*a,'--out',previous),None,typ)
        assert previous.read_bytes()==b'old immutable destination'
        r.append({'name':path.stem,'typed':fresh['error'],'same_occupied_error':occupied['error']==fresh['error'], 'existing_destination_preserved':True, 'new_output_absent':True})
    for tag,obj,typ in [
          ('null',selected(None),'invalid_json'),('nested-array',selected([8,32]),'invalid_json'),
          ('unknown',selected({**opts,'rain':4}),'invalid_json'),('missing',selected({'iterations':8}),'invalid_json'),
          ('fractional',selected({**opts,'iterations':1.5}),'invalid_json'),('non-numeric',selected({**opts,'talus_degrees':'32'}),'invalid_json'),
          ('passes-zero',selected({**opts,'iterations':0}),'invalid_range'),('passes-over',selected({**opts,'iterations':17}),'invalid_range'),
          ('talus-below',selected({**opts,'talus_degrees':14.99}),'invalid_range'),('talus-above',selected({**opts,'talus_degrees':48.01}),'invalid_range'),
          ('wrong-version',dict(selected(),version=2),'unsupported_version')]:
        no(work/f'guard-{tag}.json',obj,typ)
    doc=selected();doc['objects'][0]['geometry']['resolution']=161;no(work/'guard-cap-161.json',doc,'budget_exceeded')
    doc=copy.deepcopy(source);doc['objects'][1]['geometry']['thermal_erosion']=opts;no(work/'guard-not-island.json',doc,'invalid_json')
    # Keep one tiny actual above-talus edge, but all intended updates round
    # away after a 4096 m Y translation. Preregistered independently.
    doc=selected({'iterations':1,'talus_degrees':15}); doc['objects'][0]['position'][1]=4096.
    doc['objects'][0]['geometry'].update(size=1.,height=.014508746846766472,palms=0)
    no(work/'guard-unrepresentable-world-delta.json',doc,'insufficient_precision')
    doc=selected({'iterations':16,'talus_degrees':15});doc['objects'][0]['geometry']['resolution']=160
    cap=work/'cap-160.scene.json';dump(cap,doc);out=work/'cap-160.png';cap_r=invoke(new,('render','--scene',cap,'--width',96,'--height',72,'--backend','cpu','--out',out),out)
    doc['objects'][0]['geometry'].pop('thermal_erosion');doc['objects'][0]['geometry']['resolution']=161
    x=work/'ordinary-161.scene.json';dump(x,doc);out=work/'ordinary-161.png';invoke(new,('render','--scene',x,'--width',96,'--height',72,'--out',out),out)
    enabled=work/'48291.on.scene.json';enable_geom=json.loads(enabled.read_bytes())['objects'][0]['geometry'];save_dir=work/'reopened-standalone';save_dir.mkdir()
    commands=work/'commands-on.json';newdoc=save_dir/'scene.json';
    dump(commands,{'version':1,'commands':[{'op':'modify_object','id':'island','geometry':enable_geom}]})
    invoke(new,('apply','--scene',original,'--commands',commands,'--out',newdoc),newdoc)
    reopened=save_dir/'render.png'; invoke(new,('render','--scene',newdoc,'--width',640,'--height',360,'--backend','cpu','--out',reopened),reopened)
    assert sha(reopened)==sha(work/'48291.on.png') and sha(original)==orig_sha
    assert json.loads(newdoc.read_bytes())['objects'][0]['geometry']['thermal_erosion']==opts
    remove=work/'commands-off.json';dump(remove,{'version':1,'commands':[{'op':'modify_object','id':'island','geometry':base_geom}]})
    removed=work/'without-option.scene.json';invoke(new,('apply','--scene',newdoc,'--commands',remove,'--out',removed),removed)
    assert 'thermal_erosion' not in json.loads(removed.read_bytes())['objects'][0]['geometry']
    restored=work/'restored-legacy.png';invoke(new,('render','--scene',removed,'--width',96,'--height',72,'--backend','cpu','--out',restored),restored)
    assert sha(restored)==sha(work/'48291.base.png')
    bad=work/'commands-invalid-after-light.json';failure=work/'no-command-publish.json';sentinel=work/'old-command-unchanged.json';sentinel.write_bytes(b'keep command destination');
    dump(bad,{'version':1,'commands':[{'op':'modify_object','id':'island','position':[1,0,0]},
                    {'op':'modify_object','id':'island','geometry':{**enable_geom,'thermal_erosion':{**opts,'iterations':17}}}]})
    failed=[]
    for output in (failure,sentinel):
        err=invoke(new,('apply','--scene',original,'--commands',bad,'--out',output),failure,'invalid_range')
        failed.append(err['error']);assert not failure.exists() and sentinel.read_bytes()==b'keep command destination' and sha(original)==orig_sha
    unsigned={}
    for name in ('old','new'):
        p=work/f'{name}-shore-foam.png';binary=old if name=='old' else new
        args=('trace','--scene',original,'--water-optics','ocean','--shore-foam','island','--width',20,'--height',14,'--samples',6,'--out',p)
        unsigned[name]=invoke(binary,args,p);assert unsigned[name]['shore_foam']['island']=='island'
    assert sha(work/'old-shore-foam.png')==sha(work/'new-shore-foam.png')
    # Trace reports process RSS and wall-clock stage times. Only those
    # measurements and the deliberately distinct path are not semantic.
    process_fields={'out','generation_ms','bvh_build_ms','render_ms','encode_ms','rss_bytes'}
    assert {k:v for k,v in unsigned['old'].items() if k not in process_fields}=={k:v for k,v in unsigned['new'].items() if k not in process_fields}
    leaf=work/'no-foam-publish.png'; guard=work/'foam-existing.png';guard.write_bytes(b'old foam destination');errors=[]
    for p in (leaf,guard):
        errors.append(invoke(new,('trace','--scene',enabled,'--water-optics','ocean','--shore-foam','island','--width',20,'--height',14,
                             '--samples',6,'--out',p),leaf,'unsupported_shore_foam')['error'])
        assert guard.read_bytes()==b'old foam destination'
    assert sha(original)==orig_sha
    return {'invalid_inputs':r,'valid_resolution_160_and_legacy_161':cap_r,'apply_save_reopen_png_sha256':sha(reopened),
            'remove_option_restores_actual_issued_png':sha(restored),'failed_command_batch_cases':failed,'source_sha256_preserved':orig_sha,
            'ordinary_shore_foam_exact_png_sha256':sha(work/'old-shore-foam.png'),'thermal_with_shore_foam_refusals':errors}


def reference_scene(source,meshes):
    scene=copy.deepcopy(source);scene['objects']=[]
    def enc(a,b):return b64encode(a.astype(b,copy=False).tobytes()).decode('ascii')
    for i,(p,n,ix,mat) in enumerate(meshes):
        assert len(p)<65536
        scene['objects'].append({'id':f'island_proof_{i}','position':[0,0,0],
           'geometry':{'kind':'mesh_compact','positions':enc(p,'<f4'),'normals':enc(n,'<f4'),'indices':'u16le:'+enc(ix,'<u2')},
           'material':{'base_color':mat[:3].tolist(),'roughness':float(mat[3]),'metallic':float(mat[4])}})
    return scene


def verify_candidate(old,new,ref,work,oracle,terrain_reference,atlas_reference):
    assert sha(old)==OLD_ELF and sha(ref)==RAW_REFERENCE
    result={}
    for seed in SEEDS:
        x=work/f'{seed}.scene.json';j=json.loads(x.read_bytes());g=j['objects'][0]['geometry'];previous=work/f'{seed}.base.glb'; w0=read_glb(previous);
        base_sheet=sheet(w0,R,g['palms']); h,lock,stats=evolve(base_sheet['y'],base_sheet['x'],base_sheet['z'],DEG,PASSES)
        assert sha(h.tobytes())==oracle[str(seed)]['oracle_local_height_f32le_sha256']
        old_root,_=palm_ground(w0,base_sheet,seed,g)
        old_faces=base_sheet['canonical_faces']
        # Legacy exact export/pixel bytes on the NEW integrated binary.
        for suffix,command,extra in [('glb','export',()),('png','render',('--width',96,'--height',72,'--backend','cpu'))]:
            p=work/f'{seed}.legacy-candidate.{suffix}'; invoke(new,(command,'--scene',x,*extra,'--out',p),p)
            assert sha(p)==sha(work/f'{seed}.base.{suffix}')
        q=copy.deepcopy(j);q['objects'][0]['geometry']['thermal_erosion']={'iterations':PASSES,'talus_degrees':int(DEG)}
        on=work/f'{seed}.on.scene.json'; dump(on,q);native=work/f'{seed}.on.glb'; repeat=work/f'{seed}.repeat.glb'
        for p in (native,repeat):invoke(new,('export','--scene',on,'--out',p),p)
        assert sha(native)==sha(repeat)
        w1=read_glb(native); s=sheet(w1,R,g['palms']); y=s['y']
        assert np.array_equal(s['x'].view('<u4'),base_sheet['x'].view('<u4'))
        assert np.array_equal(s['z'].view('<u4'),base_sheet['z'].view('<u4'))
        assert np.array_equal(s['canonical_faces'],old_faces) and np.array_equal(y[lock].view('<u4'),base_sheet['y'][lock].view('<u4'))
        assert np.array_equal(y.view('<u4'),h.view('<u4'))
        assert same_mesh(w0[-1],w1[-1]) # untouched native water mesh P/N/I and scalar material.
        norm,zones=normals_and_zones(s,y,g['height']);maxnorm=float(np.max(abs(norm-s['normals'])));assert maxnorm<=NORMAL_ABS
        group_ids=[i for i in range(4) if (zones==i).any()]; assert len(w0)==8 and len(w1)==len(group_ids)+4
        for i,k in enumerate(group_ids):
            assert np.array_equal(w0[k][3].view('<u4'),w1[i][3].view('<u4'))
            assert np.array_equal(old_faces[zones==k],s['faces'][i])
        root,nm=palm_ground(w1,s,seed,g)
        moved=int((np.max(np.abs(root-old_root),axis=1)>PALM_Y_ABS).sum());assert moved>0
        old_y=base_sheet['y']; 
        assert old_y.min()<=y.min()<=y.max()<=old_y.max()
        mass=float(np.sum(y.astype(float)-old_y.astype(float)));assert abs(mass)<=stats['actual_individual_f32_rounding_sum_bound_m']+EXTRA_F64_SUM
        edge_energy=stats['squared_excess_world_slope_by_iteration'];assert edge_energy[-1]<edge_energy[0]
        renders={}
        for variant,scene,mesh,descriptor in [('base',j,w0,x),('on',q,w1,on)]:
            tag=f'{seed}.{variant}';basepath=work/f'{tag}.scene.json';
            if variant=='base':dump(basepath,scene)
            p=work/(tag+'.png') if variant=='on' else work/(tag+'.640.png')
            invoke(new,('render','--scene',descriptor,'--width',640,'--height',360,'--backend','cpu','--out',p),p)
            cooked=work/f'{tag}.reference.scene.json';dump(cooked,reference_scene(scene,mesh));assert cooked.stat().st_size<=2*1024*1024
            e=invoke(ref,('draw',cooked,work/f'{tag}.reference.plane'))
            color=work/f'{tag}.reference.rgb'; depth=work/f'{tag}.reference.depth'
            with Image.open(p) as im:assert im.mode=='RGB' and im.size==(640,360) and im.tobytes()==color.read_bytes()
            assert depth.stat().st_size==640*360*4 and np.isfinite(np.fromfile(depth,dtype='<f4')).all()
            renders[variant]={'actual_cli_png_sha256':sha(p),'actual_cli_decoded_rgb_matches_reference_fresh':True,
                              'reference_draw':e,'reference_rgb_sha256':sha(color),'reference_raw_reciprocal_depth_sha256':sha(depth)}
        rgb0=np.fromfile(work/f'{seed}.base.reference.rgb',dtype='u1').reshape(-1,3);rgb1=np.fromfile(work/f'{seed}.on.reference.rgb',dtype='u1').reshape(-1,3)
        d0=np.fromfile(work/f'{seed}.base.reference.depth',dtype='<u4');d1=np.fromfile(work/f'{seed}.on.reference.depth',dtype='<u4')
        rgbdiff=int((rgb0!=rgb1).any(axis=1).sum());ddiff=int((d0!=d1).sum()); assert rgbdiff>0 and ddiff>0
        result[str(seed)]={'base_export_and_png_exact_against_r132':True,'actual_on_glb_sha256':sha(native),
             'exact_repeat_export':True,'terrain_final_f32_y_exact_vs_independent_oracle':True,
             'fixed_floor_and_perimeter_rows':int(lock.sum()),'exact_xz_and_all_welded_faces':True,
             'material_plane_duplication_exact_rows':s['material_duplicate_exact_rows'],'material_face_counts':s['material_part_sizes'],
             'max_independent_normal_component_abs_diff':maxnorm,'f32_mass_error_m_sum':mass, 'changed_bootstrap_island_lattice_rows':stats['changed_lattice_rows'],
             'squared_excess_world_slope_before_and_after':[edge_energy[0],edge_energy[-1]],
             'all_original_native_water_pni_material_words_exact':True,'actual_palm_roots_changed_and_resampled_on_new_triangles':moved,'actual_palm_count':len(root),
             'max_new_palm_sunk_root_error_m':float(nm.max()),'decoded_changed_rgb_pixels':rgbdiff,'raw_reciprocal_depth_changed_words':ddiff,
             'fixed_view_offscreen_controls':renders}
    other={}
    for name,args in [
      ('ordinary-terrain',('--scene',terrain_reference)),
      *([('finite-RZHF1',('--scene',atlas_reference[0],'--height-atlas',atlas_reference[1]))] if atlas_reference else [])]:
        for label,exe in [('old',old),('new',new)]:
            f=work/f'{name}.{label}.png';invoke(exe,('render',*args,'--width',96,'--height',72,'--backend','cpu','--out',f),f)
        assert sha(work/f'{name}.old.png')==sha(work/f'{name}.new.png');other[name]=sha(work/f'{name}.new.png')
    return {'per_seed':result,'unchanged_legacy_controls':other,'guards_and_profiles':recipes_and_actual_profiles(old,new,work)}


def confirm_native(work):
    pins={}
    for seed in SEEDS:
        for k in ('base','on'):
            tag=f'{seed}.{k}';a=work/f'{tag}.native.rgb';b=work/f'{tag}.native.depth'
            assert len(a.read_bytes())==640*360*3 and len(b.read_bytes())==640*360*4
            assert a.read_bytes()==(work/f'{tag}.reference.rgb').read_bytes() and b.read_bytes()==(work/f'{tag}.reference.depth').read_bytes()
            pins[tag]={'true_native_RGB24_SHA256':sha(a),'true_native_reciprocal_f32le_SHA256':sha(b)}
    o=work/'exact-native-depth-and-color.json';dump(o,{'same_source_generated_native_world_vs_frozen_reference_identical_annotated_rgbs_and_depths':pins});print(o,sha(o))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--issued',type=Path);p.add_argument('--proof-dir',required=True,type=Path)
    p.add_argument('--candidate',type=Path);p.add_argument('--raw-reference',type=Path)
    p.add_argument('--atlas-resource',nargs=2,type=Path,metavar=('SCENE','RZHF1'))
    p.add_argument('--check-native',action='store_true')
    a=p.parse_args();d=a.proof_dir.resolve()
    if a.check_native:
        confirm_native(d);return
    assert a.issued;d.mkdir();report={'baseline_elf':sha(a.issued),'hand':hand_cases(),'limits':{'passes':PASSES,'degrees':DEG,'resolution':R,'height_abs_m':HEIGHT_ABS,'norm_abs_component':NORMAL_ABS,'root_y_abs_m':PALM_Y_ABS,'mass_f64_abs_m':EXTRA_F64_SUM},'seeds':capture_base(a.issued.resolve(),d)}
    dump(d/'preregistered-numeric-oracle.json',report)
    print(d/'preregistered-numeric-oracle.json',sha(d/'preregistered-numeric-oracle.json'))
    if a.candidate:
        assert a.raw_reference
        ex=Path(__file__).resolve().parents[1]/'examples'
        g=verify_candidate(a.issued.resolve(),a.candidate.resolve(),a.raw_reference.resolve(),d,report['seeds'],ex/'terrain.scene.json',a.atlas_resource)
        o=d/'candidate-proof.json';dump(o,{'issued':sha(a.issued),'candidate':sha(a.candidate),'reference':sha(a.raw_reference),
             'preregistered_arithmetic':sha(d/'preregistered-numeric-oracle.json'),'checks':g})
        print(o,sha(o))
    else:
        for seed,b in report['seeds'].items():print(seed,b['oracle_f64_and_f32'],b['old_palm_positions_with_predicted_surface_change'])

if __name__=='__main__':main()
