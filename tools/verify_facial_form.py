#!/usr/bin/env python3
"""Independent canonical-face f32 bake, geometry, and real native CLI oracle.

Requires NumPy for the independent whole-surface and animation calculations, not
for the product. Uses only the bundled RZM/RZG and two explicit engine binaries.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OLD = '601be24fdf90b2b48b63ecc3a02583aae98f5bd2b53465de8018f864ec9321f8'
BODY_SHA = 'd1bb1eb0971f2a7ae9ead1ed38f87ba916d2eea65d116e1ae7c8ed84ac5aab59'
BONES_SHA = '68a5f31438458d702104fa91e6937150547d3050bdafd7c3afdffc108ab21acc'
ACTOR = 'adult_manikin'
JAW = (.023, .017, .884, .013, .014, .011, .0034)
CHEEK = (.029, .016, .908, .015, .014, .025, .0028)
LANDMARKS = {'jaw_plus_x':11775,'jaw_minus_x':5161,'cheek_plus_x':11909,'cheek_minus_x':5304,
             'sole_minus_x':5796,'sole_plus_x':12393,'crown':881}
FACE_TRAITS = ((23291,[11927,11909,11937]),(9842,[5323,5333,5304]))
SHAPE = (1.76,.12,.16,38.)
VIEW = (([0,1.63,.66],[0,1.61,-.019]),([.42,1.655,.51],[0,1.61,-.019]))
W,H = 213,181
F = np.float32


def digest(b):
    return hashlib.sha256(b).hexdigest()


def packed_body():
    blob=(ROOT/'assets/human-body.rzm').read_bytes()
    assert digest(blob)==BODY_SHA and blob[:4]==b'RZM1'
    n,m=struct.unpack_from('<II',blob,4)
    pts=np.frombuffer(blob,'<i2',n*3,12).reshape(n,3)
    tris=np.frombuffer(blob,'<u2',m*3,12+n*6).reshape(m,3)
    assert (n,m)==(13380,26756)
    return pts,tris


def packed_rig():
    blob=(ROOT/'assets/human-rig.rzg').read_bytes()
    assert digest(blob)==BONES_SHA and blob[:4]==b'RZG1'
    n,v=struct.unpack_from('<HI',blob,4); at=10; nodes=[]
    for _ in range(n):
        width,parent,*rest=struct.unpack_from('<BH6f',blob,at)
        name=blob[at+27:at+27+width].decode()
        nodes.append((parent,name,rest)); at+=27+width
    weights=np.frombuffer(blob[at:],dtype=np.dtype([('j','u1',4),('w','<u2',4)]))
    assert (n,v,len(weights),nodes[103][1])==(163,13380,13380,'head')
    return nodes,weights


def bell(x,c,w):
    t = np.minimum(F(1), np.abs((x-F(c))/F(w)))
    s = F(1)-t*t
    return s*s


def weights_xyz(q):
    x,y,z=q.T
    def bw(field):
        cx,wx,cy,wy,cz,wz,amp=field
        return F(amp)*bell(np.abs(x),cx,wx)*bell(y,cy,wy)*bell(z,cz,wz)
    return (np.copysign(bw(JAW),x),bw(CHEEK))


def neutral_unit(q):
    # Separate independent explicit f32 arithmetic, pinned versus every R134
    # actual GLB P word. This is the pre-existing body descriptor arithmetic.
    x,y,z=q.T; _,build,shoulder,age=map(F,SHAPE)
    torso=bell(y,.635,.24); pelvis=bell(y,.52,.15); legs=bell(y,.36,.28)
    jaw=bell(y,.88,.08); collar=bell(y,.775,.14); side=np.minimum(np.abs(x)*F(25),F(1))
    maturity=np.clip((age-F(42))/F(38),F(-1),F(1))
    sx=F(1)+build*(F(.14)*torso+F(.07)*pelvis+F(.06)*legs)+F(.10)*collar*side*shoulder+F(.025)*jaw*maturity
    sz=F(1)+build*(F(.18)*torso+F(.10)*pelvis+F(.055)*legs)+F(.032)*jaw*maturity
    zcurve=y*y*(F(.016)*maturity-(y-F(.56))*F(.027)*maturity)
    return np.stack((x*sx,y,z*sz+zcurve),axis=1).astype('<f4')


def displacement(q, neutral, jaw, cheek):
    wp,wz=weights_xyz(q); result=neutral.copy()
    if jaw!=0:
        yes=wp!=0; result[yes,0]+=F(jaw)*wp[yes]
    if cheek!=0:
        yes=wz!=0; result[yes,2]+=F(cheek)*wz[yes]
    return result*F(SHAPE[0])


def pt_words(ar):
    return np.asarray(ar,dtype='<f4').tobytes()


def normals_and_cross(p,faces):
    tri=p[faces]
    return np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])


def static_geometry(q,neutral,faces,j,c):
    p=displacement(q,neutral,j,c)
    old=neutral*F(SHAPE[0]); n0=normals_and_cross(old.astype(np.float64),faces)
    n1=normals_and_cross(p.astype(np.float64),faces)
    rr=(n0*n1).sum(axis=1)/(n0*n0).sum(axis=1)
    assert np.isfinite(rr).all() and (rr>0.45).all(), (j,c,rr.min(),np.argmin(rr))
    face=normals_and_cross(p,faces)
    sums=np.zeros(p.shape,dtype='<f4')
    np.add.at(sums,faces.ravel(),np.repeat(face,3,axis=0))
    lengths=np.linalg.norm(sums.astype(np.float64),axis=1)
    assert (lengths>1e-12).all() and np.isfinite(lengths).all()
    return p,(sums.astype(np.float64)/lengths[:,None]).astype('<f4'),float(rr.min())


def best_similarity_error(old,new):
    A=old.astype(np.float64); B=new.astype(np.float64)
    A-=A.mean(0); B-=B.mean(0)
    u,s,vt=np.linalg.svd(A.T@B); rot=u@vt
    assert np.linalg.det(rot)>0
    scale=s.sum()/np.sum(A*A)
    miss=B-(A@rot)*scale
    return float(np.sqrt(np.mean(np.sum(miss*miss,axis=1))))


def frozen_math():
    raw,faces=packed_body(); q=raw.astype('<f4')*F(1/32767); neutral=neutral_unit(q)
    base=neutral*F(SHAPE[0]); _,skin=packed_rig(); nodes,_=packed_rig()
    for a,b in (('jaw_plus_x','jaw_minus_x'),('cheek_plus_x','cheek_minus_x'),('sole_plus_x','sole_minus_x')):
        assert (raw[LANDMARKS[a]]==raw[LANDMARKS[b]]*[-1,1,1]).all()
    for i, ids in FACE_TRAITS:
        assert set(faces[i])==set(ids)
    limits={}
    support_j,support_c=(np.abs(a)>0 for a in weights_xyz(q))
    support=support_j|support_c
    first_ring=np.unique(faces[support[faces].any(axis=1)])
    def under_head(k):
        while k!=65535:
            if k==103:return True
            k=nodes[k][0]
        return False
    assert all(under_head(int(i)) for i in skin['j'][first_ring][skin['w'][first_ring]!=0])
    assert not support[[LANDMARKS[n] for n in ('sole_minus_x','sole_plus_x','crown')]].any()
    n0=normals_and_cross(base.astype(np.float64),faces)
    source_bands = {s: [float(q[test,1].min()), float(q[test,1].max())] for s,test in (('jaw',support_j),('cheek',support_c))}
    for j,c in [(a,b) for a in (-1.,0.,1.) for b in (-1.,0.,1.)]+[(.8,-.5),(-.5,.5)]:
        q1,n1,margin=static_geometry(q,neutral,faces,j,c)
        changed=np.any(q1.view('<u4')!=base.view('<u4'),axis=1)
        assert not changed[~support].any()
        d=(q1-base).astype(np.float64)
        rows={k: {'index':v,'raw_i16':list(map(int,raw[v])),'old_m':base[v].tolist(),'new_m':q1[v].tolist(),
                  'delta_m':d[v].tolist()} for k,v in LANDMARKS.items()}
        ax=rows['jaw_plus_x']['delta_m']; ad=rows['cheek_plus_x']['delta_m']
        assert ax[1:]==[0.,0.] and np.sign(ax[0])==np.sign(j)
        assert ad[:2]==[0.,0.] and np.sign(ad[2])==np.sign(c)
        if abs(j)==1: assert abs(ax[0])>.0025
        if abs(c)==1: assert abs(ad[2])>.0040
        aligned=best_similarity_error(base[q[:,1]>.84],q1[q[:,1]>.84]); assert (aligned>.00014) if j or c else aligned<1e-12
        limits[f'{j:g},{c:g}']={'rows':rows,'minimum_oriented_area_fraction':margin,
                                  'changed_positions':int(changed.sum()),'head_similarity_removed_rms_m':aligned,
                                  'P_sha256':digest(pt_words(q1)),'analytic_N_sha256':digest(pt_words(n1))}
    return q,neutral,faces,{'assets':{'body':BODY_SHA,'rig':BONES_SHA},'landmarks':LANDMARKS,
             'fixed_cheek_triangle_indices':[i for i,_ in FACE_TRAITS], 'per_form':limits,
             'mask_constants':{'jaw':JAW,'cheek':CHEEK},
             'normalized_support_y':source_bands,'unchanged_below_y':float(q[support,1].min()),
             'all_changed_triangle_one_ring_head_descendants':True,'one_ring_rows':int(len(first_ring)),
             'potential_changed_rows':int(support.sum()),'exact_coarse_P_sha256':digest(pt_words(base)),
             'coarse_min_squared_double_area':float((n0*n0).sum(axis=1).min())}


def compact(doc): return json.dumps(doc,allow_nan=False,separators=(',',':')).encode()


def write(path,doc): path.write_bytes(compact(doc)); return path


def run(exe,*args,ok=True):
    v=subprocess.run([exe,*map(str,args)],capture_output=True,timeout=45)
    assert (v.returncode==0)==ok,(args,v.returncode,v.stdout,v.stderr)
    assert not (v.stderr if ok else v.stdout),(args,v.stdout,v.stderr)
    data=json.loads(v.stdout if ok else v.stderr);assert data['ok']==ok
    return data


def glb(path):
    raw=path.read_bytes(); magic,ver,n,js,tag=struct.unpack_from('<4sIII4s',raw)
    assert (magic,ver,n,tag)==(b'glTF',2,len(raw),b'JSON')
    doc=json.loads(raw[20:20+js]); bn,bt=struct.unpack_from('<I4s',raw,20+js)
    assert bt==b'BIN\0' and 28+js+bn==len(raw)
    return raw,doc,28+js


def accessor(raw,doc,base,k):
    a=doc['accessors'][k]; b=doc['bufferViews'][a['bufferView']]
    dt=np.dtype({5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']]);
    nc={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']]
    start=base+b.get('byteOffset',0)+a.get('byteOffset',0)
    stride=b.get('byteStride',nc*dt.itemsize)
    return np.ndarray((a['count'],nc),dt,buffer=raw,offset=start,strides=(stride,dt.itemsize)).copy()


def glb_prim(path):
    raw,doc,base=glb(path); prim=doc['meshes'][0]['primitives'][0]; attr=prim['attributes']
    return (accessor(raw,doc,base,attr['POSITION']),accessor(raw,doc,base,attr['NORMAL']),
            accessor(raw,doc,base,prim['indices']).reshape(-1,3))


def cpu_png(path):
    s=path.read_bytes(); assert s[:8]==b'\x89PNG\r\n\x1a\n'; at=8; chunks=[]
    while at<len(s):
        size,tag=struct.unpack_from('>I4s',s,at); block=s[at+8:at+8+size]
        assert zlib.crc32(tag+block)==struct.unpack_from('>I',s,at+8+size)[0]
        if tag==b'IHDR': assert struct.unpack('>IIBBBBB',block)==(W,H,8,2,0,0,0)
        if tag==b'IDAT': chunks.append(block)
        at+=size+12
    rows=zlib.decompress(b''.join(chunks)); assert len(rows)==H*(W*3+1)
    prior=bytearray(W*3); rgb=bytearray()
    for y in range(H):
        k=y*(W*3+1); flt=rows[k]; cur=bytearray()
        for i,b in enumerate(rows[k+1:k+1+W*3]):
            a=cur[i-3] if i>=3 else 0; d=prior[i]; c=prior[i-3] if i>=3 else 0
            if flt==4:
                distances=[abs(d-c),abs(a-c),abs(a+d-2*c)]
                delta=(a,d,c)[distances.index(min(distances))]
            else: delta=(0,a,d,(a+d)//2)[flt]
            cur.append((b+delta)&255)
        rgb.extend(cur);prior=cur
    return np.frombuffer(bytes(rgb),'u1').reshape(H,W,3)


def face_scene(doc,j,c):
    scene=copy.deepcopy(doc)
    scene['objects'][0]['geometry']['facial_form']={'jaw_width':j,'cheek_depth':c}
    return scene


def bake_scene(doc,points,faces):
    scene=copy.deepcopy(doc)
    scene['objects'][0]['geometry']={'kind':'mesh','positions':points.tolist(),'indices':faces.reshape(-1).tolist()}
    return scene


def view_scene(doc,idx):
    scene=copy.deepcopy(doc)
    eye,target=VIEW[idx];scene['camera']={'eye':eye,'target':target,'fov_y_deg':27.}
    return scene


def png(exe,scene,path,*args):
    run(exe,'render','--backend','cpu','--scene',scene,'--width',W,'--height',H,'--out',path,*args)
    return cpu_png(path)


def red(exe,work,q,neutral,faces):
    plain=json.loads((ROOT/'examples/human.scene.json').read_bytes())
    scene=write(work/'old.json',plain); proposal=write(work/'active.json',face_scene(plain,.8,-.5)); gl=work/'old.glb'
    run(exe,'export','--scene',scene,'--out',gl); frozen_sha=digest(gl.read_bytes())
    assert frozen_sha=='c6d07993ab04d7390f55ae150469f88b44da025e5a43d284e9a6b33b882b31b6', frozen_sha
    old,norm,order=glb_prim(gl); expect=neutral*F(SHAPE[0])
    assert pt_words(old)==pt_words(expect),(np.abs(old-expect).max(), np.sum(old!=expect))
    assert (order==faces).all() and np.allclose(np.linalg.norm(norm.astype('f8'),axis=1),1.,atol=2e-6)
    absent=work/'not-published.glb'; err=run(exe,'export','--scene',proposal,'--out',absent,ok=False)['error']
    assert err['code']=='invalid_json' and 'facial_form' in err['message'] and not absent.exists()
    p,n,_=static_geometry(q,neutral,faces,.8,-.5)
    generated=work/'baked.glb'; bs=write(work/'baked.json',bake_scene(plain,p,faces));run(exe,'export','--scene',bs,'--out',generated)
    bp,bn,bi=glb_prim(generated);assert pt_words(bp)==pt_words(p) and (bi==faces).all()
    assert np.max(np.abs(bn-n))<2e-6
    view=[]
    for i in (0,1):
        a=write(work/'coarse-view.json',view_scene(plain,i)); b=write(work/'baked-view.json',view_scene(bake_scene(plain,p,faces),i))
        ar,br=(png(exe,path,work/('view-'+tag+'.png')) for path,tag in [(a,'old'),(b,'bake')])
        pixels=int(np.any(ar!=br,axis=2).sum());assert pixels>150,pixels
        view.append({'changed_pixels':pixels,'before_rgb':digest(ar.tobytes()),'baked_rgb':digest(br.tobytes()),'view':VIEW[i]})
    return {'native_glb_sha256':frozen_sha,'native_glb_all_bind_P_and_I_exact_oracle':True,
            'native_baked_GLB_sha256':digest(generated.read_bytes()),'typed_old_refusal':err,'same_view_color_effect':view}


def same_float_actual(a,b,label):
    n=np.count_nonzero(a.view('<u4')!=b.view('<u4'))
    assert n==0,(label,int(n),float(np.max(np.abs(a-b))))


def glb_anim(path):
    raw,doc,at=glb(path); get=lambda i:accessor(raw,doc,at,i)
    animation,=doc['animations']; skin,=doc['skins']; prim=doc['meshes'][0]['primitives'][0]; attr=prim['attributes']
    order=skin['joints']; ident={j:i for i,j in enumerate(order)}; nodes=doc['nodes']; n=len(order)
    parents=np.full(n,-1,dtype=np.int32)
    pos=np.stack([nodes[i].get('translation',[0,0,0]) for i in order]); rot=np.stack([nodes[i].get('rotation',[0,0,0,1]) for i in order]);
    for i,node_i in enumerate(order):
        for kid in nodes[node_i].get('children',[]): parents[ident[kid]]=i
    assert n==163 and parents[0]<0 and np.all(parents[1:]>=0) and np.all(parents<np.arange(n))
    times=get(animation['samplers'][0]['input']).reshape(-1); tracks=[]
    trs=np.repeat(pos[None,:,:],len(times),axis=0); qs=np.repeat(rot[None,:,:],len(times),axis=0)
    for target in animation['channels']:
        d=animation['samplers'][target['sampler']]; assert d['interpolation']=='LINEAR'
        assert get(d['input']).reshape(-1).tobytes()==times.tobytes()
        x=target['target']; seq=get(d['output']); key=ident[x['node']]; kind=x['path']
        (trs if kind=='translation' else qs)[:,key,:]=seq
        tracks.append((x['node'],kind,digest(seq.tobytes())))
    inv=get(skin['inverseBindMatrices']).reshape(n,4,4).transpose(0,2,1).astype('f8')
    p=get(attr['POSITION']);nor=get(attr['NORMAL']);idx=get(prim['indices']).reshape(-1,3)
    ids=get(attr['JOINTS_0']); weights=get(attr['WEIGHTS_0']); assert set(attr)=={'POSITION','NORMAL','JOINTS_0','WEIGHTS_0'}
    out=np.tile(np.eye(4),(len(times),n,1,1));
    for i in range(n):
        local=quat_matrix(qs[:,i]); local[:,:3,3]=trs[:,i]; parent=parents[i]
        out[:,i]=local if parent<0 else out[:,parent]@local
    palette=out @ inv
    skin_rows,=np.unique(np.array([len(p),len(ids),len(weights)],dtype=np.int32))
    assert skin_rows==13380 and times[0]==0 and palette.shape==(len(times),n,4,4)
    assert weights.dtype==np.dtype('<f4') and np.max(np.abs(weights.sum(1)-1))<2e-6
    meta={'name':animation['name'],'times_sha256':digest(times.tobytes()),'track_rows':tracks,
          'joint_nodes_sha256':digest(compact([nodes[i] for i in order])),
          'I_sha256':digest(idx.tobytes()),'joints_SHA':digest(ids.tobytes()),'weights_SHA':digest(weights.tobytes()),
          'inverse_bind_sha256':digest(inv.astype('<f4').tobytes()),'key_count':len(times),
          'shader_bind_P_sha256':digest(pt_words(p))}
    return p,nor,idx,ids,weights,palette,times,meta


def quat_matrix(qs):
    # Active rotation for GLB's normalized quaternion convention, f64 witness.
    q=qs/np.linalg.norm(qs,axis=1)[:,None]; x,y,z,w=q.T
    a=np.tile(np.eye(4),(len(q),1,1)); a[:,0,0]=1-2*(y*y+z*z); a[:,0,1]=2*(x*y-z*w); a[:,0,2]=2*(x*z+y*w)
    a[:,1,0]=2*(x*y+z*w); a[:,1,1]=1-2*(x*x+z*z); a[:,1,2]=2*(y*z-x*w)
    a[:,2,0]=2*(x*z-y*w); a[:,2,1]=2*(y*z+x*w); a[:,2,2]=1-2*(x*x+y*y)
    return a


def skin_pose(p,n,ids,weights,palette):
    # Export schema encodes x/y/z/w quaternions + GLB column-major inverse binds;
    # test via independent matrices. Use full four authored normalized weights.
    m=palette[ids]; pp=np.sum((np.einsum('nvij,nj->nvi',m[:,:,:3,:3],p)+m[:,:,:3,3])*weights[:,:,None],axis=1)
    nn=np.sum(np.einsum('nvij,nj->nvi',m[:,:,:3,:3],n)*weights[:,:,None],axis=1)
    return pp,nn/np.linalg.norm(nn,axis=1)[:,None]


def shared_overlap_areas(a,b,n,eps):
    # Strictly positive coplanar interior area, not edge/vertex contact.
    # Work in the projection dropping the largest normal component.
    k=int(np.abs(n).argmax());axes=[i for i in range(3) if i!=k]
    x=(a-a[0])[:,axes]; y=(b-a[0])[:,axes]
    cross=lambda p,q:p[0]*q[1]-p[1]*q[0]
    sign=np.sign(cross(y[1]-y[0],y[2]-y[0]));poly=list(x)
    if sign==0:return False
    for s,t in zip(y,np.roll(y,-1,axis=0)):
        old=poly; poly=[]
        if not old: return False
        def d(q): return sign*cross(t-s,q-s)
        z=old[-1]; dz=d(z)
        for w in old:
            dw=d(w)
            if (dw>=0)!=(dz>=0):poly.append(z+(w-z)*(dz/(dz-dw)))
            if dw>=0:poly.append(w)
            z=w;dz=dw
    area=abs(sum(cross(i,j) for i,j in zip(poly,poly[1:]+poly[:1])))*.5
    return area>eps*eps*4


def proper_pair_sets(points,faces,affected):
    # Check every changed face against any body face sharing its AABB; exact
    # shared edges/vertices alone are not interior intersections. Work in
    # bounded row blocks and never create a dense face*face pair matrix.
    eps=2e-9
    tris=points[faces].astype('f8'); lower=tris.min(1); upper=tris.max(1)
    shifted=np.flatnonzero(affected)
    eligible=np.flatnonzero(np.all(lower<=upper[shifted].max(0)+eps,axis=1)&np.all(upper>=lower[shifted].min(0)-eps,axis=1))
    pairs=[]
    for block in np.array_split(shifted,max(1,(len(shifted)+63)//64)):
        crossing=((lower[block,None,:]<=upper[None,eligible,:]+eps)&(upper[block,None,:]>=lower[None,eligible,:]-eps)).all(2)
        a,b=np.nonzero(crossing); ids_a=block[a]; ids_b=eligible[b]; ok=ids_a!=ids_b
        pairs=np.concatenate((np.asarray(pairs,dtype=np.int32).reshape(-1,2),np.sort(np.stack((ids_a[ok],ids_b[ok]),axis=1),axis=1)),axis=0)
    pairs=np.unique(pairs,axis=0); a=tris[pairs[:,0]]; b=tris[pairs[:,1]]
    an=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]); bn=np.cross(b[:,1]-b[:,0],b[:,2]-b[:,0]); an/=np.linalg.norm(an,axis=1)[:,None];bn/=np.linalg.norm(bn,axis=1)[:,None]
    da=np.einsum('nki,ni->nk',a-b[:,:1],bn); db=np.einsum('nki,ni->nk',b-a[:,:1],an)
    axis=np.cross(an,bn); norm=np.linalg.norm(axis,axis=1)
    coplanar=(norm<1e-6)&(np.max(np.abs(da),axis=1)<eps)&(np.max(np.abs(db),axis=1)<eps)
    flat={tuple(map(int,pairs[k])) for k in np.flatnonzero(coplanar) if shared_overlap_areas(a[k],b[k],an[k],eps)}
    live=(norm>1e-10)&(da.min(1)<-eps)&(da.max(1)>eps)&(db.min(1)<-eps)&(db.max(1)>eps)
    axis=axis[live]/norm[live,None]; ah=a[live]-a[live,:1]; bh=b[live]-a[live,:1]; da=da[live];db=db[live]
    def plane_range(t,dist):
        pro=np.einsum('nki,ni->nk',t,axis)
        lo=np.min(np.where(np.abs(dist)<=eps,pro,np.inf),axis=1)
        hi=np.max(np.where(np.abs(dist)<=eps,pro,-np.inf),axis=1)
        for i,j in ((0,1),(1,2),(2,0)):
            test=(dist[:,i]*dist[:,j])<0
            k=np.divide(dist[:,i],dist[:,i]-dist[:,j],out=np.zeros(len(dist)),where=test)
            signed=pro[:,i]+(pro[:,j]-pro[:,i])*k
            lo=np.minimum(lo,np.where(test,signed,np.inf));hi=np.maximum(hi,np.where(test,signed,-np.inf))
        return lo,hi
    ala,aha=plane_range(ah,da);bl,bh=plane_range(bh,db)
    yes=np.minimum(aha,bh)-np.maximum(ala,bl)>eps
    return {tuple(map(int,p)) for p in pairs[live][yes]},flat


def intersection_receipt(q,neutral,faces,clip_outputs):
    p,n,_=static_geometry(q,neutral,faces,0.,0.); fields=weights_xyz(q)
    mask=(np.abs(fields[0])+np.abs(fields[1]))>0; affected=mask[faces].any(axis=1)
    r={}
    def md(k, baseline_p, candidate, neutral_pairs):
        base_cross=normals_and_cross(baseline_p.astype('f8'),faces)
        cand_cross=normals_and_cross(candidate.astype('f8'),faces)
        ratio=(base_cross*cand_cross).sum(1)/(base_cross**2).sum(1)
        assert np.isfinite(ratio).all() and (ratio>.45).all(),(k,float(ratio.min()),int(np.argmin(ratio)))
        proper,co=proper_pair_sets(candidate,faces,affected)
        add_proper=proper-neutral_pairs[0];add_co=co-neutral_pairs[1]
        assert not add_proper and not add_co,(k,sorted(add_proper)[:20],sorted(add_co)[:10])
        r[k]={'old_proper':len(neutral_pairs[0]),'new_proper':len(proper),'old_coplanar':len(neutral_pairs[1]),
              'new_coplanar':len(co),'added_intrusions':0,'min_normal_orientation_fraction':float(ratio.min()),
              'ordered_pair_addresses_sha256':digest(compact([sorted(proper),sorted(co)]))}
    def variants():
        return [(a,b) for a in (-1.,0.,1.) for b in (-1.,0.,1.)]+[(.8,-.5),(-.5,.5)]
    hold=[(j,c,*static_geometry(q,neutral,faces,j,c)[:2]) for j,c in variants()]
    neutral_pairs=proper_pair_sets(p,faces,affected)
    for j,c,x,_ in hold:md(f'bind/{j:g},{c:g}',p,x,neutral_pairs)
    for name,file in clip_outputs.items():
        p_old,n_old,faces_old,ids,w,trans,times,_=glb_anim(file)
        same_float_actual(p,p_old,'old animated bind position');assert (faces_old==faces).all()
        for idx in (0,len(times)//4,len(times)//2,(3*len(times))//4,len(times)-1):
            mat=trans[idx]
            neutral_skin,norm=skin_pose(p_old,n_old,ids,w,mat);bp=proper_pair_sets(neutral_skin,faces,affected)
            assert np.max(np.abs(np.linalg.norm(norm,axis=1)-1))<1e-7
            for j,c,x,xn in hold:
                skin,newn=skin_pose(x,xn,ids,w,mat)
                md(f'{name}/{idx}/{j:g},{c:g}',neutral_skin,skin,bp)
                assert np.max(np.abs(np.linalg.norm(newn,axis=1)-1))<1e-7
                assert np.array_equal(skin[~mask],neutral_skin[~mask]) and np.isfinite(newn).all()
    return {'strict_relative_intersections_near_changed_faces':r,'checked_placements':len(r),
            'bind_forms':len(hold),'original_native_walk_run_keys_per_form':10,
            'tested_affected_triangles':int(affected.sum())}


def find_ray(points,faces,origin):
    p=points[faces].astype('f8'); d=np.array([0.,0.,-1.]); v1=p[:,1]-p[:,0]; v2=p[:,2]-p[:,0]
    h=np.cross(d,v2); det=(v1*h).sum(1); ok=np.abs(det)>1e-14
    inv=np.divide(1.,det,out=np.zeros_like(det),where=ok); s=origin-p[:,0]
    u=inv*(s*h).sum(1); cross=np.cross(s,v1); v=inv*(cross*d).sum(1); t=inv*(v2*cross).sum(1)
    valid=ok&(u>=0)&(v>=0)&(u+v<=1)&(t>0); nearest=int(np.where(valid,t,np.inf).argmin())
    assert valid[nearest] and min(u[nearest],v[nearest],1-u[nearest]-v[nearest])>.02
    return nearest,float(t[nearest]),(origin+d*t[nearest]).astype('<f4')


def rozz(obj):
    if isinstance(obj,dict):return '{'+','.join(k+':'+rozz(v) for k,v in obj.items())+'}'
    if isinstance(obj,(list,tuple)):return '['+','.join(map(rozz,obj))+']'
    return compact(obj).decode()


def batch(*ops):return {'version':1,'commands':list(ops)}


def edit(scene):return {'op':'modify_object','id':ACTOR,'geometry':scene['objects'][0]['geometry']}


def stock_scene(): return json.loads((ROOT/'examples/human.scene.json').read_bytes())


def verify_persist(exe,old,work):
    original=stock_scene(); source=write(work/'base.json',original); snap=source.read_bytes()
    specified=face_scene(original,.8,-.5)
    instructions=write(work/'form.commands.json',batch(edit(specified)))
    sc=work/'form.rozz';sc.write_text('edit "'+ACTOR+'" { geometry: '+rozz(edit(specified)['geometry'])+' }\n')
    saved,saved2=work/'face.json',work/'face-script.json'
    for flag,ip,out in (('--commands',instructions,saved),('--script',sc,saved2)):
        run(exe,'apply','--scene',source,flag,ip,'--out',out)
    assert saved.read_bytes()==saved2.read_bytes() and json.loads(saved.read_bytes())==specified
    actual_g=work/'face.glb'; run(exe,'export','--scene',saved,'--out',actual_g)
    restored=work/'restored.json'; remove=write(work/'restore.commands.json',batch(edit(original)))
    run(exe,'apply','--scene',saved,'--commands',remove,'--out',restored)
    assert json.loads(restored.read_bytes())==original
    previous=work/'old.glb'; now=work/'restored.glb'; run(old,'export','--scene',source,'--out',previous)
    run(exe,'export','--scene',restored,'--out',now); assert now.read_bytes()==previous.read_bytes()
    neutral_reports=[]
    for shape in (None,{'height':1.68,'age':41.}):
        base=copy.deepcopy(original)
        if shape:base['objects'][0]['geometry'].update(shape)
        one=write(work/'no-face.json',base)
        two=write(work/'neutral.json',face_scene(base,-0.,0.))
        neutral=work/'neutral-roundtrip.json'
        run(exe,'apply','--scene',one,'--commands',write(work/'zero.commands.json',batch(edit(face_scene(base,0.,-0.)))),'--out',neutral)
        assert json.loads(neutral.read_bytes())==base and b'facial_form' not in neutral.read_bytes()
        for suffix in ('no-face','neutral','neutral-roundtrip'):
            out=work/(suffix+'.glb'); run(old if suffix=='no-face' else exe,'export','--scene',work/(suffix+'.json'),'--out',out)
        old_bytes=(work/'no-face.glb').read_bytes()
        assert all((work/(x+'.glb')).read_bytes()==old_bytes for x in ('neutral','neutral-roundtrip'))
        neutral_reports.append(digest(old_bytes))
    separate=work/'moved';separate.mkdir();only=separate/'only.scene.json';saved.rename(only)
    assert source.read_bytes()==snap
    for p in (source,saved2,instructions,sc):p.unlink()
    assert list(separate.iterdir())==[only]
    reopened=separate/'again.glb';run(exe,'export','--scene',only,'--out',reopened)
    assert reopened.read_bytes()==actual_g.read_bytes()
    return {'native_JSON_and_script_exact_save':True,'native_original_source_unchanged_before_move':True,
            'source_free_reopen_exact':True,'remove_restores_old_static_glb':digest(previous.read_bytes()),
            'explicit_positive_and_signed_zero_omitted_old_GLBS':neutral_reports}


def verify_rig_surface(exe,old,base,active,p_old,p_new,faces):
    a=run(old,'inspect-rig','--scene',base)['rig']; same=run(exe,'inspect-rig','--scene',base)['rig']; assert same==a
    b=run(exe,'inspect-rig','--scene',active)['rig']; assert set(b['facial_form'])=={'jaw_width','cheek_depth'}
    assert pt_words([b['facial_form']['jaw_width'],b['facial_form']['cheek_depth']])==pt_words([.8,-.5])
    for k in ('joint_count','joints','joint_axes','actor','origin_world_m','space','rig_kind'):
        assert b[k]==a[k],k
    assert [c['name'] for c in b['clips']]==['Walk','Run']
    assert b['point_bend']['max_controllers_per_actor']==0
    centers=[]
    for source,tab in ((p_old,a),(p_new,b)):
        sample=next(s for s in tab['point_bend']['surface_placement']['samples'] if s['id']=='cheek_demo')
        ordered=faces[23291].tolist(); assert sample['triangle_index']==23291 and sample['vertex_indices']==ordered
        corner=source[ordered]; center=(corner[0]+corner[1]+corner[2])/F(3)
        assert pt_words(sample['anchor_m'])==pt_words(center)
        centers.append(center.tolist())
    assert abs(centers[0][2]-centers[1][2])>.002
    origin=np.array([centers[0][0],centers[0][1],.6],dtype='f8'); origin_s=','.join(map(str,origin))
    hits=[]
    for src,pts in ((base,p_old),(active,p_new)):
        analytic,t,pick=find_ray(pts,faces,origin)
        reply=run(exe,'pick-rig-surface','--scene',src,'--actor',ACTOR,'--origin',origin_s,'--direction','0,0,-1')['surface']['hit']
        assert analytic==23291==reply['triangle_index'] and reply['vertex_indices']==faces[23291].tolist()
        assert abs(reply['distance_m']-t)<2e-8 and np.max(np.abs(np.array(reply['anchor_m'])-pick))<2e-8
        hits.append((reply['triangle_index'],reply['distance_m'],reply['anchor_m']))
    assert abs(hits[0][1]-hits[1][1])>.002
    return {'ordinary_legacy_rig_report_exact':True,'identical_canonical_joints_and_axes':True,
            'only_declared_clips_advertised':True,'paired_cheek_centroids_m':centers,'same_ray_old_and_new':hits}


def refusals(exe,work,plain):
    yes=face_scene(plain,.8,-.5); checks={}
    def failure(tag,source,cmd,code):
        src=work/(tag+'.json')
        if isinstance(source,bytes):src.write_bytes(source)
        else:write(src,source)
        snapshot=src.read_bytes(); suffix='.png' if cmd[0]=='render' else '.glb'
        fresh=work/(tag+'.missing'+suffix); prior=work/(tag+'.keep'+suffix); prior.write_bytes(b'protected original\0')
        for out in (fresh,prior):
            args=[src if v=='SRC' else out if v=='OUT' else v for v in cmd]
            err=run(exe,*args,ok=False)['error'];assert err['code'] in ((code,) if isinstance(code,str) else code),(tag,err)
            assert not fresh.exists() and prior.read_bytes()==b'protected original\0' and src.read_bytes()==snapshot
        checks[tag]={'code':err['code'],'path':err['path'],'source_and_existing_destination_exact':True}
    e=['export','--scene','SRC','--out','OUT']
    for tag,a,code in (('null',None,'invalid_json'),('array',[.5,.5],'invalid_json'),('empty',{},'invalid_json'),
                       ('unknown-key',{'jaw_width':.5,'cheek_depth':.5,'angle':0},'invalid_json'),
                       ('wrong-type',{'jaw_width':'1','cheek_depth':0},'invalid_json'),
                       ('null-field',{'jaw_width':None,'cheek_depth':0},'invalid_json'),
                       ('missing-field',{'jaw_width':.4},'invalid_json'),
                       ('over-positive',{'jaw_width':1.001,'cheek_depth':0},'invalid_range'),
                       ('over-negative',{'jaw_width':0,'cheek_depth':-1.001},'invalid_range')):
        doc=copy.deepcopy(yes);doc['objects'][0]['geometry']['facial_form']=a
        failure(tag,doc,e,code)
    overflow=compact(yes).replace(b'"cheek_depth":-0.5',b'"cheek_depth":1e1000');assert b'1e1000' in overflow
    failure('numeric-overflow',overflow,e,('invalid_json','invalid_range'))
    pos=copy.deepcopy(yes);pos['objects'][0]['position']=[0,0,8.0001];failure('translated-too-far',pos,e,'facial_form_precision')
    wrong=copy.deepcopy(yes);wrong['objects'][0]['geometry']['height']=1.7;failure('unsupported-body-shape',wrong,e,'facial_form_scope')
    bend=json.loads((ROOT/'examples/human-nose.commands.json').read_bytes())['commands'][0]['controller']
    saved={'joint':'lowerarm01.R','axis':[0,0,1],'angle_deg':9,'base_clip':'wave','base_seconds':.488}
    custom={'id':'nose','profile':'stock_nose_v1','parent':'head','triangle_index':346,
            'barycentric':[.2,.3,.5],'radius_m':.016,'axis':'x','angle_deg':3}
    for key,value in (('point_bend',bend),('joint_pose',saved),('custom_joint',custom)):
        a=copy.deepcopy(yes); a['objects'][0]['geometry'][key]=value
        failure(key,a,e,'facial_form_scope')
    stock=json.loads((ROOT/'examples/human-stock-top.scene.json').read_bytes())
    failure('attached-stock-top',face_scene(stock,.8,-.5),e,'facial_form_scope')
    nested=copy.deepcopy(yes);nested['objects'][0]['geometry']={'kind':'modified','source':yes['objects'][0]['geometry'],
        'modifiers':[{'kind':'rotate','degrees':[0,5,0]}]};failure('wrapped-human',nested,e,'facial_form_scope')
    for clip in ('idle','jaw','wave'):
        failure(clip+'-animation',yes,['export-animation','--scene','SRC','--clip',clip,'--out','OUT'],'facial_form_scope')
        failure(clip+'-snapshot',yes,['render','--scene','SRC','--clip',clip,'--width','50','--height','50','--out','OUT'],'facial_form_scope')
    failure('manual-walk',yes,['render','--scene','SRC','--clip','walk','--actor',ACTOR,
             '--pose-joint','head','--pose-axis','0,0,1','--pose-angle-deg','7','--out','OUT'],'facial_form_scope')
    failure('stock-animation',yes,['export-animation','--scene','SRC','--actor',ACTOR,'--clip','walk','--fps','60',
             '--stock-athletic-top','--out','OUT'],'stock_garment_profile')
    filename=write(work/'desktop.json',yes)
    err=run(exe,'window','--scene',filename,'--smoke-frames',1,ok=False)['error']
    assert err['code']=='facial_form_scope',err
    checks['desktop']={'code':err['code'],'path':err['path'],'refused_before_window_creation':True}
    source=write(work/'failed-batch.json',plain); snap=source.read_bytes()
    command=write(work/'failed.commands.json',batch({'op':'modify_object','id':ACTOR,'position':[.125,0,0]},
                                                 edit(face_scene(plain,.3,1.01))))
    dest=work/'failed.output.json';dest.write_bytes(b'not changed\0');absent=work/'should-not-exist.json'
    for target in (dest,absent,source):
        err=run(exe,'apply','--scene',source,'--commands',command,'--out',target,ok=False)['error']
        assert err['code']=='invalid_range' and err['path'].startswith('commands[1].'),err
        assert source.read_bytes()==snap and dest.read_bytes()==b'not changed\0' and not absent.exists()
    checks['failed_batch_after_one_valid_command']={'code':err['code'],'path':err['path'],'source_and_existing_destination_exact':True}
    return checks


def green(exe,old,work,q,neutral,faces,with_intersections):
    plain=stock_scene(); base=write(work/'canonical.json',plain); oldp,oldn,_=static_geometry(q,neutral,faces,0.,0.)
    chosen=(.8,-.5); chosen_scene=face_scene(plain,*chosen); active=write(work/'declared.json',chosen_scene)
    e_base=work/'base.glb'; e_now=work/'active.glb'
    run(old,'export','--scene',base,'--out',e_base); nom,n0,f0=glb_prim(e_base)
    same_float_actual(nom,oldp,'old frozen GLB P');assert (f0==faces).all()
    cases={}; exam_world=None
    for j,c in [(a,b) for a in (-1.,0.,1.) for b in (-1.,0.,1.)]+[chosen]:
        p,n,_=static_geometry(q,neutral,faces,j,c)
        inp=write(work/'var.json',face_scene(plain,j,c)); run(exe,'export','--scene',inp,'--out',e_now)
        pp,nn,ii=glb_prim(e_now);same_float_actual(pp,p,(j,c));assert (ii==faces).all()
        delta=np.any(pp.view('<u4')!=nom.view('<u4'),1);star=np.unique(faces[delta[faces].any(1)])
        outside=np.ones(len(pp),dtype=bool);outside[star]=False
        same_float_actual(n0[outside],nn[outside],'unchanged normals outside one-ring')
        assert np.max(np.abs(nn-n))<2e-6 and np.max(np.abs(np.linalg.norm(nn.astype('f8'),axis=1)-1.))<2e-6
        cases[f'{j:g},{c:g}']={'P_sha256':digest(pt_words(pp)),'N_sha256':digest(pt_words(nn)),
                             'native_glb_sha256':digest(e_now.read_bytes()),'changed_P_rows':int(delta.sum()),
                             'exact_outside_one_ring_N_rows':int(outside.sum())}
        if (j,c)==(0.,0.):assert e_base.read_bytes()==e_now.read_bytes()
        if (j,c)==chosen:exam_world=(pp,nn)
    assert exam_world is not None
    shapes={}
    for i in (0,1):
        baked=write(work/'baked.json',view_scene(bake_scene(plain,exam_world[0],faces),i))
        source=write(work/'coarse-view.json',view_scene(plain,i)); variant=write(work/'face-view.json',view_scene(chosen_scene,i))
        rgbold=png(old,source,work/'old-view.png');rgbnew=png(exe,variant,work/'new-view.png')
        rgbref=png(old,baked,work/'baked-view.png')
        assert np.array_equal(rgbnew,rgbref) and (work/'new-view.png').read_bytes()==(work/'baked-view.png').read_bytes()
        num=int(np.any(rgbold!=rgbnew,axis=2).sum());assert num>150
        removed=png(exe,source,work/'restored-view.png'); assert np.array_equal(rgbold,removed)
        assert (work/'old-view.png').read_bytes()==(work/'restored-view.png').read_bytes()
        shapes[str(i)]={'png_sha256':digest((work/'new-view.png').read_bytes()),'RGB_sha256':digest(rgbnew.tobytes()),'old_rgb_sha256':digest(rgbold.tobytes()),'changed_pixels':num}
    displaced=copy.deepcopy(chosen_scene); origin=np.array([.375,-.25,.125],dtype='<f4');displaced['objects'][0]['position']=origin.tolist()
    dt=write(work/'at-position.json',displaced);gt=work/'at-position.glb';run(exe,'export','--scene',dt,'--out',gt)
    act,_,ind=glb_prim(gt);same_float_actual(act,exam_world[0]+origin,'one rigid post-form world placement');assert (ind==faces).all()
    animation={}; old_animation={}
    for clip in ('Idle','Walk','Run','Wave','Jaw'):
        e0=work/(clip+'-frozen.glb'); e1=work/(clip+'-unmodified.glb')
        run(old,'export-animation','--scene',base,'--clip',clip,'--fps',24,'--out',e0)
        run(exe,'export-animation','--scene',base,'--clip',clip,'--fps',24,'--out',e1)
        assert e0.read_bytes()==e1.read_bytes(),clip
        animation[clip]={'old_exact_ordinary_native_glb':digest(e0.read_bytes())}
        if clip not in ('Walk','Run'):e0.unlink();e1.unlink();continue
        old_animation[clip]=e0
        idx=work/(clip+'-facial.glb');run(exe,'export-animation','--scene',active,'--actor',ACTOR,'--clip',clip,'--fps',24,'--out',idx)
        a=glb_anim(e0);b=glb_anim(idx);same_float_actual(b[0],exam_world[0],clip+' independently expected animated bind P');same_float_actual(b[1],exam_world[1],clip+' independently expected animated bind N')
        ma=a[-1].copy(); mb=b[-1].copy();ma.pop('shader_bind_P_sha256');mb.pop('shader_bind_P_sha256');assert ma==mb
        assert b[0].shape==a[0].shape and (a[2]==b[2]).all() and (a[3]==b[3]).all() and a[4].tobytes()==b[4].tobytes()
        if with_intersections:
            support=np.any(b[0].view('<u4')!=a[0].view('<u4'),axis=1); touched=support[faces].any(1)
            raw=[]
            for i,t in enumerate(a[-2]):
                pre,pn=skin_pose(*a[:2],a[3],a[4],a[5][i]);new,nn=skin_pose(*b[:2],b[3],b[4],b[5][i])
                supports=np.linalg.norm(nn,axis=1); assert np.isfinite(new).all() and np.max(np.abs(supports-1))<2e-6
                assert np.array_equal(pre[~support],new[~support])
                cross_old=normals_and_cross(pre,faces);cross_new=normals_and_cross(new,faces)
                margin=np.sum(cross_old*cross_new,1)/np.sum(cross_old*cross_old,1);assert np.min(margin)>.45
                cmp0,poly0=proper_pair_sets(pre,faces,touched);cmp1,poly1=proper_pair_sets(new,faces,touched)
                assert not(cmp1-cmp0 or poly1-poly0),(clip,i,sorted(cmp1-cmp0),sorted(poly1-poly0))
                raw.append({'key':i,'time_seconds':float(t),'proper_pair_ids':sorted(cmp1),'coplanar_pair_ids':sorted(poly1),
                            'nonflipped_area_fraction':float(np.min(margin))})
            animation[clip]['tested_emitted_authored_key_faces']=raw
        do=write(work/'posed-old-view.json',view_scene(plain,1)); dn=write(work/'posed-new-view.json',view_scene(chosen_scene,1))
        contrasts=[]
        for key in (0,len(a[-2])//2,len(a[-2])-1):
            args=('--clip',clip,'--time',float(a[-2][key]))
            before=png(old,do,work/'pose-old.png',*args); mod=png(exe,dn,work/'pose-new.png',*args)
            changed=int(np.any(before!=mod,axis=2).sum());assert changed>150,(clip,key,changed)
            replay=png(exe,dn,work/'pose-repeat.png',*args);assert np.array_equal(mod,replay)
            unchanged=png(exe,do,work/'pose-control.png',*args);assert np.array_equal(before,unchanged)
            contrasts.append({'key':key,'before_rgb':digest(before.tobytes()),'native_changed_rgb':digest(mod.tobytes()),'changed_pixels':changed})
        animation[clip].update({'native_body_unchanged_bind_rows_weights_tracks':ma,'native_default_render_snapshots':contrasts,
                                'positive_facial_animated_glb':digest(idx.read_bytes())})
    return {'authored_static_faces':cases,'static_views':shapes,'placement_exact_f32':True,'animation':animation,
        'typed_refusals':refusals(exe,work,plain),'rig_surface':verify_rig_surface(exe,old,base,active,nom,exam_world[0],faces),
        'transactions':verify_persist(exe,old,work)}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('exe',type=Path);p.add_argument('--red',action='store_true');p.add_argument('--old',type=Path);p.add_argument('--with-intersections',action='store_true');p.add_argument('--receipt',type=Path,required=True)
    args=p.parse_args();exe=args.exe.resolve();exe_sha=digest(exe.read_bytes())
    if args.red: assert exe_sha==OLD
    q,neutral,faces,math=frozen_math()
    with tempfile.TemporaryDirectory(prefix='rozz-face-',dir=args.receipt.resolve().parent) as t:
        work=Path(t)
        if not args.red:
            assert args.old is not None
            old=args.old.resolve(); assert digest(old.read_bytes())==OLD
            data={'exe_sha256':exe_sha,'old_exe_sha256':OLD,'actual':green(exe,old,work,q,neutral,faces,args.with_intersections)}
        else:
            data={'exe_sha256':exe_sha,'math':math,'actual':red(exe,work,q,neutral,faces)}
        if args.red and args.with_intersections:
            ex={c:work/(c+'.glb') for c in ('Walk','Run')}
            data['frozen_animation']={}
            for clip,path in ex.items():
                run(exe,'export-animation','--scene',work/'old.json','--clip',clip,'--fps',24,'--out',path)
                data['frozen_animation'][clip]={'glb_sha256':digest(path.read_bytes()),**glb_anim(path)[-1]}
            data['source_and_pose_crossing_oracle']=intersection_receipt(q,neutral,faces,ex)

    with args.receipt.open('x') as out:out.write(json.dumps(data,sort_keys=True,indent=2)+'\n')
    print(digest(args.receipt.read_bytes()),args.receipt)


if __name__=='__main__':main()
