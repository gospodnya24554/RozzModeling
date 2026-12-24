#!/usr/bin/env python3
"""Independent closed-GLB structural and pose witness; does not execute the product."""
import argparse
import collections
import hashlib
import json
import math
import struct
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def read_exact(source):
    raw = source.read_bytes()
    assert struct.unpack_from('<4sII', raw) == (b'glTF', 2, len(raw))
    jn, jt = struct.unpack_from('<I4s', raw, 12)
    bn, bt = struct.unpack_from('<I4s', raw, 20 + jn)
    assert jt == b'JSON' and bt == b'BIN\0' and (jn % 4, bn % 4) == (0, 0)
    assert 28 + jn + bn == len(raw)
    return raw, json.loads(raw[20:20+jn]), raw[28+jn:]


class Oracle:
    def __init__(self, path):
        self.raw, self.d, self.bin = read_exact(path)
        doc = self.d
        assert doc['scene'] == 0 and len(doc['scenes']) == len(doc['skins']) == len(doc['buffers']) == 1
        assert set(doc) == {'asset', 'scene', 'scenes', 'nodes', 'meshes', 'materials', 'skins', 'animations', 'buffers', 'bufferViews', 'accessors'}
        assert doc['buffers'][0] == {'byteLength': len(self.bin)}
        self.skin = doc['skins'][0]
        self.joints = self.skin['joints']
        self.root = self.skin['skeleton']
        self.nodes = doc['nodes']
        parents = {}
        for i, v in enumerate(self.nodes):
            for child in v.get('children', []):
                assert child in self.joints and child not in parents and child != self.root
                parents[child] = i
        self.parents = parents
        self.root_order = [i for i in doc['scenes'][0]['nodes'] if i != self.root]
        assert len(set(self.root_order)) == len(self.root_order) and set(self.root_order).isdisjoint(self.joints)
        assert sorted(self.joints + self.root_order) == list(range(len(self.nodes)))
        assert [i for i in self.joints if i not in parents] == [self.root]
        assert all(self.nodes[i].get('scale', [1., 1., 1.]) == [1., 1., 1.] for i in self.joints)
        assert all(set(self.nodes[n]) == {'mesh', 'name', 'skin'} and self.nodes[n]['skin'] == 0 for n in self.root_order)
        assert sorted(self.nodes[n]['mesh'] for n in self.root_order) == list(range(len(doc['meshes'])))
        self.parts = []
        self.material_order = []
        self.owners = []
        self.max_rounding = 0.
        self.wide_counts = [0]*5
        for i in self.root_order:
            node = self.nodes[i]
            [part] = doc['meshes'][node['mesh']]['primitives']
            attrs = part['attributes']
            assert set(attrs).issubset({'POSITION', 'NORMAL', 'JOINTS_0', 'WEIGHTS_0', 'COLOR_0'})
            p, n, j, w = [self.attr(attrs[k]) for k in ('POSITION', 'NORMAL', 'JOINTS_0', 'WEIGHTS_0')]
            f = self.attr(part['indices']).reshape(-1, 3)
            c = self.attr(attrs['COLOR_0']) if 'COLOR_0' in attrs else None
            self.owners.extend([part['indices'], *attrs.values()])
            assert p.shape == n.shape == (len(j),3) and j.shape == w.shape == (len(j),4)
            assert np.isfinite(p).all() and np.isfinite(n).all()
            assert np.max(abs(np.einsum('ij,ij->i', n, n) - 1.)) < 1e-4
            assert np.isfinite(w).all() and (w >= 0).all() and (w <= 1).all()
            weights = w.astype('float64')
            rounding = float(np.max(np.abs(weights.sum(axis=1)-1.)))
            self.max_rounding = max(self.max_rounding, rounding)
            assert rounding <= 4e-7
            active = (weights > 0).sum(axis=1)
            assert np.all(weights[active==1].sum(axis=1)==1.)
            self.wide_counts = list(map(int, np.asarray(self.wide_counts) + np.bincount(active, minlength=5)))
            for joints, mass in zip(j, w):
                live = joints[mass>0]
                assert live.size == np.unique(live).size
            assert (j < len(self.joints)).all()
            assert (f < len(p)).all()
            assert c is None or c.shape==p.shape and np.isfinite(c).all() and (c>=0.).all() and (c<=1.).all()
            self.material_order.append(part['material'])
            self.parts.append((node['name'], p.astype('float64'), n.astype('float64'), j, weights, f.astype(np.uint32), c))
        assert set(self.material_order) == set(range(len(doc['materials'])))
        self.materials = []
        for mat in doc['materials']:
            pbr = mat['pbrMetallicRoughness']
            assert mat.get('alphaMode','OPAQUE')=='OPAQUE' and pbr['baseColorFactor'][-1]==1
            assert set(mat)=={'name','doubleSided','pbrMetallicRoughness'}
            vals = pbr['baseColorFactor'][:3] + [pbr['roughnessFactor'],pbr['metallicFactor']]
            assert all(math.isfinite(v) and 0<=v<=1 for v in vals) and vals[3]>=.04
            self.materials.append((np.asarray(vals,dtype='<f4'),mat['doubleSided']))
        self.slots = {node:i for i,node in enumerate(self.joints)}
        self.restp = np.asarray([self.nodes[i].get('translation',[0,0,0]) for i in self.joints],dtype='float64')
        self.restq = np.asarray([self.nodes[i].get('rotation',[0,0,0,1]) for i in self.joints],dtype='float64')
        self.owners.append(self.skin['inverseBindMatrices'])
        self.inverse = self.attr(self.skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1).astype('float64')
        assert len(self.inverse)==len(self.joints) and np.isfinite(self.inverse).all()
        assert np.all(self.inverse[:,3,:]==[0,0,0,1])
        matrix = self.inverse[:,:3,:3]
        assert np.max(np.abs(matrix.transpose(0,2,1)@matrix-np.eye(3))) <= 2e-4
        assert np.max(np.abs(np.linalg.det(matrix)-1)) <= 2e-4
        self.clips = {}
        for clip in doc['animations']:
            name=clip['name']
            assert name not in self.clips
            samplers=clip['samplers']
            time_input=samplers[0]['input']
            self.owners.append(time_input)
            keytimes=self.attr(time_input).ravel().astype('float64')
            assert np.isfinite(keytimes).all() and keytimes[0]>=0. and np.all(keytimes[1:]>keytimes[:-1])
            assert len(clip['channels'])==len(samplers)
            assert sorted(channel['sampler'] for channel in clip['channels'])==list(range(len(samplers)))
            used=[]
            tracks=[]
            for channel in clip['channels']:
                sampler=samplers[channel['sampler']]
                assert sampler['input']==time_input and sampler.get('interpolation','LINEAR')=='LINEAR'
                kind=channel['target']['path']
                idx=self.slots[channel['target']['node']]
                assert (idx,kind) not in used
                used.append((idx,kind))
                self.owners.append(sampler['output'])
                values=self.attr(sampler['output']).astype('float64')
                assert len(values)==len(keytimes) and np.isfinite(values).all()
                if kind=='rotation':
                    assert values.shape[1]==4 and np.max(np.abs(np.einsum('ij,ij->i', values, values)-1.)) <=1e-4
                    series=Slerp(keytimes,Rotation.from_quat(values))
                else:
                    assert kind=='translation' and values.shape[1]==3
                    series=values
                tracks.append((idx,kind,series))
            self.clips[name]=(keytimes,tracks)
        assert sorted(self.owners)==list(range(len(doc['accessors'])))
        assert sorted(a['bufferView'] for a in doc['accessors'])==list(range(len(doc['bufferViews'])))
        end=0
        for at,view in sorted((v.get('byteOffset',0),v) for v in doc['bufferViews']):
            assert at>=end and at%4==0 and set(self.bin[end:at])<= {0}
            end=at+view['byteLength']
        assert end==len(self.bin)

    def attr(self,i):
        acc=self.d['accessors'][i]; v=self.d['bufferViews'][acc['bufferView']]
        n={'SCALAR':1,'VEC3':3,'VEC4':4,'MAT4':16}[acc['type']]
        typ={5123:'<u2',5125:'<u4',5126:'<f4'}[acc['componentType']]
        at=v.get('byteOffset',0)+acc.get('byteOffset',0)
        values=np.frombuffer(self.bin,dtype=typ,count=acc['count']*n,offset=at).reshape(-1,n)
        assert not acc.get('normalized',False) and not v.get('byteStride') and v['buffer']==0
        assert at+values.nbytes<=v.get('byteOffset',0)+v['byteLength']
        for field,reduce in [('min',np.min),('max',np.max)]:
            if field in acc:
                assert np.array_equal(reduce(values,axis=0),np.asarray(acc[field],dtype=values.dtype)),(field,i)
        return values

    def matrices(self,name,times):
        keytimes,tracks=self.clips[name]
        r=np.broadcast_to(self.restq,(len(times),)+self.restq.shape).copy()
        p=np.broadcast_to(self.restp,(len(times),)+self.restp.shape).copy()
        for i,kind,series in tracks:
            if kind=='rotation':
                r[:,i]=series(times).as_quat()
            else:
                p[:,i]=np.stack([np.interp(times,keytimes,lane) for lane in series.T],axis=-1)
        local=np.zeros((len(times),len(self.joints),4,4))
        local[:,:,:3,:3]=Rotation.from_quat(r.reshape(-1,4)).as_matrix().reshape(len(times),-1,3,3)
        local[:,:,:3,3]=p
        local[:,:,3,3]=1.
        world=np.empty_like(local)
        done=set()
        def render(node):
            i=self.slots[node]
            if node not in done:
                parent=self.parents.get(node)
                world[:,i]=local[:,i] if parent is None else render(parent)@local[:,i]
                done.add(node)
            return world[:,i]
        for j in self.joints: render(j)
        return world@self.inverse

    def pose(self, palette):
        linear=palette[:,:3,:3]
        nt=np.linalg.inv(linear).transpose(0,2,1)
        for label,p,n,j,w,f,c in self.parts:
            hp=(np.einsum('vkij,vj->vki',linear[j],p)+palette[j,:3,3])*w[:,:,None]
            hn=np.einsum('vkij,vj->vki',nt[j],n)*w[:,:,None]
            p32=(hp.sum(1)/w.sum(1,keepdims=True)).astype('<f4')
            dual=hn.sum(1)
            mag=np.linalg.norm(dual,axis=1,keepdims=True)
            assert np.isfinite(mag).all() and np.all(mag[:,0]> w.sum(1)*1e-4)
            n32=(dual/mag).astype('<f4')
            assert np.isfinite(p32).all() and np.abs(p32).max()<8192. and np.isfinite(n32).all()
            yield label,p32,n32,f,c


def topology(p,f):
    """Native f32 static_mesh's strict smooth-normal check, independently."""
    a,b,c=f.T
    normal=np.cross(p[b]-p[a], p[c]-p[a])
    perface=(normal[:,0]*normal[:,0]+normal[:,1]*normal[:,1])+normal[:,2]*normal[:,2]
    faces=np.flatnonzero(perface<np.float32(1e-24))
    a=np.zeros_like(p)
    np.add.at(a, f.ravel(), np.repeat(normal,3,axis=0))
    perv=((a[:,0]*a[:,0]+a[:,1]*a[:,1])+a[:,2]*a[:,2]).astype('<f4')
    cancels=np.flatnonzero((perv<=0)|~np.isfinite(perv))
    return faces, cancels, float(np.min(perface)), float(np.min(perv))


def proof(path, fps):
    model=Oracle(path)
    stats={}
    verts=sum(len(p) for _,p,*_ in model.parts)
    tris=sum(len(f) for *_,f,_ in model.parts)
    for name,(keys,track) in model.clips.items():
        grid=[float(keys[0])+i/fps for i in range(65) if float(keys[0])+i/fps <= float(keys[-1])]
        assert 2<=len(grid)<=64
        checks=sorted(set([*keys,*grid]+[(a+b)/2. for a,b in zip(keys,keys[1:])]))
        examples=[]; min_nrm=float('inf'); min_tri=float('inf'); first=None; bounds=[]
        for t,palette in zip(checks,model.matrices(name,checks)):
            for label,p,n,f,c in model.pose(palette):
                small,cancel,least_tri,least_nrm=topology(p,f)
                min_tri=min(min_tri,least_tri)
                min_nrm=min(min_nrm,least_nrm)
                if len(small) or len(cancel):
                    examples.append([t,label,small[:16].tolist(),cancel[:16].tolist()])
                if t==keys[0]:
                    bounds.append([p.min(0).tolist(), p.max(0).tolist()])
        stats[name]={'keys':len(keys),'tracks':len(track),'end':float(keys[-1]),'grid':grid,'checked_distinct_times':len(checks),'strict_static_mesh_failing_part_poses':len(examples),'first_failures':examples[:18],'min_cross_length_squared':min_tri,'min_accumulated_normal_squared':min_nrm,'first_bounds':[np.min([b[0] for b in bounds],axis=0).tolist(),np.max([b[1] for b in bounds],axis=0).tolist()]}
    return {'sha256':hashlib.sha256(model.raw).hexdigest(),'bytes':len(model.raw),'json_bytes':len(model.raw)-len(model.bin)-28,'bin_bytes':len(model.bin),'parts':len(model.parts),'joints':len(model.joints),'nodes':len(model.nodes),'roots':model.root_order,'vertices':verts,'triangles':tris,'views':len(model.d['bufferViews']),'material_order':model.material_order,'unique_materials':len(model.materials),'rgb_rows':sum(len(c) for *_,c in model.parts if c is not None),'weights_histogram':model.wide_counts,'max_weight_mass_error':model.max_rounding,'clips':stats}


BO_SHA = '23687b89ab7111a79e436361f0f7c4a9b594a138329be37a3d3678a6184dcd2d'
WIDTH, HEIGHT, FPS = 320, 240, 24
PLAY = 'play-external-rig'


def write_native(scene, path):
    with path.open('x') as out:
        json.dump(scene, out, separators=(',', ':'), allow_nan=False)
    assert path.stat().st_size < 2*1024*1024


def authored_scene(model, palette, camera, light):
    from base64 import b64encode
    def encoded(a, typ):
        return b64encode(a.astype(typ, copy=False).tobytes()).decode('ascii')
    scene = dict(version=1, camera=camera, light=light, objects=[])
    for i, (_, pos, nrm, idx, rgb) in enumerate(model.pose(palette)):
        factors, sided = model.materials[model.material_order[i]]
        geometry = dict(kind='mesh_compact' if rgb is None else 'mesh_compact_rgb',
                        positions=encoded(pos, '<f4'), normals=encoded(nrm, '<f4'),
                        indices='u16le:'+encoded(idx, '<u2'))
        if rgb is not None:
            geometry['rgb_f32le']=encoded(rgb, '<f4')
        scene['objects'].append(dict(id=f'authored-part-{i+1}', double_sided=sided,
             position=[0.,0.,0.], material=dict(base_color=factors[:3].tolist(),
             roughness=float(factors[3]), metallic=float(factors[4])), geometry=geometry))
    return scene


def direct(binary, source, out, name, fps=FPS, width=WIDTH, height=HEIGHT, *extra):
    from verify_external_skin_pose import run
    return run(binary, PLAY, '--asset', source, '--clip', name, '--fps', fps,
              '--width', width, '--height', height, '--out', out, *extra)


def frozen_no_write(issued, source, room):
    from verify_external_skin_pose import refused, run, sha
    exact=room/'frozen-expected-new-cmd.png'
    p=room/'frozen-expected-old-package.rig.scene.json'
    typed_direct=refused(direct(issued,source,exact,'Walk'),'usage','play-external-rig')
    typed_old=refused(run(issued,'import-external-rig','--asset',source,'--blend-four-weights','--out',p),
                      'input_too_large','--asset')
    assert not exact.exists() and not p.exists() and sha(source.read_bytes())==BO_SHA
    return dict(issued_sha256=sha(issued.read_bytes()), unchanged_source_sha256=BO_SHA,
                frozen_direct=typed_direct, frozen_old_package=typed_old)


def compare_full(engine, issued, source, room, model):
    from PIL import Image
    from reference_scene_png import inspect_png
    from verify_external_skin_pose import good, sha
    from verify_external_rig_apng import apng
    report={}
    depth_dir=room/'pose_oracles'
    depth_dir.mkdir()
    witness=[]
    for name in ('Walk','Run'):
        out=room/(name+'.png')
        got=good(direct(engine,source,out,name))
        assert got['animation']==name and got['scope']=='external_rig_direct_apng'
        assert (got['backend'],got['fps'],got['width'],got['height'],got['plays'])==('software',FPS,WIDTH,HEIGHT,1)
        assert [x['name'] for x in got['clips']]==['Walk','Run']
        assert got['joints']==163 and got['primitives']==40 and got['nodes']==203
        assert got['vertices']==25_381 and got['triangles']==48_789 and got['material_slots']==18
        assert got['accessors']==got['buffer_views']==232 and got['mesh_root_order']==model.root_order
        assert got['material_order']==model.material_order and got['double_sided_primitives']==40
        assert got['vertex_color_rows']==4315 and got['weight_mode']=='blend_four'
        assert got['three_weight_vertices']==4034 and got['four_weight_vertices']==5783
        assert got['blended_vertices']==14601 and got['output_bytes']==out.stat().st_size
        assert got['work']==dict(source_reads=1,source_bytes=1_660_968,base64_decodes=0,
              profile_parses=1,timeline_rows_validated=81,track_rows_validated=1134,
              vertex_rows_validated=25381,bind_rows_validated=163,index_rows_validated=146367,renderers=1),got['work']
        timeline,_=model.clips[name]
        times=[float(timeline[0])+i/FPS for i in range(64) if float(timeline[0])+i/FPS<=float(timeline[-1])]
        assert got['times_seconds']==times and len(times)==got['frames']==(29 if name=='Walk' else 20)
        pairs=[]
        for t in times:
            i=bisect_time(timeline,t)
            pairs.append([i,i] if timeline[i]==t else [i-1,i])
        assert got['intervals']==pairs
        frames=apng(out,WIDTH,HEIGHT,FPS)
        differences=[]
        with Image.open(out) as rendered:
            assert rendered.n_frames==len(times)
            for i,(time, palette) in enumerate(zip(times, model.matrices(name,times),strict=True)):
                scene=authored_scene(model,palette,got['camera'],got['light'])
                control,png=room/('control.scene.json'),room/('control.png')
                write_native(scene,control)
                from verify_external_skin_pose import run
                good(run(issued, 'render','--scene',control,'--width',WIDTH,'--height',HEIGHT,
                         '--backend','cpu','--out',png))
                control_hash=inspect_png(png,WIDTH,HEIGHT)['pixel_sha256']
                if control_hash!=frames[i]:
                    rendered.seek(i)
                    with Image.open(png) as ctl:
                        a=np.asarray(rendered.convert('RGB')); b=np.asarray(ctl.convert('RGB'))
                        delta=np.abs(a.astype(np.int16)-b.astype(np.int16))
                        differences.append(dict(index=i,time=time,pixels=int(np.any(a!=b,axis=2).sum()),
                                                max_channel=int(delta.max()),pixel_sha256=control_hash))
                control.unlink(); png.unlink()
        for category,t in [('start',float(timeline[0])),('key',float(timeline[7])),
                           ('between',float((timeline[7]+timeline[8])/2.))]:
            path=depth_dir/(name+'-'+category+'.scene.json')
            palette=model.matrices(name,[t])[0]
            write_native(authored_scene(model,palette,got['camera'],got['light']),path)
            witness.append(dict(clip=name,time=t,scene=path.name))
        assert len(set(frames))>0.9*len(frames),frames
        report[name]=dict(receipt=got,apng_sha256=sha(out.read_bytes()),pixel_sha256=frames,
                          control_frames=len(times),cpu_rgb_mismatches=differences)
    (depth_dir/'cases.json').write_text(json.dumps(witness,indent=2)+'\n')
    assert sha(source.read_bytes())==BO_SHA
    return report


def bisect_time(times, t):
    from bisect import bisect_left
    return bisect_left(times,t)


def legacy_parity(issued, engine, room):
    from verify_external_skin_pose import good, run, sha
    from verify_external_rig_shared_roots import author
    source=room/'legacy two-root.glb'
    author(source)
    files=[]
    for label,binary in [('frozen',issued),('current',engine)]:
        packed=room/(label+'.rig.scene.json')
        pack=good(run(binary,'import-external-rig','--asset',source,'--out',packed))
        output=room/(label+' legacy.png')
        play=good(run(binary,PLAY,'--scene',packed,'--clip','Mantle turn','--fps',4,
                      '--width',195,'--height',153,'--out',output))
        pack.pop('out')
        play.pop('out')
        files.append([packed.read_bytes(),output.read_bytes(),pack,play])
    assert files[0]==files[1], 'unchanged packaged branch must match old bytes and receipt'
    return dict(package_sha256=sha(files[0][0]),apng_sha256=sha(files[0][1]),
                old_package_reads=files[0][3]['work']['package_reads'],
                old_base64_decodes=files[0][3]['work']['base64_decodes'])

def input_guards(engine, source, room):
    import copy
    from verify_external_skin_pose import refused, run, sha, write_glb
    actual=source.read_bytes()
    _, doc, data=read_exact(source)
    proofs={}
    leaf=room/'refused.png'
    def refuse(label,code,path,result):
        proofs[label]=refused(result,code,path)
        assert not leaf.exists()
    def wrong(label,code,path,change):
        d=copy.deepcopy(doc)
        b=bytearray(data)
        change(d,b)
        asset=room/(label+'.glb')
        write_glb(asset,d,b)
        expected=sha(asset.read_bytes())
        refuse(label,code,path,direct(engine,asset,leaf,'Walk'))
        assert sha(asset.read_bytes())==expected
    refuse('case-sensitive-name','external_rig_clip','--clip',direct(engine,source,leaf,'walk'))
    refuse('mixed-paths','usage',PLAY,direct(engine,source,leaf,'Walk',FPS,WIDTH,HEIGHT,'--scene','other.rig.scene.json'))
    refuse('missing-name','external_rig_clip','--clip',
           run(engine,PLAY,'--asset',source,'--out',leaf,'--fps',FPS,'--width',WIDTH,'--height',HEIGHT))
    refuse('grid-over-64','external_playback_budget','--fps',direct(engine,source,leaf,'Walk',60))
    refuse('frame-area','external_playback_budget','--width',direct(engine,source,leaf,'Walk',FPS,640,640))
    wrong('direct-uri','invalid_skeletal_glb','JSON',
          lambda d,b:d['buffers'][0].update(uri='never-open-external.bin'))
    wrong('unused-material','invalid_skeletal_glb','materials',
          lambda d,b:d['materials'].append(copy.deepcopy(d['materials'][0])))
    wrong('missing-material','invalid_skeletal_glb','materials',
          lambda d,b:d['meshes'][4]['primitives'][0].pop('material'))
    wrong('out-of-range-material','invalid_skeletal_glb','materials',
          lambda d,b:d['meshes'][-1]['primitives'][0].update(material=len(d['materials'])))
    wrong('selected-alpha-blend','unsupported_skeletal_snapshot','materials',
          lambda d,b:d['materials'][0].update(alphaMode='BLEND'))
    wrong('duplicate-root','invalid_skeletal_glb','scenes.nodes',
          lambda d,b:d['scenes'][0]['nodes'].__setitem__(1,d['scenes'][0]['nodes'][2]))
    wrong('cross-owner-mesh','invalid_skeletal_glb','nodes.mesh',
          lambda d,b:d['nodes'][-1].update(mesh=0))
    wrong('nonidentity-root','unsupported_skeletal_snapshot','nodes.mesh',
          lambda d,b:d['nodes'][-1].update(translation=[0.00001,0,0]))
    wrong('oversized-primitive-aggregate','external_rig_budget','meshes',
          lambda d,b:d['accessors'][d['meshes'][1]['primitives'][0]['attributes']['POSITION']].update(count=32768))
    wrong('sampler-for-unselected-mesh','invalid_skeletal_glb','animations.target',
          lambda d,b:d['animations'][1]['channels'][-1]['target'].update(node=d['scenes'][0]['nodes'][-1]))
    wrong('over-256-tables','invalid_skeletal_glb','JSON',
          lambda d,b:d['accessors'].extend([copy.deepcopy(d['accessors'][0])]*25))
    wrong('over-192-joints','invalid_skeletal_glb','JSON',
          lambda d,b:d['skins'][0]['joints'].extend([0]*30))
    wrong('unknown-attribute','invalid_skeletal_glb','JSON',
          lambda d,b:d['meshes'][-1]['primitives'][0]['attributes'].update(TEXCOORD_0=0))
    cap=room/'oversize.glb'
    with cap.open('xb') as f: f.truncate(2*1024*1024+1)
    refuse('raw-file-cap','input_too_large','--asset',direct(engine,cap,leaf,'Walk'))
    sent=room/'existing.png'; sent.write_bytes(b'old independent sentinel')
    proofs['no-clobber']=refused(direct(engine,source,sent,'Walk'),'output_conflict','--out')
    assert sent.read_bytes()==b'old independent sentinel'
    assert source.read_bytes()==actual and not leaf.exists()
    canceled=room/'still-refused.rig.scene.json'
    proofs['old-package-unchanged']=refused(run(engine,'import-external-rig','--asset',
                         source,'--blend-four-weights','--out',canceled),'input_too_large','--asset')
    assert not canceled.exists()
    return proofs


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bo',type=Path,required=True,help='unchanged archived bo-aster.glb')
    ap.add_argument('--issued',type=Path,help='pinned R123 executable')
    ap.add_argument('--engine',type=Path,help='candidate or released R124 executable')
    ap.add_argument('--work',type=Path,required=True,help='new witness directory')
    a=ap.parse_args()
    a.work.mkdir(parents=True,exist_ok=False)
    model=Oracle(a.bo)
    assert hashlib.sha256(model.raw).hexdigest()==BO_SHA
    result=dict(model=proof(a.bo,FPS))
    if a.issued:
        result['frozen']=frozen_no_write(a.issued.resolve(),a.bo.resolve(),a.work)
    if a.engine:
        assert a.issued is not None
        result['current_sha256']=hashlib.sha256(a.engine.read_bytes()).hexdigest()
        result['clips']=compare_full(a.engine.resolve(),a.issued.resolve(),a.bo.resolve(),a.work,model)
        result['guards']=input_guards(a.engine.resolve(),a.bo.resolve(),a.work)
        result['old_package_parity']=legacy_parity(a.issued.resolve(),a.engine.resolve(),a.work)
    (a.work/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    if a.engine:
        # An independently evaluated f64 pose and static Scene path are not
        # required to round every RGB pixel identically. Report every changed
        # pixel and bound both count and magnitude. The raw-light and exact
        # dyadic controls are in the Rust tests.
        assert all(d['pixels']<=3 and d['max_channel']<=12 for c in result['clips'].values()
                   for d in c['cpu_rgb_mismatches']), 'independent frozen CPU frame mismatch: see receipt'
