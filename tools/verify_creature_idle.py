#!/usr/bin/env python3
"""Independent issued-R136 and analytic anchor gates for both procedural Idle clips."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import tempfile

import numpy as np

import verify_procedural_creatures as model

ROOT = Path(__file__).resolve().parents[1]
OLD = 'db2f1580038d21ed3c0490724304525eadd0339bdd8da894b2b667994017ab11'
FROZEN = '512998860970c934cd6452ada34d8513243505ed4b95c40f8f941c8cc5f7baca'
SECONDS = {'dune_runner': 2.5, 'ridge_stalker': 3.0}
LOW_FRACTION = .006
ROOT_DROP = .0010
KEY_TOL_M = 8e-6
MID_TOL_M = {4: .0005, 24: .00015}


def instances():
    out = [(f'{family}-{seed}', model.params(family, seed))
           for family, seed in itertools.product(model.FAMILIES, model.SEEDS)]
    out.extend((f'{family}-bounded-{tag}', model.params(family, seed,
                build=build, limb_span=span, tail_ratio=tail, length=length))
               for family in model.FAMILIES
               for tag, seed, build, span, tail, length in (
                   ('low', 0, -1., .8, 1.2, .8), ('high', 0xffffffff, 1., 1.2, .8, 4.)))
    return out


def digest_file(path):
    return model.sha(path.read_bytes())


def dump(path, value):
    with path.open('x') as out:
        json.dump(value, out, sort_keys=True, indent=2, allow_nan=False)
        out.write('\n')
    return path


def objcopy(obj):
    return json.loads(json.dumps(obj))


def axis_rot(axis, angle):
    c, s = np.cos(angle), np.sin(angle)
    if axis == 0:
        return np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def swing(a, b):
    """Independent Rodrigues alignment; no use of generated Idle tracks."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    x, y, z = np.cross(a, b)
    cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3) + cross + (cross @ cross) / (1. + a @ b)


def slerp(a, b, t):
    dot = float(a @ b)
    if dot < 0.:
        b, dot = -b, -dot
    if dot > .999995:
        v = (1. - t) * a + t * b
        return v / np.linalg.norm(v)
    angle = np.arccos(np.clip(dot, -1., 1.))
    return (np.sin((1. - t) * angle) * a + np.sin(t * angle) * b) / np.sin(angle)


class Bind:
    def __init__(self, path):
        doc, ac = model.glb(path)
        self.p, self.n, self.faces = model.prim(doc, ac)
        skin, = doc['skins']
        ids = skin['joints']
        index = {node: i for i, node in enumerate(ids)}
        self.parents = [-1] * len(ids)
        for i, node in enumerate(ids):
            for ch in doc['nodes'][node].get('children', []):
                self.parents[index[ch]] = i
        assert self.parents[0] == -1 and all(0 <= p < i for i, p in enumerate(self.parents[1:], 1))
        self.names = [doc['nodes'][i]['name'] for i in ids]
        self.paws = [i for i, name in enumerate(self.names) if name.startswith('paw')]
        self.local = np.array([doc['nodes'][i].get('translation', [0, 0, 0]) for i in ids], dtype='f8')
        self.rest_rot = np.array([doc['nodes'][i].get('rotation', [0, 0, 0, 1]) for i in ids], dtype='f8')
        assert np.array_equal(self.rest_rot, np.repeat([[0., 0., 0., 1.]], len(ids), axis=0))
        self.inverse = ac(skin['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1).astype('f8')
        attr = doc['meshes'][0]['primitives'][0]['attributes']
        self.joints = ac(attr['JOINTS_0'])
        self.weights = ac(attr['WEIGHTS_0'])
        self.native_ids = ids
        self.doc, self.ac = doc, ac
        self.bind = self.fk(self.local, np.repeat([np.eye(3)], len(ids), axis=0))
        assert np.max(np.abs(self.bind @ self.inverse - np.eye(4))) < 4e-7
        assert len(self.paws) in (4, 6)
        self.ptri = self.p[self.faces].astype('f8')
        self.bind_cross = np.cross(self.ptri[:, 1] - self.ptri[:, 0], self.ptri[:, 2] - self.ptri[:, 0])
        self.bind_cross_sq = np.sum(self.bind_cross ** 2, axis=1)

    def fk(self, p, r):
        out = np.repeat([np.eye(4)], len(self.names), axis=0)
        for i, j in enumerate(self.parents):
            out[i, :3, 3], out[i, :3, :3] = p[i], r[i]
            if j >= 0:
                out[i] = out[j] @ out[i]
        return out

    def skin(self, posed):
        mats = (posed @ self.inverse)[self.joints]
        p = np.sum((np.einsum('nvij,nj->nvi', mats[:, :, :3, :3], self.p) + mats[:, :, :3, 3])
                   * self.weights[:, :, None], axis=1)
        n = np.sum(np.einsum('nvij,nj->nvi', mats[:, :, :3, :3], self.n) * self.weights[:, :, None], axis=1)
        assert np.isfinite(p).all() and np.isfinite(n).all()
        return p, n / np.linalg.norm(n, axis=1)[:, None]

    def ideal(self, recipe, t):
        t01 = t / SECONDS[recipe['family']]
        p, r = self.local.copy(), np.repeat([np.eye(3)], len(self.names), axis=0)
        if t01 in (0., 1.):
            return self.fk(p, r), 1.
        full = 2. * np.pi * t01
        pulse = np.sin(np.pi * t01) ** 2
        root_shift = np.array([0., -recipe['length'] * ROOT_DROP * pulse, 0.])
        p[0] += root_shift
        r[1] = axis_rot(0, -.032 * pulse) @ axis_rot(1, .020 * pulse * np.sin(full))
        for i in range(3):
            j = self.names.index(f'tail{i+1}')
            r[j] = axis_rot(1, (.028, .105, .130)[i] * pulse * np.sin(full - .46 * i))
        margin = 1.
        b = self.bind[:, :3, 3]
        for paw in self.paws:
            knee = self.parents[paw]
            hip = self.parents[knee]
            ha, hb = b[knee] - b[hip], b[paw] - b[knee]
            a, z = np.linalg.norm(ha), np.linalg.norm(hb)
            delta = b[paw] - (b[hip] + root_shift)
            gap = np.linalg.norm(delta)
            margin = min(margin, gap - abs(a - z), a + z - gap)
            assert margin > 1e-5, (paw, margin)
            u = delta / gap
            # Intersection circle of the upper and lower bone spheres; choose
            # its point toward the original bend plane.
            v = ha - (ha @ u) * u
            assert np.linalg.norm(v) > 1e-5
            distance = (a*a - z*z + gap*gap) / (2.*gap)
            bend = distance * u + np.sqrt((a - distance) * (a + distance)) * v / np.linalg.norm(v)
            r[hip] = swing(ha, bend)
            lower = swing(hb, delta - bend)
            r[knee] = r[hip].T @ lower
            r[paw] = lower.T
        return self.fk(p, r), margin

    def weights_and_geometry_same(self, other):
        assert self.names == other.names and self.parents == other.parents
        for key in ('p', 'n', 'faces', 'joints', 'weights', 'inverse', 'local', 'rest_rot'):
            assert getattr(self, key).tobytes() == getattr(other, key).tobytes(), key

    def to_local(self, pose):
        from scipy.spatial.transform import Rotation
        out = pose.copy()
        for i,j in enumerate(self.parents):
            if j >= 0:
                out[i] = np.linalg.inv(pose[j]) @ pose[i]
        return out[:, :3, 3], Rotation.from_matrix(out[:, :3, :3]).as_quat()

    def actual_tracks(self):
        clip, = self.doc['animations']
        assert clip['name'] == 'Idle'
        first = clip['samplers'][0]['input']
        index = {node: i for i, node in enumerate(self.native_ids)}
        data = {}
        for item in clip['channels']:
            s, target = clip['samplers'][item['sampler']], item['target']
            assert s['input'] == first and s['interpolation'] == 'LINEAR'
            arr = self.ac(s['output']).astype('f8')
            assert arr[0].tobytes() == arr[-1].tobytes(), target
            data[index[target['node']], target['path']] = arr
        assert (0, 'translation') in data and (0, 'rotation') not in data
        for (i, prop), value in data.items():
            if prop == 'translation':
                assert i == 0 and np.array_equal(value[:, (0, 2)], np.repeat([self.local[i, (0, 2)]], len(value), axis=0))
                assert np.array_equal(value[0], self.local[i])
            else:
                assert np.array_equal(value[0], self.rest_rot[i])
        return self.ac(first).ravel(), data

    def actual(self, rows, key, *, alpha=0.):
        p, q = self.local.copy(), self.rest_rot.copy()
        for (i, prop), values in rows.items():
            if prop == 'translation':
                p[i] = values[key] if not alpha else (1. - alpha) * values[key] + alpha * values[key+1]
            else:
                q[i] = values[key] if not alpha else slerp(values[key], values[key+1], alpha)
        return self.fk(p, np.array([model.quaternion(rot) for rot in q]))

    def measure(self, recipe, worlds, low, tol):
        p, n = self.skin(worlds)
        wanted = self.bind[self.paws]
        actual = worlds[self.paws]
        offset = np.max(np.linalg.norm(actual[:, :3, 3] - wanted[:, :3, 3], axis=1))
        orient = np.max(np.abs(actual[:, :3, :3] - wanted[:, :3, :3]))
        floor = p[:, 1].min()
        sole = np.max(np.linalg.norm(p[low] - self.p[low], axis=1))
        area = p[self.faces]
        posed_cross = np.cross(area[:, 1] - area[:, 0], area[:, 2] - area[:, 0])
        oriented = np.min(np.sum(posed_cross*self.bind_cross, axis=1) / self.bind_cross_sq)
        assert offset <= tol and sole <= tol and floor >= -tol, (recipe, offset, orient, floor, sole, tol)
        assert orient <= (4e-6 if tol == KEY_TOL_M else .0012) and oriented > .35, (recipe, orient, oriented)
        return p, n, [float(offset), float(orient), float(floor), float(sole), float(oriented)]


def extrema(samples):
    m = np.asarray(samples)
    return {'paw_distance_m': float(m[:, 0].max()), 'paw_frame_matrix_residual': float(m[:, 1].max()),
            'whole_skin_min_floor_gap_m': float(m[:, 2].min()), 'low_skin_max_bind_displacement_m': float(m[:, 3].max()),
            'min_projected_bind_triangle_orientation_ratio': float(m[:, 4].min())}


def capture(exe, recipe, w, tag='fixture'):
    scene = model.scene(recipe)
    src = model.dump(w/(tag+'.json'), scene)
    walk = w/(tag+'-walk.glb')
    r = model.run(exe,'export-animation','--scene',src,'--actor','specimen','--clip','Walk','--fps',24,'--out',walk)
    assert r['clip'] == 'Walk'
    return src, Bind(walk), digest_file(walk)


def old_compat(exe, scene, root, name):
    result = {}
    for tag, opts in [('static', []), ('walk', ['--clip','Walk','--time',.44])]:
        src = model.dump(root/(name+'-shot.json'), scene)
        out = root/(name+'-'+tag+'.png')
        rgb = model.png(exe,src,out,*opts)
        result[tag+'_PNG'] = digest_file(out)
        result[tag+'_RGB'] = model.sha(rgb.tobytes())
    return result


def analytical_and_red(exe, work, baseline):
    proofs, native = {}, {}
    for name,g in instances():
        src,b,wh=capture(exe,g,work,name)
        low = b.p[:, 1] <= LOW_FRACTION*g['length']
        assert low.sum() > 25
        for k in b.paws:
            assert np.count_nonzero(low & np.any((b.joints==k)&(b.weights>.99),axis=1)) >= 5
        samples, margins = [], []
        for t in np.linspace(0., SECONDS[g['family']], 81):
            expected, reach = b.ideal(g,t)
            p,n,metrics=b.measure(g,expected,low,KEY_TOL_M)
            margins.append(reach);samples.append(metrics)
        interp = {}
        for fps, tol in MID_TOL_M.items():
            end = SECONDS[g['family']]
            pose = [b.to_local(b.ideal(g,t)[0]) for t in np.linspace(0.,end,int(end*fps)+1)]
            between = []
            for (p0,r0),(p1,r1) in zip(pose,pose[1:]):
                r = np.array([model.quaternion(slerp(q0,q1,.5)) for q0,q1 in zip(r0,r1)])
                between.append(b.measure(g,b.fk((p0+p1)*.5,r),low,tol)[2])
            interp[str(fps)] = {**extrema(between),'midpoint_count':len(between),'tol_m':tol}
        proofs[name]={'recipe':g, 'counts':[len(b.p),len(b.faces),int(low.sum())],
                      'max_authored_settle_m':ROOT_DROP*g['length'],'samples':len(samples),
                      'min_two_bone_reach_margin_m':min(margins), 'reference_linear_midpoints':interp,
                      **extrema(samples)}
        if 'bounded' in name:
            continue
        old_static=work/(name+'-static.glb');model.run(exe,'export','--scene',src,'--out',old_static)
        old_default=work/(name+'-default.glb');model.run(exe,'export-animation','--scene',src,'--fps',24,'--out',old_default)
        assert digest_file(old_default)==wh
        native[name]={'old_walk_glb':wh,'old_static_glb':digest_file(old_static)}
        native[name].update(old_compat(exe,model.scene(g,ground=True),work,name))
        err=[]
        for command, suffix in [('render','.png'),('export-animation','.glb')]:
            absent=work/('absent'+suffix);present=work/('occupied'+suffix);present.write_bytes(b'protected original')
            for d in (absent,present):
                e=model.run(exe,command,'--scene',src,'--clip','iDlE','--out',d,ok=False)['error']
                assert e['code']=='creature_clip' and not absent.exists() and present.read_bytes()==b'protected original'
                err.append(e)
        native[name]['prechange_refusals']=err
    for basename in ('human','amberback'):
        path=ROOT/'examples'/(basename+'.scene.json')
        native[basename]={}
        out=work/(basename+'.glb');model.run(exe,'export','--scene',path,'--out',out)
        native[basename]['static_glb']=digest_file(out)
        rgb=model.png(exe,path,work/(basename+'.png'))
        native[basename]['static_RGB']=model.sha(rgb.tobytes())
        if basename=='human':
            for clip in ('Idle','Walk','Run','Wave','Jaw'):
                out=work/(clip+'.glb');model.run(exe,'export-animation','--scene',path,'--clip',clip,'--fps',24,'--out',out)
                native[basename][clip]=digest_file(out)
    return {'issued_r136_sha256':baseline,'analytical_on_actual_issued_bind_and_skin':proofs,
            'real_red_and_old_controls':native,'scope':'independent f64 pre-edit stance/actual old typed refusal, not production output'}


def rendered_oracle(exe, recipe, bind, work, name):
    duration = SECONDS[recipe['family']]
    world = model.scene(recipe, ground=True)
    src = model.dump(work/(name+'-idle-shot.json'), world)
    dst = work/(name+'-native-pose.png')
    start = model.png(exe,src,dst,'--actor','specimen','--clip','iDlE','--time',0)
    start_sha = digest_file(dst)
    close = model.png(exe,src,dst,'--actor','specimen','--clip','Idle','--time',duration)
    assert np.array_equal(start,close) and start_sha == digest_file(dst)
    times, tracks = bind.actual_tracks()
    selected = [float(times[len(times)//3]), duration * .61]
    samples = []
    for i, t in enumerate(selected):
        desired = bind.ideal(recipe,t)[0]
        p, n = bind.skin(desired)
        independent = objcopy(world)
        body = independent['objects'].pop(0)
        body['geometry'] = {
            'kind':'mesh', 'positions':p.astype('<f4').tolist(),
            'normals':n.astype('<f4').tolist(), 'indices':bind.faces.ravel().tolist(),
        }
        independent['objects'].append(body)
        baked = model.dump(work/('baked-'+name+'.json'),independent)
        ref = model.png(exe,baked,work/(name+'-independently-baked-pose.png'))
        native = model.png(exe,src,dst,'--actor','specimen','--clip','Idle','--time',t)
        delta = np.abs(native.astype('i2') - ref.astype('i2'))
        different = int(np.count_nonzero(np.any(delta != 0,axis=2)))
        motion = int(np.count_nonzero(np.any(start != native,axis=2)))
        assert different <= 36 and delta.max() <= 15 and motion > 120, (name,t,different,int(delta.max()),motion)
        samples.append({'time_seconds':t,'authored_key':i==0,'native_RGB_sha256':model.sha(native.tobytes()),
                        'independent_baked_RGB_sha256':model.sha(ref.tobytes()),'pixels_different_vs_bake':different,
                        'largest_RGB_difference_vs_bake':int(delta.max()),'noticeably_moving_pixels_vs_exact_loop_start':motion})
    return {'native_loop_PNG_exact':start_sha, 'independent_baked_CPU_checks':samples}


def checked_idle_anim(exe, src, recipe, old, work, fps, filename):
    path = work/filename
    report = model.run(exe,'export-animation','--scene',src,'--actor','specimen','--clip','Idle','--fps',fps,'--out',path)
    duration = SECONDS[recipe['family']]
    assert (report['clip'],report['seconds'],report['joints'],report['fps'])==('Idle',duration,len(old.names),fps)
    rig = Bind(path)
    old.weights_and_geometry_same(rig)
    times, rows = rig.actual_tracks()
    assert times[0]==0. and times[-1]==duration and (np.diff(times)>0.).all()
    assert len(times)==int(duration*fps)+1==report['keys']
    assert len(rows)>=len(rig.names)-2
    keys, halfway = [], []
    want_m, want_r = 0., 0.
    low = rig.p[:,1] <= LOW_FRACTION*recipe['length']
    for k,t in enumerate(times):
        expect = rig.ideal(recipe,float(t))[0]
        got = rig.actual(rows,k)
        want_m = max(want_m,float(np.max(np.abs(got[:,:3,3] - expect[:,:3,3]))))
        want_r = max(want_r,float(np.max(np.abs(got[:,:3,:3] - expect[:,:3,:3]))))
        assert want_m<3e-6 and want_r<3e-5, (filename,k,want_m,want_r)
        keys.append(rig.measure(recipe,got,low,KEY_TOL_M)[2])
        if k+1 < len(times):
            mid = rig.actual(rows,k,alpha=.5)
            halfway.append(rig.measure(recipe,mid,low,MID_TOL_M[fps])[2])
    assert np.array_equal(rig.actual(rows,0),rig.actual(rows,len(times)-1))
    return rig, {'GLB_SHA256':digest_file(path),'duration_seconds':duration,'keys':len(times),
                 'placement':next((x.get('translation') for x in rig.doc['nodes']
                                   if x.get('name')=='Character placement'),[0,0,0]),
                 'same_bind_PNI_hierarchy_skin_weights_and_inverse_bind_as_legacy_Walk':True,
                 'exact_first_and_last_key_words':True,'independent_FK_max_rot_matrix_difference':want_r,
                 'independent_FK_max_joint_position_word_error_m':want_m,
                 'authored_keys':extrema(keys),'glTF_emitted_interval_midpoints':extrema(halfway)}


def verify_legacy_and_idle(exe, work, frozen):
    controls = frozen['real_red_and_old_controls']
    receipts, prior = {}, {}
    for name,g in instances():
        src,old,walk = capture(exe,g,work,name)
        first, stats24 = checked_idle_anim(exe,src,g,old,work,24,name+'-idle-24.glb')
        _, stats4 = checked_idle_anim(exe,src,g,old,work,4,name+'-idle-4.glb')
        receipts[name]={'24':stats24,'4':stats4}
        if name not in controls:
            continue
        if g['seed']==model.SEEDS[0]:
            receipts[name].update(rendered_oracle(exe,g,first,work,name))
        base = controls[name]
        assert walk==base['old_walk_glb']
        orig = work/(name+'-default.glb');model.run(exe,'export-animation','--scene',src,'--fps',24,'--out',orig)
        assert digest_file(orig)==walk
        static = work/(name+'-static.glb');model.run(exe,'export','--scene',src,'--out',static)
        assert digest_file(static)==base['old_static_glb']
        for key,v in old_compat(exe,model.scene(g,ground=True),work,name).items():
            assert v == base[key], (name,key)
        actor = model.run(exe,'inspect-rig','--scene',src,'--actor','specimen')['rig']
        assert [x['name'] for x in actor['clips']]==['Walk','Idle']
        assert actor['clips'][1]['seconds']==SECONDS[g['family']] and actor['clips'][1]['root_distance_m']==0
        prior[name]={'legacy_default_and_explicit_Walk_GLB_SHA256':walk,'legacy_static_GLB_SHA256':digest_file(static),
                     'legacy_static_and_Walk_CPU_RGB_and_PNG_equal':True}

    for name in ('human','amberback'):
        base=controls[name]
        path=ROOT/'examples'/(name+'.scene.json')
        dest=work/(name+'-ordinary.glb');model.run(exe,'export','--scene',path,'--out',dest)
        assert digest_file(dest)==base['static_glb']; prior[name]={'static_glb':base['static_glb']}
        rgb=model.png(exe,path,work/(name+'-ordinary.png'))
        assert model.sha(rgb.tobytes())==base['static_RGB']
        if name=='human':
            for clip in ('Idle','Walk','Run','Wave','Jaw'):
                a=work/(clip+'-ordinary-human.glb')
                model.run(exe,'export-animation','--scene',path,'--clip',clip,'--fps',24,'--out',a)
                assert digest_file(a)==base[clip];prior[name][clip]=base[clip]

    g=model.params()
    src=model.dump(work/'guard-creature.json',model.scene(g))
    spec=('--actor','specimen')
    guard={}
    for label,cmd,suffix,code in [
        ('time',('render','--clip','Idle','--time','2.55',*spec),'.png','creature_time'),
        ('fps',('export-animation','--clip','Idle','--fps','61',*spec),'.glb','invalid_range'),
        ('run',('export-animation','--clip','Run',*spec),'.glb','creature_clip'),
        ('wave',('render','--clip','Wave',*spec),'.png','creature_clip'),
        ('manual',('render','--clip','Idle','--pose-joint','head','--pose-axis','0,0,1',
                   '--pose-angle-deg','3',*spec),'.png','creature_clip'),
    ]:
        present=work/('keep'+suffix);present.write_bytes(b'protected original')
        absent=work/('unpublished'+suffix)
        for dest in (present,absent):
            res=model.run(exe,*cmd,'--scene',src,'--out',dest,ok=False)['error']
            assert res['code']==code and present.read_bytes()==b'protected original' and not absent.exists(),(label,res)
            guard[label]=res

    perturbed=[8.,-8.,8.]
    saved=model.dump(work/'portable.json',model.scene(g,position=perturbed))
    target=work/'moved';target.mkdir(); saved.replace(target/'reopened.json')
    old=Bind(work/'dune_runner-48291-walk.glb')
    a,checked=checked_idle_anim(exe,target/'reopened.json',g,old,work,24,'placed.glb')
    assert checked['placement']==perturbed
    original=Bind(work/'dune_runner-48291-idle-24.glb')
    first, data = original.actual_tracks(); placed, moved = a.actual_tracks()
    assert first.tobytes()==placed.tobytes() and data.keys()==moved.keys()
    assert all(v.tobytes()==moved[k].tobytes() for k,v in data.items())
    return {'native_idle':receipts,'legacy_exact':prior,'typed_refusals_no_clobber':guard,
            'moved_source_free_with_exact_local_idle_tracks_and_world_placement':checked}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--red',type=Path);mode.add_argument('--exe',type=Path)
    parser.add_argument('--baseline-sha',default=OLD,
                        help='explicit SHA of a rebuilt issued-R136 baseline, when the issued ELF is not retained')
    parser.add_argument('--frozen',type=Path);parser.add_argument('--frozen-sha',default=FROZEN)
    parser.add_argument('--candidate-sha');parser.add_argument('--receipt',type=Path,required=True)
    a=parser.parse_args();exe=(a.red or a.exe).resolve()
    with tempfile.TemporaryDirectory(prefix='rozz-idle-', dir=a.receipt.resolve().parent) as t:
        if a.red:
            assert digest_file(exe)==a.baseline_sha
            report=analytical_and_red(exe,Path(t),a.baseline_sha)
        else:
            assert a.candidate_sha==digest_file(exe) and digest_file(a.frozen)==a.frozen_sha
            pinned=json.loads(a.frozen.read_bytes());assert pinned['issued_r136_sha256']==a.baseline_sha
            report={'candidate_sha256':a.candidate_sha,'independent_R136_RED_SHA256':a.frozen_sha,
                    'baseline_elf_sha256':a.baseline_sha,'actual':verify_legacy_and_idle(exe,Path(t),pinned)}
    dump(a.receipt,report);print(digest_file(a.receipt),a.receipt)


if __name__=='__main__':
    main()
