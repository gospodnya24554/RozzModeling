#!/usr/bin/env python3
"""Actual R137 RED / R138 stdio proof for bounded direct creature previews."""

import argparse
import base64
from contextlib import contextmanager
import copy
import hashlib
import json
from pathlib import Path
import queue
import struct
import subprocess
import tempfile
import threading
import zipfile
import zlib

from reference_scene_png import decoded_reference_rgb

ISSUED = '3b976b3bf22d1e29ee60a78900c0d0ce96aa713c097851bbdcd232c16d194348'
SOURCE = 'd0119932000787c934c42a9ae552b6f1662974cda3d1374f5d25dbdb05d8f536'
MODERN = {'io.modelcontextprotocol/protocolVersion': '2026-07-28',
          'io.modelcontextprotocol/clientCapabilities': {}}
W, H = 157, 111
RUNNER, RIDGE, HUMAN = 'Дюнник', 'ridge-2', 'adult_manikin'
RIG, PREVIEW = 'scene_inspect_rig', 'scene_preview'
BOUNDS = {RUNNER: {'Idle': 2.5, 'Walk': 1.24}, RIDGE: {'Idle': 3., 'Walk': 1.4}}
SAMPLES = [('Walk', 0., 0.), ('Walk', .44, 0.), ('Idle', 0., 0.),
           ('Idle', .8, 0.), ('Idle', .8, -16.), ('Idle', None, 0.), ('Walk', None, 0.)]


def sha(value):
    return hashlib.sha256(value.read_bytes() if isinstance(value, Path) else value).hexdigest()


def dump(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()


def f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


def actor(ident, family, seed, x, material):
    return {'id': ident, 'position': [x, 0, 0],
            'geometry': {'kind': 'creature', 'family': family, 'seed': seed,
                         'length': 2.4, 'build': 0, 'limb_span': 1, 'tail_ratio': 1},
            'material': {'base_color': material, 'roughness': .65, 'metallic': 0}}


def scene():
    return {'version': 1, 'camera': {'eye': [4.1, 2.3, 5.2], 'target': [0, .45, .05], 'fov_y_deg': 36},
            'light': {'direction': [-.66, .82, .42], 'color': [1, .92, .79], 'intensity': 3.2},
            'objects': [actor(RUNNER, 'dune_runner', 48291, -.9, [.22, .39, .16]),
                        actor(RIDGE, 'ridge_stalker', 81537, .9, [.48, .24, .12]),
                        {'id':'floor','position':[0,-.08,0], 'geometry':{'kind':'box','size':[8,.16,8]},
                         'material':{'base_color':[.19,.24,.31],'roughness':.8,'metallic':0}}]}


def held_human(human):
    result = copy.deepcopy(human)
    result['objects'][0]['geometry']['joint_pose'] = {
        'joint':'lowerarm01.R','axis':[0,0,1],'angle_deg':15,'base_clip':'wave','base_seconds':.48749998}
    return result


def textured_context(project):
    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I',zlib.crc32(tag+data))

    png = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR',struct.pack('>IIBBBBB',2,2,8,2,0,0,0))
           + chunk(b'IDAT',zlib.compress(bytes([0,24,64,233,80,224,1])*2)) + chunk(b'IEND',b''))
    result = copy.deepcopy(project)
    result['images'] = [base64.b64encode(png).decode()]
    result['objects'].append({'id':'painted-context','position':[0,0,-1.7],
        'geometry':{'kind':'mesh','positions':[[-.5,0,0],[.5,0,0],[0,1,0]],'indices':[0,1,2],
                    'normals':[[0,0,1]]*3,'uv':[[0,0],[1,0],[.5,1]]},
        'material':{'base_color':[.5,.5,.5],'roughness':.7,'metallic':0},
        'base_color_texture':{'image':0,'alpha_factor':1}})
    return result


def cli(exe, root, *args):
    result = subprocess.run([exe, *args], cwd=root, stdin=subprocess.DEVNULL, capture_output=True, timeout=30)
    assert result.returncode == 0 and not result.stderr, (args, result.stderr)
    value = json.loads(result.stdout)
    assert value['ok'] is True, value
    return value


@contextmanager
def server(exe, project, *, legacy=False):
    # The caller supplies one launch scene. After first scene_open, take away
    # its path; subsequent inspect/preview/rollback must use in-memory state.
    raw = dump(project)
    with tempfile.TemporaryDirectory(prefix='rozz-creature-mcp-') as name:
        wd = Path(name)
        path = wd/'entry.json'
        renamed = wd/'unavailable.json'
        path.write_bytes(raw)
        proc = subprocess.Popen([exe, 'mcp', '--scene', path], cwd=wd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, encoding='utf-8')
        rows = queue.Queue()
        seq = 0

        def read():
            for line in proc.stdout:
                rows.put(line)
            rows.put('')

        thread = threading.Thread(target=read, daemon=True)
        thread.start()

        def rpc(method, args, notify=False):
            nonlocal seq
            seq += 1
            data = {'jsonrpc': '2.0', 'method': method, 'params': args if legacy else {**args, '_meta': MODERN}}
            if not notify:
                data['id'] = seq
            proc.stdin.write(dump(data).decode())
            proc.stdin.flush()
            if notify:
                return None
            output = json.loads(rows.get(timeout=20))
            assert output['id'] == seq and 'error' not in output, output
            return output['result']

        def tool(name, args=None, error=None):
            result = rpc('tools/call', {'name': name, 'arguments': args or {}})
            assert result['isError'] == (error is not None), result
            content = result['content']
            assert 1 <= len(content) <= 2 and content[0]['type'] == 'text', result
            report = json.loads(content[0]['text'])
            if legacy:
                assert 'structuredContent' not in result, result
            else:
                assert result['structuredContent'] == report, result
            if error is not None:
                assert (report['error']['code'], report['error']['path']) == error and len(content) == 1, (name, args, result)
            image = None
            if len(content) == 2:
                assert (content[1]['type'], content[1]['mimeType']) == ('image', 'image/png'), result
                image = base64.b64decode(content[1]['data'], validate=True)
            if name == 'scene_open' and path.exists():
                path.rename(renamed)
            return report, image

        try:
            if legacy:
                init = rpc('initialize', {'protocolVersion': '2025-03-26', 'capabilities': {},
                                         'clientInfo': {'name':'creature-preview-witness','version':'1'}})
                assert init['protocolVersion'] == '2025-03-26'
                rpc('notifications/initialized', {}, notify=True)
            yield rpc, tool
            proc.stdin.close()
            assert proc.wait(timeout=10) == 0 and not proc.stderr.read()
            thread.join(timeout=3)
            assert not thread.is_alive() and rows.get_nowait() == '' and rows.empty()
            assert set(q.name for q in wd.iterdir()) == {renamed.name} and renamed.read_bytes() == raw
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)


def listed(rpc):
    tools = rpc('tools/list', {})['tools']
    by_name = {row['name']: row for row in tools}
    assert len(by_name) == len(tools)
    return by_name


def handle(tool):
    report, no = tool('scene_open')
    assert no is None and (report['revision'], report['undo_depth'], report['redo_depth']) == (0,0,0)
    return report['scene_id']


def inspect(tool, sid):
    return tool('scene_inspect', {'scene_id':sid,'full':True})[0]


def request(sid, actor_id, clip, at, yaw=0., revision=0):
    return {'scene_id':sid, 'actor':actor_id, 'width':W, 'height':H, 'yaw_deg':yaw,
            'creature_clip':{'clip':clip,'time_seconds':at,'expected_revision':revision}}


def png_measure(raw):
    result, samples, _ = decoded_reference_rgb(raw, W, H)
    assert result['nonuniform'] and len(samples) == W*H*3
    return {'png_sha256': sha(raw), 'rgb_sha256': sha(samples)}, samples


def cli_png(exe, root, project, name, ident=None, clip=None, at=None):
    src = root/(name+'.scene.json')
    png = root/(name+'.png')
    src.write_bytes(dump(project))
    extra = [] if clip is None else ['--actor', ident, '--clip', clip.lower(), '--time', repr(at)]
    cli(exe, root, 'render', '--scene', src, '--backend', 'cpu', '--width', str(W), '--height', str(H),
        *extra, '--out', png)
    return png_measure(png.read_bytes())


def report_wires(report):
    return {k:v for k,v in report.items() if k != 'scene_id'}


def old_human(exe, root, project, tag, *, legacy):
    with server(exe, project, legacy=legacy) as (_, tool):
        sid = handle(tool)
        before = inspect(tool, sid)
        explicit, _ = tool(RIG, {'scene_id':sid,'actor':HUMAN})
        implicit, _ = tool(RIG, {'scene_id':sid})
        assert explicit == implicit and explicit['rig']['actor'] == HUMAN
        report, raw = tool(PREVIEW, {'scene_id':sid,'width':W,'height':H})
        assert inspect(tool, sid) == before
        (root/(tag+'.png')).write_bytes(raw)
        return {'rig':sha(dump(explicit['rig'])), 'preview':report_wires(report), 'frame':png_measure(raw)[0],
                'scene':sha(dump(before['scene']))}


def old_held_human(exe, root, project, tag):
    with server(exe, held_human(project)) as (_, tool):
        sid = handle(tool)
        original = inspect(tool,sid)
        base = {'scene_id':sid,'width':W,'height':H}
        blocked,_ = tool(PREVIEW,base,error=('saved_joint_pose_required',HUMAN))
        report,raw = tool(PREVIEW,{**base,'actor':HUMAN,'saved_joint_pose':True})
        assert report['joint_pose']['joint'] == 'lowerarm01.R' and inspect(tool,sid) == original
        (root/(tag+'.png')).write_bytes(raw)
        return {'preview':report_wires(report),'frame':png_measure(raw)[0], 'static_refusal':blocked['error']}


def freeze(exe, source, root):
    p = scene()
    (root/'source.scene.json').write_bytes(dump(p))
    human = json.loads(source.read('RozzModeling-recovery-137/examples/human.scene.json'))
    (root/'historical-human.scene.json').write_bytes(dump(human))
    refs = {}
    for ident, joint_count, legs in ((RUNNER, 17, 4), (RIDGE, 23, 6)):
        rig = cli(exe, root, 'inspect-rig', '--scene', root/'source.scene.json','--actor',ident)['rig']
        assert rig['actor'] == ident and rig['rig_kind'] == 'procedural_creature_v1'
        assert len(rig['joints']) == joint_count and rig['legs'] == legs
        assert {k['name']:f32(k['seconds']) for k in rig['clips']} == {k:f32(v) for k,v in BOUNDS[ident].items()}
        (root/f'{ident}-rig.json').write_bytes(dump(rig))
        idle, a = cli_png(exe, root, p, f'{ident}-Idle', ident,'Idle',.8)
        walk, b = cli_png(exe, root, p, f'{ident}-Walk', ident,'Walk',.44)
        changed = sum(a[i:i+3] != b[i:i+3] for i in range(0,len(a),3))
        assert changed > 100, (ident, changed)
        refs[ident] = {'rig':sha(dump(rig)), 'Idle':idle, 'Walk':walk, 'changed_pixels':changed}
    with server(exe, p) as (rpc, tool):
        tools = listed(rpc)
        assert 'creature_clip' not in tools[PREVIEW]['inputSchema']['properties']
        sid = handle(tool)
        before = inspect(tool, sid)
        bad_rig, _ = tool(RIG, {'scene_id':sid,'actor':RUNNER}, error=('not_human','actor'))
        bad_pose, _ = tool(PREVIEW, request(sid,RUNNER,'Idle',.8), error=('invalid_arguments','arguments'))
        old_actor, _ = tool(PREVIEW, {'scene_id':sid,'width':W,'height':H,'actor':RUNNER}, error=('invalid_arguments','actor'))
        _, raw = tool(PREVIEW, {'scene_id':sid,'width':W,'height':H})
        assert inspect(tool, sid) == before
        (root/'issued-creature-bind.png').write_bytes(raw)
    human_new = old_human(exe,root,human,'issued-human-modern',legacy=False)
    human_old = old_human(exe,root,human,'issued-human-legacy',legacy=True)
    assert human_new == human_old
    held = old_held_human(exe,root,human,'issued-held-human')
    return {'issued_elf_sha256': ISSUED,'issued_source_sha256':SOURCE,'rig_refusal':bad_rig['error'],
            'preview_refusal':bad_pose['error'], 'old_actor_refusal':old_actor['error'], 'references':refs,
            'old_bind_png':png_measure(raw)[0], 'old_human':human_new, 'old_held_human':held,'tool_names':list(tools),
            'other_tool_schemas':{n:sha(dump(v)) for n,v in tools.items() if n not in (RIG,PREVIEW)}}


def verify_frame(tool, sid, exe, root, project, actor_id, clip, at, yaw, revision, label):
    report, image = tool(PREVIEW, request(sid,actor_id,clip,at,yaw,revision))
    assert image is not None and report['png_bytes'] == len(image) <= 96*1024
    assert (report['revision'], report['actor'], report['width'], report['height'], report['yaw_deg']) == (revision,actor_id,W,H,yaw)
    assert report['creature_clip']['clip'] == clip and f32(report['creature_clip']['time_seconds']) == f32(at)
    assert report['camera']['target'] == [f32(x) for x in project['camera']['target']]
    if yaw:
        assert report['camera']['eye'] != [f32(x) for x in project['camera']['eye']]
    else:
        assert report['camera']['eye'] == [f32(x) for x in project['camera']['eye']]
    p = copy.deepcopy(project)
    p['camera'] = report['camera']
    reference, cpu = cli_png(exe,root,p,'reference-'+label,actor_id,clip,at)
    measured, mcp = png_measure(image)
    assert cpu == mcp, (label, measured, reference)
    (root/('mcp-'+label+'.png')).write_bytes(image)
    return {'mcp':measured,'native':reference,'sample':report_wires(report),'container_exact':measured==reference}


def verify(candidate, issued, root, red):
    p = scene()
    human = json.loads((root/'historical-human.scene.json').read_bytes())
    frames = {}
    for ident in (RUNNER,RIDGE):
        with server(candidate,p,legacy=ident == RIDGE) as (rpc, tool):
            tools = listed(rpc)
            assert list(tools) == red['tool_names']
            assert {n:sha(dump(v)) for n,v in tools.items() if n not in (RIG,PREVIEW)} == red['other_tool_schemas']
            schema = tools[PREVIEW]['inputSchema']['properties']['creature_clip']
            assert schema['additionalProperties'] is False
            assert set(schema['required']) == {'expected_revision','time_seconds','clip'}
            assert schema['properties']['clip']['enum'] == ['Idle','Walk']
            for name in (RIG,PREVIEW):
                assert tools[name]['annotations']['readOnlyHint'] is True and tools[name]['annotations']['openWorldHint'] is False
            sid = handle(tool)
            start = inspect(tool,sid)
            rig, _ = tool(RIG,{'scene_id':sid,'actor':ident,'expected_revision':0})
            assert rig['revision'] == 0 and sha(dump(rig['rig'])) == red['references'][ident]['rig']
            for step,(clip,time,yaw) in enumerate(SAMPLES):
                at = BOUNDS[ident][clip] if time is None else time
                label = f'{ident}-{step}-{clip}'
                frames[label] = verify_frame(tool,sid,issued,root,p,ident,clip,at,yaw,0,label)
            assert inspect(tool,sid) == start
    for legacy in (False,True):
        tag = 'actual-human-legacy' if legacy else 'actual-human-modern'
        assert old_human(candidate,root,human,tag,legacy=legacy) == red['old_human']
    assert old_held_human(candidate,root,human,'actual-held-human') == red['old_held_human']
    mixed = copy.deepcopy(p)
    mixed['objects'].append(human['objects'][0])
    with server(issued,mixed) as (_,tool):
        sid = handle(tool)
        old_mixed_rig = tool(RIG,{'scene_id':sid})[0]['rig']
        assert old_mixed_rig['actor'] == HUMAN
    with server(candidate,mixed) as (_,tool):
        sid = handle(tool)
        assert tool(RIG,{'scene_id':sid})[0]['rig'] == old_mixed_rig
        assert tool(RIG,{'scene_id':sid,'actor':HUMAN})[0]['rig'] == old_mixed_rig
        assert sha(dump(tool(RIG,{'scene_id':sid,'actor':RIDGE})[0]['rig'])) == red['references'][RIDGE]['rig']
    guards = {}
    with server(candidate,p) as (_,tool):
        sid = handle(tool)
        start = inspect(tool,sid)
        plain = {'scene_id':sid,'width':W,'height':H}
        assert png_measure(tool(PREVIEW,plain)[1])[0] == red['old_bind_png']
        base = request(sid,RUNNER,'Walk',.44)
        opt = base['creature_clip']
        for name, tool_name, args, code, path in [
            ('legacy-actor',PREVIEW,{**plain,'actor':RUNNER},'invalid_arguments','actor'),
            ('implicit-actor',PREVIEW,{k:v for k,v in base.items() if k!='actor'},'invalid_arguments','actor'),
            ('non-creature',PREVIEW,{**base,'actor':'floor'},'creature_preview_scope','actor'),
            ('unresolved-actor',PREVIEW,{**base,'actor':'/tmp/input.glb'},'creature_preview_scope','actor'),
            ('unknown-clip',PREVIEW,{**base,'creature_clip':{**opt,'clip':'Run'}},'creature_clip','creature_clip.clip'),
            ('negative-time',PREVIEW,{**base,'creature_clip':{**opt,'time_seconds':-.0001}},'invalid_arguments','creature_clip.time_seconds'),
            ('too-late-time',PREVIEW,{**base,'creature_clip':{**opt,'time_seconds':2.5}},'creature_time','creature_clip.time_seconds'),
        ]:
            report,_ = tool(tool_name,args,error=(code,path))
            guards[name] = report['error']
        assert inspect(tool,sid) == start
    with server(candidate,p) as (_,tool):
        sid = handle(tool)
        start = inspect(tool,sid)
        base = request(sid,RUNNER,'Walk',.44)
        opt = base['creature_clip']
        for name, tool_name, args, error in [
            ('missing-revision',PREVIEW,{**base,'creature_clip':{'clip':'Walk','time_seconds':.44}},('invalid_arguments','creature_clip.expected_revision')),
            ('selector-is-path',PREVIEW,{**base,'creature_clip':'/tmp/clip.glb'},('invalid_arguments','creature_clip')),
            ('selector-extra',PREVIEW,{**base,'creature_clip':{**opt,'path':'/tmp/clip.glb'}},('invalid_arguments','creature_clip')),
            ('saved-mode',PREVIEW,{**base,'saved_joint_pose':True},('creature_preview_scope','creature_clip')),
            ('custom-mode',PREVIEW,{**base,'custom_joint_pose':{}},('creature_preview_scope','creature_clip')),
            ('pick-mode',PREVIEW,{**base,'painted_sample_receipt':True},('creature_preview_scope','creature_clip')),
            ('draft-mode','scene_preview_draft',base,('invalid_arguments','arguments')),
            ('foreign-backend',PREVIEW,{**base,'backend':'gpu'},('invalid_arguments','arguments')),
        ]:
            guards[name] = tool(tool_name,args,error=error)[0]['error']
        assert inspect(tool,sid) == start
    posed = copy.deepcopy(p)
    posed['objects'].append(held_human(human)['objects'][0])
    for tag,project,error in [
        ('persisted-human-pose',posed,('saved_joint_pose_required',HUMAN)),
        ('textured-context',textured_context(p),('creature_preview_scope','creature_clip')),
    ]:
        with server(candidate,project) as (_,tool):
            sid = handle(tool)
            start = inspect(tool,sid)
            guards[tag] = tool(PREVIEW,request(sid,RUNNER,'Idle',.8),error=error)[0]['error']
            assert inspect(tool,sid) == start
    with server(candidate,p) as (_,tool):
        first, second = handle(tool),handle(tool)
        a0,b0 = inspect(tool,first),inspect(tool,second)
        moved = copy.deepcopy(p)
        moved['objects'][0]['position'] = [-.67,.07,.17]
        cmd = {'op':'modify_object','id':RUNNER,'position':moved['objects'][0]['position']}
        apply = {'scene_id':first,'expected_revision':0,'batch':{'version':1,'commands':[cmd]}}
        assert tool('scene_apply',apply)[0]['revision'] == 1
        after = inspect(tool,first)
        stale = request(first,RUNNER,'Idle',.8)
        guards['stale-preview'] = tool(PREVIEW,stale,error=('revision_conflict','creature_clip.expected_revision'))[0]['error']
        guards['stale-inspect'] = tool(RIG,{'scene_id':first,'actor':RUNNER,'expected_revision':0},error=('revision_conflict','expected_revision'))[0]['error']
        guards['view-size'] = tool(PREVIEW,{**request(first,RUNNER,'Idle',.8,revision=1),'width':193},error=('creature_preview_budget','preview'))[0]['error']
        frames['edited-A'] = verify_frame(tool,first,issued,root,moved,RUNNER,'Idle',.8,0.,1,'edited-A')
        frames['untouched-B'] = verify_frame(tool,second,issued,root,p,RUNNER,'Idle',.8,0.,0,'untouched-B')
        later = {**apply,'expected_revision':1,'batch':{'version':1,'commands':[cmd,{'op':'delete_object','id':'absent'}]}}
        guards['late-edit'] = tool('scene_apply',later,error=('unknown_id','commands[1].id'))[0]['error']
        assert inspect(tool,first) == after and inspect(tool,second) == b0
        assert tool('scene_undo',{'scene_id':first,'expected_revision':1})[0]['revision'] == 2
        assert inspect(tool,first)['scene'] == a0['scene']
        assert tool('scene_redo',{'scene_id':first,'expected_revision':2})[0]['revision'] == 3
        assert inspect(tool,first)['scene'] == after['scene'] and inspect(tool,second) == b0
    return {'frames':frames,'guards':guards,'legacy_human_unchanged':True,'mixed_implicit_human_unchanged':True,
            'state_unchanged_after_pose_and_failures':True,'independent_handles_and_undo_redo':True}


def main():
    if not __debug__:
        raise SystemExit('verification requires assertions, omit -O')
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('issued','issued-source','work'):
        ap.add_argument('--'+name, type=Path, required=True)
    ap.add_argument('--candidate',type=Path)
    ap.add_argument('--candidate-sha256')
    ap.add_argument('--frozen',type=Path)
    ap.add_argument('--frozen-sha256')
    a = ap.parse_args()
    exe,root = a.issued.resolve(),a.work.resolve()
    assert sha(exe)==ISSUED and sha(a.issued_source)==SOURCE
    if a.candidate:
        assert a.candidate.resolve()!=exe and sha(a.candidate)==a.candidate_sha256 and a.candidate_sha256!=ISSUED
        assert sha(a.frozen)==a.frozen_sha256
    root.mkdir()
    with zipfile.ZipFile(a.issued_source) as z:
        red = freeze(exe,z,root)
    f = root/'R138-mcp-creature-RED.json'
    f.write_bytes(dump(red))
    print(sha(f),f,flush=True)
    if a.candidate:
        assert f.read_bytes()==a.frozen.read_bytes()
        result = verify(a.candidate.resolve(),exe,root,red)
        assert sha(a.candidate)==a.candidate_sha256 and sha(exe)==ISSUED
        out = root/'R138-mcp-creature-candidate.json'
        out.write_bytes(dump({'candidate_sha256':a.candidate_sha256,'frozen_red_sha256':a.frozen_sha256,**result}))
        print(sha(out),out)


if __name__ == '__main__':
    main()
