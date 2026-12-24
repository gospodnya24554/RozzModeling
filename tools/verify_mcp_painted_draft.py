#!/usr/bin/env python3
"""Real MCP stdio RED, then exact two-angle painted edit and separate commit proof."""

import argparse
import base64
import copy
import json
import math
from pathlib import Path
import struct
import time

from verify_linear_base_color import COLORS, png
from verify_mcp_preview_draft import (HEIGHT, WIDTH, YAWS, STATUS, connection, draft_payload,
    observe, old_preview, pack, rgb_from_png, sha, snap, validate_pair)

R129 = '0e62eeea077efaaf54999720a3b637e082686abc9ae026790145c4d4042275da'
TOOL = 'scene_preview_draft'
SELECTOR = 'painted_source'
TARGET = 'painted-cobalt'
SIBLING = 'painted-ochre'
COVER = 'scalar-cover'
COORDS = {TARGET:[69,40], SIBLING:[118,45], COVER:[76,60]}
NEW = {TARGET:[.08,.72,.91], SIBLING:[.91,.067,.78]}
DEFAULT = {TARGET:[.85,.29,.12], SIBLING:[.27,.64,.31]}
STUDIO = Path(__file__).resolve().parents[1] / 'examples/studio.scene.json'


def encoded(data):
    return json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def native():
    def panel(id, x, filter):
        return {'id':id, 'position':[x,0,0],
            'geometry':{'kind':'mesh','positions':[[-.72,-.83,0],[.72,-.83,0],[.72,.83,0],[-.72,.83,0]],
                'normals':[[0,0,1]]*4,'uv':[[-.125,1.1875],[1.3125,1.125],[1.125,-.3125],[-.25,-.25]],
                'indices':[0,1,2,0,2,3]},
            'material':{'base_color':DEFAULT[id], 'roughness':.625, 'metallic':.125},
            'base_color_texture':{'image':0,'filter':filter,'alpha_factor':.27}}
    s={'version':1, 'images':[base64.b64encode(png(COLORS)).decode()],
       'camera':{'eye':[0,0,5],'target':[0,0,0],'fov_y_deg':48},
       'light':{'direction':[0,0,1],'color':[1,1,1],'intensity':1.4}, 'objects':[
           panel(TARGET,-.93,'linear'),panel(SIBLING,.93,'nearest'),
           {'id':COVER,'position':[-.62,-.20,1.15],'geometry':{'kind':'box','size':[.45,.42,.18]},
            'material':{'base_color':[.88,.75,.13],'roughness':.8,'metallic':0}}]}
    return s


def replacement(id,rgb=None):
    return pack({'op':'modify_object','id':id,'material':{'base_color':NEW[id] if rgb is None else rgb,'roughness':.625,'metallic':.125}})


def scene_ref_file(src, id, path):
    # Independently change precisely one scalar field. Do not invoke apply or
    # the proposed draft to create this ordinary-render oracle.
    raw=copy.deepcopy(json.loads(src.read_bytes()))
    owners=[o for o in raw['objects'] if o['id']==id];assert len(owners)==1
    owners[0]['material']['base_color']=NEW[id]
    path.write_bytes(encoded(raw))
    return path


def two_views(c, sid):
    found=[]
    for yaw in YAWS:
        data,imgs=old_preview(c,sid,yaw);assert len(imgs)==1
        found.append((data,imgs[0]))
    return found


def side_controls(exe, path):
    with connection(exe,path) as c:
        sid=c.data('scene_open',{})['scene_id']; return two_views(c,sid)


def view_owner(c, sid, revision, owner, *, cover=False):
    frame,im=c.call('scene_preview',{'scene_id':sid,'width':WIDTH,'height':HEIGHT,
        'painted_sample_receipt':True,'yaw_deg':0});assert len(im)==1
    token=frame['preview_receipt']; p=COORDS[owner]; raw={'preview_receipt':token,'pixel':p}
    looked,images=c.call('scene_locate_painted_sample',{'scene_id':sid,'expected_revision':revision,**raw})
    h=looked['hit'];assert not images and h['object_id']==owner,looked
    t=h['base_color_texture']
    if cover:
        assert t is None
    elif owner==TARGET:
        assert t['filter']=='linear' and t['image']==0 and len(t['taps'])==4,h
    else:
        assert t['filter']=='nearest' and t['image']==0 and len(t['texel'])==2,h
    return raw,h,im[0]


def exact_effect(before, after, id):
    """Ordinary apply may change exactly one base color; no image/UV/topology/material neighbors."""
    expected=copy.deepcopy(before['scene'])
    owner=next(o for o in expected['objects'] if o['id']==id)
    same=[struct.unpack('<f',struct.pack('<f',v))[0] for v in NEW[id]]
    for k,target in enumerate(same):
        got=next(o for o in after['scene']['objects'] if o['id']==id)['material']['base_color'][k]
        assert struct.pack('<f',got)==struct.pack('<f',target)
    owner['material']['base_color']=next(o for o in after['scene']['objects'] if o['id']==id)['material']['base_color']
    assert before['scene']!=after['scene'] and expected==after['scene']


def session_apply(exe,path,id):
    with connection(exe,path) as c:
        sid=c.data('scene_open',{})['scene_id']; initial=snap(c,sid)
        changed=c.data('scene_apply',{'scene_id':sid,'expected_revision':0,'batch':replacement(id)})
        assert changed['changed'] is True and changed['revision']==1
        exact_effect(initial,snap(c,sid),id)
        return two_views(c,sid)


def probe_rgb(encoded_rgb, world, camera):
    eye=camera['eye'];aim=camera['target']
    def norm(a):
        n=math.hypot(*a);return [x/n for x in a]
    def dot(a,b):
        return math.fsum(x*y for x,y in zip(a,b))
    def cross(a,b):
        return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
    front=norm([x-y for x,y in zip(aim,eye)])
    right=norm(cross(front,[0,1,0]));up=cross(right,front)
    rel=[x-y for x,y in zip(world,eye)]
    focal=HEIGHT*.5/math.tan(math.radians(camera['fov_y_deg']/2))
    xy=[round(WIDTH*.5-.5+dot(rel,right)*focal/dot(rel,front)),round(HEIGHT*.5-.5-dot(rel,up)*focal/dot(rel,front))]
    assert 0<xy[0]<WIDTH-1 and 0<xy[1]<HEIGHT-1
    start=(xy[0]+xy[1]*WIDTH)*3
    return {'pixel':xy,'rgb8':list(encoded_rgb[start:start+3])}


def decode_control(a,b,ffmpeg,owner):
    result=[]
    for i,angle in enumerate(YAWS):
        enc0,enc1=a[i][1],b[i][1]; r0=rgb_from_png(enc0,ffmpeg);r1=rgb_from_png(enc1,ffmpeg)
        camera=a[i][0]['camera'];assert camera==b[i][0]['camera']
        theta=math.radians(angle); ideal=[5*math.sin(theta),0,5*math.cos(theta)]
        assert all(abs(q-z)<1.5e-5 for q,z in zip(camera['eye'],ideal))
        count=sum(r0[j:j+3]!=r1[j:j+3] for j in range(0,len(r0),3));assert count>400,(angle,count)
        x_other=.93 if owner==TARGET else -.93
        sibling=[x_other,.58,0];cover=[-.62,-.20,1.24]
        unchanged_sibling=probe_rgb(r0,sibling,camera);unchanged_occluder=probe_rgb(r0,cover,camera)
        assert unchanged_sibling==probe_rgb(r1,sibling,camera) and unchanged_occluder==probe_rgb(r1,cover,camera)
        target=[-x_other,.53,0]; assert probe_rgb(r0,target,camera)!=probe_rgb(r1,target,camera)
        result.append({'yaw_deg':angle,'base_png':sha(enc0),'expected_edited_png':sha(enc1),
            'base_rgb8':sha(r0),'expected_edited_rgb8':sha(r1),'changed_rgb_pixels':count,'camera':camera,
            'untouched_sibling_control':unchanged_sibling,'untouched_occluder_control':unchanged_occluder})
    return result


def frozen_red(exe,path,out,ffmpeg):
    src=path.read_bytes()
    r={'binary_sha256':R129,'fixture_sha256':sha(src),'originals_unchanged':True}
    old=side_controls(exe,path)
    for i,(_,image) in enumerate(old):
        (out/f'base{i}.png').write_bytes(image)
    for id in (TARGET,SIBLING):
        control=scene_ref_file(path,id,out/f'{id}-reference.json')
        expected=side_controls(exe,control)
        assert [(d['camera'],p) for d,p in session_apply(exe,path,id)]==[(d['camera'],p) for d,p in expected]
        for i,(_,image) in enumerate(expected):
            (out/f'{id}-angle{i}.png').write_bytes(image)
        with connection(exe,path) as c:
            sid=c.data('scene_open',{})['scene_id']; initial=snap(c,sid)
            sel,hit,picked=view_owner(c,sid,0,id);assert picked==old[0][1]
            req=draft_payload(sid,0,replacement(id))
            old_error,no=c.call(TOOL,req,('draft_scope','images'));assert not no
            refusal=c.request('tools/call',{'name':TOOL,'arguments':{**req,SELECTOR:sel}})['result']
            e=refusal['structuredContent']['error']
            assert refusal['isError'] is True and len(refusal['content'])==1 and (e['code'],e['path'])==('invalid_arguments','arguments')
            assert snap(c,sid)==initial
            assert [(d['camera'],p) for d,p in two_views(c,sid)]==[(d['camera'],p) for d,p in old]
            r[id]={'admitted_committed_hit':hit,'same_valid_command_refusal':old_error['error'],
                'new_selector_absent':e,'no_partial_images':True,'legacy_apply_matches_independent_cloned_json':True,
                'two_angles':decode_control(old,expected,ffmpeg,id)}
    with connection(exe,path) as c:
        sid=c.data('scene_open',{})['scene_id']; _,h,_=view_owner(c,sid,0,COVER,cover=True)
        r['occluder_hit']=h
    assert path.read_bytes()==src
    r['legacy_untextured_draft']=observe(exe,STUDIO,ffmpeg)
    return r


def must_reject(c,args,code,path):
    data,im=c.call(TOOL,args,(code,path));assert not im and 'views' not in data and 'preview_receipt' not in data
    return data['error']


def apply_selection(exe,path,base,id,ffmpeg,out):
    old=side_controls(base,path)
    witness=scene_ref_file(path,id,out/f'{id}-reference.json')
    explicit=side_controls(base,witness)
    assert [(d['camera'],p) for d,p in session_apply(base,path,id)]==[(d['camera'],p) for d,p in explicit]
    for i,(_, image) in enumerate(explicit):
        (out/f'{id}-angle{i}.png').write_bytes(image)
    with connection(exe,path,legacy=(id==SIBLING)) as c:
        sid=c.data('scene_open',{})['scene_id']
        proof=c.request('tools/list',{})['result']['tools']
        schema=next(t['inputSchema'] for t in proof if t['name']==TOOL)
        assert SELECTOR not in schema['required'] and set(schema['properties'][SELECTOR]['required'])=={'preview_receipt','pixel'}
        assert schema['then']['properties']['batch']['properties']['commands']['maxItems']==1
        # Put a real redo entry on this bounded session before developing the tint.
        first=c.data('scene_apply',{'scene_id':sid,'expected_revision':0,'batch':replacement(id,[.13,.37,.74])})
        assert first['revision']==1
        undo=c.data('scene_undo',{'scene_id':sid,'expected_revision':1});assert tuple(undo[k] for k in STATUS)==(2,0,1)
        initial=snap(c,sid)
        selector,hit,source=view_owner(c,sid,2,id); assert source==old[0][1]
        request={**draft_payload(sid,2,replacement(id)),SELECTOR:selector}
        draft,imgs=c.call(TOOL,request)
        validate_pair(draft,imgs,2,YAWS)
        assert draft['painted_owner']==id and draft['changed'] is True and tuple(draft[k] for k in STATUS)==(2,0,1)
        assert imgs==[p for _,p in explicit] and snap(c,sid)==initial
        must_reject(c,request,'stale_preview','painted_source.preview_receipt')
        committed=two_views(c,sid)
        assert [(d['camera'],p) for d,p in committed]==[(d['camera'],p) for d,p in old]
        time.sleep(.65)  # Keep the deliberately complete revision replay within the real MCP quota.
        actual=c.data('scene_apply',{'scene_id':sid,'expected_revision':2,'batch':replacement(id)})
        assert tuple(actual[k] for k in STATUS)==(3,1,0) and actual['geometry']==draft['geometry']
        exact_effect(initial,snap(c,sid),id)
        assert [p for _,p in two_views(c,sid)]==imgs
        reverted=c.data('scene_undo',{'scene_id':sid,'expected_revision':3})
        assert tuple(reverted[k] for k in STATUS)==(4,0,1) and snap(c,sid)['scene']==initial['scene']
        assert [p for _,p in two_views(c,sid)]==[p for _,p in old]
        time.sleep(.65)
        again=c.data('scene_redo',{'scene_id':sid,'expected_revision':4})
        assert tuple(again[k] for k in STATUS)==(5,1,0) and [p for _,p in two_views(c,sid)]==imgs
        exact_effect(initial,snap(c,sid),id)
    return {'filter':hit['base_color_texture']['filter'],'target_changed_only':True,'neighbor_material_binding_image_uv_geometry_exact':True,
            'source_project_revision_and_nonempty_redo_exact_until_explicit_apply':True,
            'separate_apply_undo_redo_png_exact':True,'two_angles':decode_control(old,explicit,ffmpeg,id)}


def guarded(exe,path,out):
    checks={}
    def failure(tag,code,where, mutate=lambda r:r, owner=TARGET, source_path=path):
        with connection(exe,source_path) as c:
            sid=c.data('scene_open',{})['scene_id'];s=snap(c,sid)
            sel,_,_=view_owner(c,sid,0,owner,cover=(owner==COVER))
            args=mutate({**draft_payload(sid,0,replacement(TARGET)),SELECTOR:sel})
            checks[tag]=must_reject(c,args,code,where)
            assert snap(c,sid)==s
    failure('wrong-revision','revision_conflict','expected_revision',lambda r:{**r,'expected_revision':1})
    failure('wrong-object','draft_owner','commands[0].id',owner=SIBLING)
    failure('opaque-occluder','draft_owner','painted_source.pixel',owner=COVER)
    failure('sky-not-an-owner','draft_owner','painted_source.pixel',lambda r:{**r,SELECTOR:{**r[SELECTOR],'pixel':[0,0]}})
    failure('wrong-pixel-shape','invalid_arguments','painted_source.pixel',lambda r:{**r,SELECTOR:{**r[SELECTOR],'pixel':[0.5,2]}})
    failure('unknown-selector-fields','invalid_arguments','painted_source',lambda r:{**r,SELECTOR:{**r[SELECTOR],'input_path':'ignore'}})
    failure('malformed-token','invalid_arguments','painted_source.preview_receipt',lambda r:{**r,SELECTOR:{**r[SELECTOR],'preview_receipt':'broken'}})
    failure('coordinate-outside-source','invalid_arguments','painted_source.pixel',lambda r:{**r,SELECTOR:{**r[SELECTOR],'pixel':[WIDTH,0]}})
    failure('bad-yaw','invalid_arguments','yaw_degrees',lambda r:{**r,'yaw_degrees':[180,-180]})
    failure('bad-dimensions','invalid_arguments','height',lambda r:{**r,'height':129})
    failure('two-edits','draft_scope','commands',lambda r:{**r,'batch':pack(*replacement(TARGET)['commands'],*replacement(SIBLING)['commands'])})
    failure('object-delete','draft_scope','commands[0]',lambda r:{**r,'batch':pack({'op':'delete_object','id':TARGET})})
    failure('geometry-even-explicitly-same','draft_scope','commands[0]',lambda r:{**r,'batch':pack({**r['batch']['commands'][0],'geometry':native()['objects'][0]['geometry']})})
    failure('position-even-explicitly-same','draft_scope','commands[0]',lambda r:{**r,'batch':pack({**r['batch']['commands'][0],'position':native()['objects'][0]['position']})})
    failure('position-null-is-not-absent','invalid_json','$',lambda r:{**r,'batch':pack({**r['batch']['commands'][0],'position':None})})
    failure('roughness-not-color','draft_scope','commands[0].material.roughness',lambda r:{**r,'batch':pack({**r['batch']['commands'][0],'material':{**r['batch']['commands'][0]['material'],'roughness':.5}})})
    failure('metallic-not-color','draft_scope','commands[0].material.metallic',lambda r:{**r,'batch':pack({**r['batch']['commands'][0],'material':{**r['batch']['commands'][0]['material'],'metallic':.25}})})
    negative_zero=native(); negative_zero['objects'][0]['material']['metallic']=-0.0
    zero=out/'signed-zero-native.json';zero.write_bytes(encoded(negative_zero))
    failure('signed-zero-change','draft_scope','commands[0].material.metallic',lambda r:{**r,'batch':pack({**r['batch']['commands'][0],'material':{**r['batch']['commands'][0]['material'],'metallic':0.0}})},source_path=zero)
    with connection(exe,path) as c:
        one=c.data('scene_open',{})['scene_id'];two=c.data('scene_open',{})['scene_id']; state=snap(c,two)
        sel,_,_=view_owner(c,one,0,TARGET)
        checks['foreign-session']=must_reject(c,{**draft_payload(two,0,replacement(TARGET)),SELECTOR:sel},
           'stale_preview','painted_source.preview_receipt')
        assert state==snap(c,two)
        sel,_,_=view_owner(c,one,0,TARGET)
        old_preview(c,one,-18)
        checks['new-frame-invalidates-source']=must_reject(c,{**draft_payload(one,0,replacement(TARGET)),SELECTOR:sel},
           'stale_preview','painted_source.preview_receipt')
    # The source must really be painted-pickable, even if a candidate
    # command has the right ID and arguments. These faces occupy exactly the
    # same visible plane; R129's ordinary raster keeps the first but refuses
    # to certify it as a stable texture owner.
    tied=native(); duplicate=copy.deepcopy(tied['objects'][0]);duplicate['id']='same-plane'
    duplicate['geometry']['indices']=[1,2,0,2,3,0];tied['objects'].append(duplicate)
    tpath=out/'ambiguous-scene.json';tpath.write_bytes(encoded(tied))
    with connection(exe,tpath) as c:
        sid=c.data('scene_open',{})['scene_id'];s=snap(c,sid)
        lease,im=c.call('scene_preview',{'scene_id':sid,'width':WIDTH,'height':HEIGHT,'painted_sample_receipt':True});assert len(im)==1
        sel={'preview_receipt':lease['preview_receipt'],'pixel':COORDS[TARGET]}
        err,im=c.call('scene_locate_painted_sample',{'scene_id':sid,'expected_revision':0,**sel},('ambiguous_pick','pixel'));assert not im
        checks['ambiguous-visible-owner']=must_reject(c,{**draft_payload(sid,0,replacement(TARGET)),SELECTOR:sel},
           'ambiguous_pick','painted_source.pixel')
        assert snap(c,sid)==s
    with connection(exe,path) as c:
        sid=c.data('scene_open',{})['scene_id'];s=snap(c,sid);original=two_views(c,sid)
        sel,_,_=view_owner(c,sid,0,TARGET)
        result,images=c.call(TOOL,{**draft_payload(sid,0,replacement(TARGET,DEFAULT[TARGET])),SELECTOR:sel})
        validate_pair(result,images,0,YAWS)
        assert result['changed'] is False and images==[p for _,p in original] and snap(c,sid)==s
    for tag in ('MASK','normal_map','metallic_roughness'):
        sc=native(); near=sc['objects'][1] # nearest remains individually valid with these roles
        if tag=='MASK': near['base_color_texture']['alpha_cutoff']=0
        if tag=='metallic_roughness': near['metallic_roughness_texture']={'image':0}
        if tag=='normal_map':
            from verify_mcp_painted_sample import encoded_image
            sc['images'].append(encoded_image((1,1),[(128,128,255,255)]))
            near['normal_texture']={'image':1,'scale':1,'tangents_f32le':base64.b64encode(struct.pack('<ffff',1,0,0,1)*4).decode()}
        p=out/f'{tag}-detached-source.json';p.write_bytes(encoded(sc))
        with connection(exe,p) as c:
            sid=c.data('scene_open',{})['scene_id']; s=snap(c,sid); assert len(old_preview(c,sid,0)[1])==1
            fake={'preview_receipt':'preview_'+'0'*32,'pixel':COORDS[TARGET]}
            checks[tag]=must_reject(c,{**draft_payload(sid,0,replacement(TARGET)),SELECTOR:fake},'draft_scope','objects[1]')
            assert snap(c,sid)==s
    return checks


def overrun(exe,out):
    from verify_mcp_visible_receipt import open_pipe
    sc=native();sc['light']['intensity']=0
    sc['objects'].append({'id':'hidden-high-overdraw','position':[0,0,-1],'material':{'base_color':[.1,.2,.3],'roughness':.625,'metallic':0},
        'geometry':{'kind':'mesh','positions':[[-15,-12,0],[15,-12,0],[0,20,0]],'normals':[[0,0,1]]*3,'indices':[0,1,2]*420}})
    (out/'valid-small-source-but-two-view-overdraw.json').write_bytes(encoded(sc))
    with open_pipe(exe,source=encoded(sc)) as (_,tool):
        sid=tool('scene_open',{})[0]['scene_id']
        before=tool('scene_inspect',{'scene_id':sid,'full':True})[0]
        frame,img=tool('scene_preview',{'scene_id':sid,'width':32,'height':32,'painted_sample_receipt':True})
        assert len(img)==1 and struct.unpack('>II',img[0][16:24])==(32,32)
        sel={'preview_receipt':frame['preview_receipt'],'pixel':[12,13]}
        known=tool('scene_locate_painted_sample',{'scene_id':sid,'expected_revision':0,**sel})[0]
        assert known['hit']['object_id']==TARGET
        result,no=tool(TOOL,{**draft_payload(sid,0,replacement(TARGET)),SELECTOR:sel},'draft_work_budget')
        assert result['error']['path']=='views' and not no and tool('scene_inspect',{'scene_id':sid,'full':True})[0]==before
        err,no=tool('scene_locate_painted_sample',{'scene_id':sid,'expected_revision':0,**sel},'stale_preview')
        assert not no
        return {'valid_source_png_sha256':sha(img[0]),'typed_atomic_refusal':result['error']}


def green(exe,base,fixture,out,ffmpeg):
    orig=fixture.read_bytes(); proof={'baseline_sha256':R129,'candidate_sha256':sha(exe.read_bytes()),'fixture_sha256':sha(orig)}
    for id in (TARGET,SIBLING):
        proof[id]=apply_selection(exe,fixture,base,id,ffmpeg,out)
    proof['guard_checks']=guarded(exe,fixture,out)
    proof['work_budget']=overrun(exe,out)
    proof['legacy_untextured_draft']=observe(exe,STUDIO,ffmpeg)
    assert proof['legacy_untextured_draft']==observe(base,STUDIO,ffmpeg) and fixture.read_bytes()==orig
    proof['source_file_exact']=True
    return proof


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine',type=Path);parser.add_argument('--baseline',required=True,type=Path)
    parser.add_argument('--proof-dir',required=True,type=Path);parser.add_argument('--red',action='store_true')
    parser.add_argument('--ffmpeg',default='ffmpeg');a=parser.parse_args()
    exe,base=a.engine.resolve(),a.baseline.resolve();assert sha(base.read_bytes())==R129
    out=a.proof_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): raise SystemExit('Choose a new/empty --proof-dir.')
    fixture=out/'shared-png-panels.json';fixture.write_bytes(encoded(native()))
    if a.red:
        assert sha(exe.read_bytes())==R129
        proof=frozen_red(exe,fixture,out,a.ffmpeg)
    else:
        proof=green(exe,base,fixture,out,a.ffmpeg)
    blob=encoded(proof)+b'\n';(out/'receipt.json').write_bytes(blob);print(sha(blob))


if __name__=='__main__':
    main()
