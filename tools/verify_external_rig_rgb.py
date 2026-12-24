#!/usr/bin/env python3
"""Independent authored off-u8 FLOAT RGB on one moving two-sided pane."""
import argparse
import base64
from copy import deepcopy
import json
import math
from pathlib import Path
import struct

from reference_scene_png import decoded_reference_rgb
from verify_external_rig_apng import apng
from verify_external_rig_clips import closed_subset
from verify_external_rig_materials import fields
from verify_external_rig_sidedness import (TURN,SLIDE,TIMES,FRAME_W,FRAME_H,FPS,audit_bo,exact_geometry,fixture as uncolored_fixture,
  frames,lighting_control,pack,play,pose,render,sample,author as uncolored_author)
from verify_external_rig_stride import contents
from verify_external_rig_wide import analytic as wide_analytic, make as wide_author, OPT as WIDE_OPT
from verify_external_skin_pose import Builder, add, cross, dot, good, negate, refused, run, sha, world_words, write_glb
from verify_static_vertex_colors import row_data

# Negative zero and the smallest positive f32 are deliberate. The other
# channels vary sharply and are not UNORM8 multiples nor sRGB-coded values.
WORDS=((0x80000000,0x00000001,0x3f034567),
       (0x3f5abcde,0x3e108ace,0x3e122351),
       (0x3e29999b,0x3f611159,0x3e303030),
       (0x3f041234,0x3c911237,0x3f217ace))
RGB_BYTES=b''.join(struct.pack('<III',*w) for w in WORDS)
COLORS=list(struct.iter_unpack('<3f',RGB_BYTES))


def add_color(asset,destination,colors=COLORS):
    doc,bin=contents(asset); b=Builder(); b.binary.extend(bin)
    b.views=doc['bufferViews']; b.accessors=doc['accessors']
    rgb=b.rows(colors,'VEC3',target=34962,bounds=True)
    doc['meshes'][0]['primitives'][0]['attributes']['COLOR_0']=rgb
    b.write(doc,destination)


def author(root):
    root.mkdir(exist_ok=True,parents=True)
    twin,_,_=uncolored_fixture(root/'uncolored authoring controls')
    # P/N/J/W already share a real interleaved record; this color role owns
    # one exact separate view. Marker keeps no COLOR_0; both clips untouched.
    positive=root/'exact-authored-color-pane.glb'; add_color(twin,positive)
    return positive,twin


def bytes_b64(payload):return base64.b64encode(payload).decode()


def native_rgb(scene,ordinal,raw):
    changed=deepcopy(scene); o=changed['objects'][ordinal]; g=o['geometry']
    p=b''.join(struct.pack('<3f',*x) for x in g['positions']); n=b''.join(struct.pack('<3f',*x) for x in g['normals'])
    i=b''.join(struct.pack('<H',x) for x in g['indices'])
    o['geometry']={'kind':'mesh_compact_rgb','positions':bytes_b64(p),'normals':bytes_b64(n),
                  'indices':'u16le:'+bytes_b64(i),'rgb_f32le':bytes_b64(raw)}
    return changed


def raw_rgb(rows):return b''.join(struct.pack('<3f',*x) for x in rows)


def frozen(issued,room,bo=None):
    asset,twin=author(room)
    no=room/'must-not-publish.rig.scene.json'
    error=refused(pack(issued,asset,no),'invalid_skeletal_glb','JSON'); assert 'COLOR_0' in error['message']
    assert not no.exists()
    native=room/'two-clip-uncolored.rig.scene.json'; pack_report=good(pack(issued,twin,native)); assert pack_report['material_order']==[1,0]
    result={'frozen_sha256':sha(issued.read_bytes()),'source':{'bytes':asset.stat().st_size,'sha256':sha(asset.read_bytes())},
            'frozen_red':error,'payload_sha256':sha(RGB_BYTES),'vectors_as_words':WORDS,'clips':[]}
    for name in (TURN,SLIDE):
        seq=room/(name+'-legacy.png'); rec=good(play(issued,native,name,seq)); old=apng(seq,FRAME_W,FRAME_H,FPS)
        camera,light=rec['camera'],rec['light']; assert rec['times_seconds']==frames(name)
        colored=[]; backfaces=[]; linear_diff=[]; quantized_diff=[]
        for i,t in enumerate(frames(name)):
            static=room/f'{name}-legacy-pose{i}.scene.json'; flag,value=('--key',TIMES[name].index(t)) if t in TIMES[name] else ('--time',t)
            good(sample(issued,native,name,flag,value,static))
            expected=pose(name,t,camera,light,sided=True); exact_geometry(json.loads(static.read_bytes()),expected)
            assert render(issued,room,f'{name}-old-control{i}',expected)==old[i]
            color=native_rgb(expected,0,RGB_BYTES)
            corrected=render(issued,room,f'{name}-full-color{i}',color)
            sign,back=lighting_control(expected)
            assert corrected==render(issued,room,f'{name}-manual-facing{i}',native_rgb(sign,0,RGB_BYTES))
            if back:
                for o in expected['objects']:o.pop('double_sided',None)
                assert corrected!=render(issued,room,f'{name}-wrong-normal{i}',native_rgb(expected,0,RGB_BYTES))
            wrong_linear=raw_rgb([[c/12.92 if c<=.04045 else ((c+.055)/1.055)**2.4 for c in row] for row in COLORS])
            quantized=raw_rgb([[round(c*255)/255 for c in row] for row in COLORS])
            linear_diff.append(render(issued,room,f'{name}-wrong-gamma{i}',native_rgb(sign,0,wrong_linear))!=corrected)
            quantized_diff.append(render(issued,room,f'{name}-wrong-u8{i}',native_rgb(sign,0,quantized))!=corrected)
            assert render(issued,room,f'{name}-wrong-marker{i}',native_rgb(native_rgb(sign,0,RGB_BYTES),1,RGB_BYTES))!=corrected
            colored.append(corrected); backfaces.append(back)
        assert len(set(colored))==len(colored) and all(a!=b for a,b in zip(colored,old,strict=True))
        assert all(linear_diff) and any(quantized_diff)
        result['clips'].append(dict(name=name,times=frames(name),old_rgb=old,colored_rgb=colored,backfaces=backfaces,
                                    wrong_gamma_changes_pixels=linear_diff,wrong_u8_changes_pixels=quantized_diff,
                                    camera=camera,light=light,old_apng_sha256=sha(seq.read_bytes())))
    if bo: result['untouched_bo_holdout']=audit_bo(issued,bo,room)
    return result


def encoded(raw):
    return json.dumps({'version':1,'kind':'external_rig','glb_base64':bytes_b64(raw)},separators=(',',':')).encode()+b'\n'


def same_receipt(a,b,*ignore):
    return {k:v for k,v in a.items() if k not in ignore}=={k:v for k,v in b.items() if k not in ignore}


def slots(doc,ordinal=0): return doc['meshes'][0]['primitives'][ordinal]['attributes']


def color_location(doc):
    a=doc['accessors'][slots(doc)['COLOR_0']]; v=doc['bufferViews'][a['bufferView']]
    return a,v,a.get('byteOffset',0)+v.get('byteOffset',0)


def posed_export(engine,native,out,expect):
    good(run(engine,'export','--scene',native,'--out',out)); d,bin=contents(out)
    assert 'animations' not in d and 'skins' not in d
    primitives=[p for m in d['meshes'] for p in m['primitives']]
    assert [d['materials'][p['material']].get('doubleSided',False) for p in primitives]==[True,False]
    rows=row_data(d,bin); assert rows[0]['COLOR_0']==RGB_BYTES and 'COLOR_0' not in rows[1]
    for data,body in zip(rows,expect['objects'],strict=True):
        p,n,i,material=fields(body)
        for key,literal in [('POSITION',p),('NORMAL',n)]: assert world_words(struct.iter_unpack('<3f',data[key]))==literal
        assert data['INDICES']==i
        mat=data['PBR']; assert mat['baseColorFactor']==material['base_color']+[1.]
        assert mat['roughnessFactor']==material['roughness'] and mat['metallicFactor']==material['metallic']


def near_pose():
    # Actual first keyed pane at z=0. Tilt a rear camera so only the
    # leftmost vertex is behind the near plane, while the rest are in front.
    eye=(-.60,.1,-.035); target=(.4,.1,.965)
    camera={'eye':eye,'target':target,'fov_y_deg':100.}
    light={'direction':[-.66,.82,.42],'color':[1.,.92,.79],'intensity':4.15}
    original=pose(TURN,.25,camera,light,sided=True); p=original['objects'][0]['geometry']['positions']
    direction=add(target,negate(eye)); depths=[dot(add(v,negate(eye)),direction)/math.hypot(*direction) for v in p]
    assert [z<.02 for z in depths]==[True,False,False,False]
    assert dot(cross(add(p[1],negate(p[0])),add(p[2],negate(p[0]))),add(eye,negate(p[0])))<0.
    corrected=deepcopy(original); marker=corrected['objects'][0]
    del marker['double_sided']; marker['geometry']['normals']=[negate(v) for v in marker['geometry']['normals']]
    return original,corrected,depths


def changed_pixels(a,b):
    _,raw1,_=decoded_reference_rgb(a.read_bytes(),FRAME_W,FRAME_H)
    _,raw2,_=decoded_reference_rgb(b.read_bytes(),FRAME_W,FRAME_H)
    diff={i for i,(p,q) in enumerate(zip(struct.iter_unpack('BBB',raw1),struct.iter_unpack('BBB',raw2),strict=True)) if p!=q}
    interior=sum(1 for i in diff if 0<i%FRAME_W<FRAME_W-1 and FRAME_W<=i<FRAME_W*(FRAME_H-1)
                 and all(i+dy*FRAME_W+dx in diff for dy in (-1,0,1) for dx in (-1,0,1)))
    return len(diff),interior


def positives(issued,engine,room,reference,baseline):
    asset,twin=author(room); raw=asset.read_bytes()
    native=room/'color.rig.scene.json'; p=good(pack(engine,asset,native))
    assert (p['vertex_color_rows'],p['double_sided_primitives'],p['material_order'])==(4,1,[1,0])
    assert p['embedded_bytes']==len(raw) and native.read_bytes()==encoded(raw)
    moved=room/'reopened elsewhere'; moved.mkdir(); target=moved/native.name; native.rename(target); asset.unlink()
    restored=moved/'original.glb'; q=good(run(engine,'export-external-rig','--scene',target,'--out',restored))
    assert q['vertex_color_rows']==4 and restored.read_bytes()==raw
    info={'glb_sha256':sha(raw),'package_bytes':target.stat().st_size,'clips':[]}
    strip_exact=b',"rgb_f32le":"'+base64.b64encode(RGB_BYTES)+b'"'
    for rec in baseline['clips']:
        name=rec['name']; frames_done=[]; phases=[]
        for i,t in enumerate(rec['times']):
            native=moved/f'{name}-pose{i}.scene.json'
            flag,value=('--key',TIMES[name].index(t)) if t in TIMES[name] else ('--time',t)
            reply=good(sample(engine,target,name,flag,value,native)); d=json.loads(native.read_bytes())
            assert reply['vertex_color_rows']==4 and reply['double_sided_primitives']==1
            assert [o['geometry']['kind'] for o in d['objects']]==['mesh_compact_rgb','mesh_compact']
            assert [o.get('double_sided',False) for o in d['objects']]==[True,False]
            assert base64.b64decode(d['objects'][0]['geometry']['rgb_f32le'],validate=True)==RGB_BYTES
            assert 'rgb_f32le' not in d['objects'][1]['geometry']
            uncolored=native.read_bytes().replace(b'"kind":"mesh_compact_rgb"',b'"kind":"mesh_compact"',1).replace(strip_exact,b'',1)
            assert uncolored==(reference/f'{name}-legacy-pose{i}.scene.json').read_bytes()
            original=pose(name,t,rec['camera'],rec['light']); exact_geometry(d,original)
            d['camera'],d['light']=rec['camera'],rec['light']; frames_done.append(render(engine,moved,f'{name}-reopened-render{i}',d))
            if name==TURN and t==1.:
                static=moved/'projected-colored-pose.glb'; posed_export(engine,native,static,original); info['static_glb_sha256']=sha(static.read_bytes())
            phases.append(dict(time=t,native_sha256=sha(native.read_bytes())))
        out=moved/(name+'.png'); receipt=good(play(engine,target,name,out)); actual=apng(out,FRAME_W,FRAME_H,FPS)
        assert receipt['vertex_color_rows']==4 and receipt['times_seconds']==rec['times'] and receipt['camera']==rec['camera']
        assert receipt['light']==rec['light'] and actual==frames_done==rec['colored_rgb']
        info['clips'].append(dict(name=name,apng_sha256=sha(out.read_bytes()),rgb=actual,phases=phases,backfaces=rec['backfaces']))

    original,flipped,depths=near_pose()
    d=json.loads((moved/f'{TURN}-pose0.scene.json').read_bytes()); d['camera'],d['light']=original['camera'],original['light']
    near=render(engine,moved,'near-animated-back',d)
    assert near==render(issued,moved,'near-independent-preflipped-color',native_rgb(flipped,0,RGB_BYTES))
    assert near!=render(issued,moved,'near-uncolored-same-pose',original)
    info['near_clipped_back']=dict(rgb_sha256=near,projected_view_depths=depths)

    # A row permutation preserves the multiset and descriptor min/max, but
    # not which surface point owns which RGB. Validate actual key + midpoint.
    d,bin=contents(restored); bin=bytearray(bin); _,_,start=color_location(d)
    bin[start:start+24]=RGB_BYTES[12:24]+RGB_BYTES[:12]; swapped=bytes(bin[start:start+48]); assert sorted(struct.iter_unpack('<3I',swapped))==sorted(WORDS)
    permuted=room/'same-row-histogram.glb'; write_glb(permuted,d,bin)
    moved_rgb=room/'swapped.rig.scene.json'; good(pack(engine,permuted,moved_rgb))
    stats=[]; turn=baseline['clips'][0]
    for t,i,flag,value in [(.75,2,'--key',1),(1.,3,'--time',1.)]:
        native=moved/f'swapped-{i}.scene.json'; good(sample(engine,moved_rgb,TURN,flag,value,native))
        got=json.loads(native.read_bytes()); got['camera'],got['light']=turn['camera'],turn['light']; model=pose(TURN,t,turn['camera'],turn['light'],sided=True)
        exact_geometry(got,model)
        original=json.loads((moved/f'{TURN}-pose{i}.scene.json').read_bytes())
        assert got['objects'][1]==original['objects'][1] and base64.b64decode(got['objects'][0]['geometry']['rgb_f32le'],validate=True)==swapped
        actual=render(engine,moved,f'swapped-render-{i}',got)
        assert actual==render(issued,moved,f'swapped-independent-oracle-{i}',native_rgb(model,0,swapped))
        all_diffs,interior=changed_pixels(moved/f'{TURN}-reopened-render{i}.png',moved/f'swapped-render-{i}.png')
        assert interior>32; stats.append(dict(time=t,rgb_sha256=actual,changed_pixels=all_diffs,changed_interior_pixels=interior))
    info['row_swap']=stats

    old_pkg=reference/'two-clip-uncolored.rig.scene.json'; new_pkg=room/'exact-legacy.rig.scene.json'
    r1=good(pack(issued,twin,room/'legacy-again.rig.scene.json')); r2=good(pack(engine,twin,new_pkg))
    assert old_pkg.read_bytes()==new_pkg.read_bytes() and same_receipt(r1,r2,'out')
    for name in (TURN,SLIDE):
        a,b=room/f'{name}-older.png',room/f'{name}-preserved.png'
        r1=good(play(issued,old_pkg,name,a)); r2=good(play(engine,new_pkg,name,b))
        assert a.read_bytes()==b.read_bytes() and same_receipt(r1,r2,'out')
        a,b=room/f'{name}-older.scene.json',room/f'{name}-preserved.scene.json'
        r1=good(sample(issued,old_pkg,name,'--key',1,a)); r2=good(sample(engine,new_pkg,name,'--key',1,b))
        assert a.read_bytes()==b.read_bytes() and same_receipt(r1,r2,'out')

    # RGB is orthogonal to the opt-in v2 weight policy: verify it on a
    # genuinely wider-strength authoring fixture rather than forging a flag.
    plain=room/'wide-legacy.glb'; wide_author(plain)
    colored=room/'wide-colored.glb'; wide_colors=COLORS*4; add_color(plain,colored,wide_colors)
    wp=room/'wide-colored.rig.scene.json'; bad=room/'must-not-implicitly-upgrade.rig.scene.json'
    refused(pack(engine,colored,bad),'unsupported_skeletal_snapshot','WEIGHTS_0'); assert not bad.exists()
    w=good(run(engine,'import-external-rig','--asset',colored,'--out',wp,WIDE_OPT))
    assert (w['weight_mode'],w['three_weight_vertices'],w['four_weight_vertices'],w['vertex_color_rows'])==('blend_four',4,4,16)
    assert json.loads(wp.read_bytes())['version']==2
    c=room/'wide-colored-pose.scene.json'; good(run(engine,'sample-external-rig','--scene',wp,'--time',1.,'--out',c))
    saved=json.loads(c.read_bytes()); assert base64.b64decode(saved['objects'][0]['geometry']['rgb_f32le'],validate=True)==RGB_BYTES*4
    assert fields(saved['objects'][0])==fields(wide_analytic(1.)['objects'][0])
    original=room/'wide-restored-exact.glb'; good(run(engine,'export-external-rig','--scene',wp,'--out',original))
    assert original.read_bytes()==colored.read_bytes()
    return info,restored


def guards(issued,engine,room,source,bo):
    room.mkdir(exist_ok=True,parents=True); errors={}
    BAD='invalid_skeletal_glb'; UNSUP='unsupported_skeletal_snapshot'; COLOR='COLOR_0'
    new=room/'never.rig.scene.json'; held=room/'exists.rig.scene.json'; owner=b'previous owner content\n'; held.write_bytes(owner)
    def rgb(d):return color_location(d)[0]
    def color_buf(d):return color_location(d)[1]
    def bad_value(d,b,row,channel,x):
        struct.pack_into('<f',b,color_location(d)[2]+row*12+channel*4,x)
    def short_color(d,b):
        a,v,off=color_location(d); a['count']=3; v['byteLength']=36; b[off+36:off+48]=b'\0'*12
    cases=[
        ('vec4-alpha',lambda d,b:rgb(d).update(type='VEC4'),BAD,COLOR),
        ('normalized-u8',lambda d,b:rgb(d).update(componentType=5121,normalized=True),UNSUP,COLOR),
        ('normalized-float',lambda d,b:rgb(d).update(normalized=True),BAD,COLOR),
        ('null-color',lambda d,b:slots(d).update(COLOR_0=None),BAD,'JSON'),
        ('wrong-buffer-target',lambda d,b:color_buf(d).update(target=34963),BAD,COLOR),
        ('strided-color-even-tight-spacing',lambda d,b:color_buf(d).update(byteStride=12),UNSUP,COLOR),
        ('same-dedicated-view-alias',lambda d,b:slots(d,1).update(COLOR_0=slots(d,1)['NORMAL']),BAD,COLOR),
        ('cross-primitive-reuse',lambda d,b:slots(d,1).update(COLOR_0=slots(d)['COLOR_0']),BAD,COLOR),
        ('core-cohort-alias',lambda d,b:slots(d).update(COLOR_0=slots(d)['NORMAL']),UNSUP,COLOR),
        ('too-few-color-rows',short_color,BAD,COLOR),
        ('wrong-bounds',lambda d,b:rgb(d).update(max=[0.,0.,0.]),BAD,COLOR),
        ('late-nan',lambda d,b:bad_value(d,b,3,2,float('nan')),BAD,COLOR),
        ('late-infinite',lambda d,b:bad_value(d,b,3,2,float('inf')),BAD,COLOR),
        ('late-over-one',lambda d,b:bad_value(d,b,3,2,1.0009765625),BAD,COLOR),
        ('late-negative',lambda d,b:bad_value(d,b,3,2,-2**-149),BAD,COLOR),
        ('color-cap',lambda d,b:rgb(d).update(count=32769),BAD,COLOR),
        ('unchanged-table-bound',lambda d,b:d['accessors'].extend([rgb(d)]*140),BAD,'JSON'),
        ('opaque-mask-outside-profile',lambda d,b:d['materials'][1].update(alphaMode='MASK'),UNSUP,'materials'),
        ('texture-outside-profile',lambda d,b:d['materials'][1]['pbrMetallicRoughness'].update(baseColorTexture={'index':0}),BAD,'JSON')]
    for name,edit,code,path in cases:
        d,original=contents(source); b=bytearray(original); edit(d,b)
        a=room/(name+'.glb'); write_glb(a,d,b); prior=a.read_bytes()
        errors[name]=refused(pack(engine,a,new),code,path)
        assert not new.exists() and a.read_bytes()==prior
        refused(pack(engine,a,held),'output_conflict','--out'); assert held.read_bytes()==owner
        if name=='late-nan':
            fake=room/'reopen-malformed-last-row.rig.scene.json'; fake.write_bytes(encoded(prior))
            ex=room/'not-exported.glb'; pose_out=room/'not-sampled.scene.json'; anim=room/'not-rendered.png'
            refused(run(engine,'export-external-rig','--scene',fake,'--out',ex),code,path)
            refused(sample(engine,fake,SLIDE,'--key',0,pose_out),code,path)
            refused(play(engine,fake,SLIDE,anim),code,path)
            assert not any(p.exists() for p in (ex,pose_out,anim)) and fake.read_bytes()==encoded(prior)

    # The explicitly different legacy direct command keeps its strict old
    # shape and exact unknown-field refusal. No uncolored descriptor changes.
    plain=room/'legacy-split.glb'; uncolored_author(plain,sided=False)
    colored=room/'legacy-split-with-color.glb'; add_color(plain,colored)
    for asset in (plain,colored):
        d,b=contents(asset); p=d['meshes'][0]['primitives'][0]; p['material']=0
        d['materials']=[d['materials'][1]]; d['meshes'][0]['primitives']=[p]
        one=room/('one-'+asset.name); closed_subset(one,d,b,(0,))
        a,b=room/f'{one.stem}-old.scene.json',room/f'{one.stem}-new.scene.json'
        args=('import-skeletal-snapshot','--asset',one,'--key',1,'--out')
        if asset==colored:
            ra=refused(run(issued,*args,a),BAD,'JSON'); rb=refused(run(engine,*args,b),BAD,'JSON')
            assert ra==rb and 'COLOR_0' in ra['message'] and not a.exists() and not b.exists()
            errors['legacy-color-remains-outside-profile']=rb
        else:
            ra=good(run(issued,*args,a)); rb=good(run(engine,*args,b))
            assert a.read_bytes()==b.read_bytes() and same_receipt(ra,rb,'out')
    if bo: errors['untouched_bo_holdout']=audit_bo(engine,bo,room)
    return errors


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--issued',type=Path,required=True); p.add_argument('--work',type=Path,required=True)
    p.add_argument('--engine',type=Path,help='candidate engine; omit for frozen reference only')
    p.add_argument('--bo-holdout',type=Path); a=p.parse_args()
    issued=a.issued.resolve(); root=a.work.resolve(); prior=root/'frozen'; bo=a.bo_holdout.resolve() if a.bo_holdout else None
    baseline=frozen(issued,prior,bo); receipt={'frozen':baseline}
    if a.engine:
        engine=a.engine.resolve(); matched,source=positives(issued,engine,root/'green',prior,baseline)
        receipt.update(candidate_sha256=sha(engine.read_bytes()),matched=matched,refusals=guards(issued,engine,root/'negative',source,bo))
    print(json.dumps(receipt,indent=2))

if __name__=='__main__': main()
