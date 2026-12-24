#!/usr/bin/env python3
"""Frozen R128 RED and independent Linux stdio/pinhole oracle for LINEAR paint taps."""
import argparse
import base64
import copy
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import time
import zlib

from verify_linear_base_color import COLORS, UVS, linear as from_srgb, pack, source, swatch
from verify_mcp_painted_pick import A, F, SAMPLES, SIZE, begin, lookup, named, ordinary, oracle, panel, pipe, rgb, scene
from verify_mcp_visible_receipt import open_pipe

R128 = 'a09ef9a65bfc1a23652e76ea9a3ceb87bbcd0562422203ff7ed1ad26cc95e673'
CAPTURE = 'painted_sample_receipt'
LOCATE = 'scene_locate_painted_sample'
OLD_CAPTURE = 'painted_pick_receipt'
OLD_LOCATE = 'scene_locate_painted_texel'
OLD_STATIC = 'pick_receipt'
STATIC_LOCATE = 'scene_locate_static_bend_anchor'


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def footprint(uv, extent, colors):
    """Independent unbounded-address construction, no renderer or wrapped-UV helper."""
    u, v = [Fraction(a)*n - Fraction(1,2) for a,n in zip(uv,extent)]
    x, y = math.floor(u), math.floor(v)
    fx, fy = f32(float(u-x)), f32(float(v-y))
    w, h = extent
    taps = []
    for dx,dy,weight in [(0,0,(1-fx)*(1-fy)), (1,0,fx*(1-fy)),
                         (0,1,(1-fx)*fy), (1,1,fx*fy)]:
        col, row = (x+dx)%w, (y+dy)%h
        rgba = list(colors[ row*w + col ])
        if len(rgba) == 3:
            rgba.append(255)
        taps.append({'texel':[col,row], 'rgba8':rgba, 'weight':weight})
    # Independently integrate physical linear intensities, not encoded bytes
    # or premultiplied RGBA. The renderer uses nested f32 lerps; a few final
    # floating-point bits can differ from this mathematical weighted sum.
    linear_rgb = [math.fsum(from_srgb(t['rgba8'][k])*t['weight'] for t in taps) for k in range(3)]
    return {'taps':taps, 'linear_rgb':linear_rgb}


def compile_fixture(exe, out):
    """Exact R128 upstream author, shared embedded PNG, nine LINEAR plus one NEAREST."""
    g,b = source(COLORS)
    raw = pack(g,b)
    src = out/'source.glb'; src.write_bytes(raw)
    dest = out/'imported.json'
    p = subprocess.run([exe,'import','--asset',src,'--preserve-linear-base-color', '--out',dest],
                       capture_output=True, check=True, timeout=20)
    assert json.loads(p.stdout) and not p.stderr and src.read_bytes()==raw
    native = json.loads(dest.read_bytes())
    assert len(native['images'])==1 and len(native['objects'])==10
    assert [o['base_color_texture'].get('filter','nearest') for o in native['objects']]==['linear']*9+['nearest']
    assert {o['base_color_texture']['image'] for o in native['objects']}=={0}
    native['camera']={'eye':[0,0,5],'target':[0,0,0],'fov_y_deg':60}
    native['light']={'direction':[0,0,1],'color':[1,1,1],'intensity':1.4}
    # A front scalar triangle hides only the center pixel of swatch 3.
    x,y = card_pixel(3, (0,0))
    pts = [[(x+dx+.5-SIZE[0]/2)*2.5/F, (SIZE[1]/2-.5-y-dy)*2.5/F, 2.5]
           for dx,dy in [(-2,-2),(3,-2),(0,3)]]
    native['objects'].append({'id':'opaque-cover','position':[0,0,0],
         'geometry':{'kind':'mesh','positions':pts,'normals':[[0,0,1]]*3,'indices':[0,1,2]},
         'material':{'base_color':[.77,.091,.069],'roughness':.8,'metallic':0}})
    (out/'committed.json').write_bytes(encode(native))
    return native, (x,y)


def card_pixel(i, offset=(.21,-.19)):
    x,y = (i%5-2)*1.125 + offset[0], (i//5-.5)*1.125 + offset[1]
    return (round(SIZE[0]/2-.5 + x*F/5), round(SIZE[1]/2-.5 - y*F/5))


def one_result(exe, native, capture, locate, xy):
    with pipe(exe,native) as (_,tool):
        sid,dims = begin(tool)
        ordinary,reference = tool('scene_preview',dims)
        frame,img = tool('scene_preview',{**dims,capture:True})
        assert img==reference and len(img)==1
        assert {k:v for k,v in frame.items() if k != 'preview_receipt'} == ordinary
        h,p = tool(locate,lookup(sid,frame['preview_receipt'],xy))
        assert not p
        tool('scene_close',{'scene_id':sid})
        return h['hit'], img[0]


def nearest_control(exe,native):
    control = copy.deepcopy(native)
    for o in control['objects'][:-1]:
        o['base_color_texture'].pop('filter', None)
    hit,image = one_result(exe,control,OLD_CAPTURE,OLD_LOCATE,card_pixel(9))
    assert hit['object_id']==control['objects'][9]['id']
    assert hit['uv0']==list(UVS[9])
    assert hit['base_color_texture']=={'image':0,'size':[3,2],'texel':[0,1],
        'rgba8':list(COLORS[3]),'wrap':'repeat','filter':'nearest'},hit
    return hit,image


def denied_old(exe, native):
    with pipe(exe,native) as (rpc,tool):
        sid,dims = begin(tool)
        info,raw = tool('scene_preview',dims)
        err,no = tool('scene_preview',{**dims,OLD_CAPTURE:True},'pick_scope')
        assert err['error']['path']=='objects[0]' and 'preview_receipt' not in err and not no
        tool('scene_close',{'scene_id':sid})
        return info,raw[0],err['error']


def red(exe,native):
    _,img,err = denied_old(exe,native)
    with pipe(exe,native) as (rpc,tool):
        sid,dims = begin(tool)
        undefined,no = tool('scene_preview',{**dims,CAPTURE:True},'invalid_arguments')
        r = rpc('tools/call',{'name':LOCATE,'arguments':lookup(sid,'preview_'+'0'*32,card_pixel(3))})
        assert r['error']['code']==-32602 and not no
        return {'old_linear_receipt':err,'new_capture_absent':undefined['error'],
                'new_locate_absent':{'jsonrpc_error':r['error']['code'],'message':r['error']['message']},
                'png_sha256':digest(img),'image':img}


def projective_uv(obj,xy):
    # Our tilted witness uses the independent pinhole/original triangle oracle
    # from the released R128 witness, not the raster or this sample response.
    return oracle(obj,xy)[0]


def assert_linear_sample(hit,obj,uv,extent,colors,image=0,tol=0.0):
    assert hit['object_id']==obj['id'] and len(hit['barycentric'])==3,hit
    assert all(abs(q-r)<=tol for q,r in zip(hit['uv0'],uv)),(hit,uv)
    block=hit['base_color_texture']
    assert {k:block[k] for k in ('image','size','filter','wrap')}=={
        'image':image,'size':list(extent),'filter':'linear','wrap':'repeat'},block
    assert 'texel' not in block and 'rgba8' not in block and 'rgb' not in hit and 'pixel_rgb' not in hit,hit
    math_uv=footprint(uv,extent,colors)
    exact_uv=footprint(hit['uv0'],extent,colors)
    for n,(got,want,exact) in enumerate(zip(block['taps'],math_uv['taps'],exact_uv['taps'],strict=True)):
        assert set(got)=={'texel','rgba8','weight'} and got['texel']==want['texel']==exact['texel'],(n,got,want,exact)
        assert got['rgba8']==want['rgba8']==exact['rgba8'] and got['weight']==exact['weight'],(n,got,want,exact)
        assert abs(got['weight']-want['weight'])<=max(1e-14,4*max(extent)*tol),(n,got,want,exact)
    assert len(block['linear_rgb'])==3 and all(abs(x-y)<=2e-7 for x,y in zip(block['linear_rgb'],exact_uv['linear_rgb'])),(block,exact_uv)
    assert math.isclose(math.fsum(t['weight'] for t in block['taps']),1.,abs_tol=1e-15)
    return block


def snapshot(exe,native,occlusion):
    _,old_png,old_error = denied_old(exe,native)
    h0,p0 = nearest_control(exe,native)
    samples=[]
    with pipe(exe,native) as (_,tool):
        sid,dims=begin(tool)
        frame,imgs=tool('scene_preview',{**dims,CAPTURE:True})
        assert imgs==[old_png]
        token=frame['preview_receipt']
        for i in range(9):
            time.sleep(.10)  # Keep the nine-swatch sweep within the actual MCP quota.
            h,p=tool(LOCATE,lookup(sid,token,card_pixel(i)))
            assert not p
            samples.append(assert_linear_sample(h['hit'],native['objects'][i],UVS[i],(3,2),COLORS))
        h1,p=tool(LOCATE,lookup(sid,token,card_pixel(9)))
        assert not p and h1['hit']==h0
        h,p=tool(LOCATE,lookup(sid,token,occlusion)); assert h['hit']['object_id']=='opaque-cover'
        assert h['hit']['uv0'] is None and h['hit']['base_color_texture'] is None and not p
        h,p=tool(LOCATE,lookup(sid,token,(0,0))); assert h['hit'] is None and not p
        tool('scene_close',{'scene_id':sid})
    return {'new_linear_samples':samples,'old_bound_nearest':h0,'image':old_png,'old_nearest_png':p0,'old_linear_error':old_error}


def rgb_controls(exe,native,target):
    controls={}
    target=rgb(target)
    for mode in ('correct','nearest','encoded','clamp','premultiplied'):
        sc=copy.deepcopy(native)
        del sc['images']
        for i,o in enumerate(sc['objects'][:-1]):
            del o['base_color_texture']
            color=swatch(UVS[i],i==9,mode)
            o['material']['base_color']=[a*b for a,b in zip(o['material']['base_color'],color)]
        mr=rgb(ordinary(exe,sc))
        controls[mode]=sum(target[i:i+3]!=mr[i:i+3] for i in range(0,len(mr),3))
    assert controls['correct']==0 and min(controls[k] for k in controls if k!='correct')>100,controls
    return controls


def encoded_image(extent, colors):
    w,h=extent
    n=len(colors[0]);assert n in (3,4) and len(colors)==w*h
    def chunk(tag, b):
        return struct.pack('>I',len(b))+tag+b+struct.pack('>I',zlib.crc32(tag+b))
    rows=b''.join(b'\0'+b''.join(map(bytes, colors[y*w:y*w+w])) for y in range(h))
    return base64.b64encode(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2 if n==3 else 6,0,0,0))+
           chunk(b'IDAT',zlib.compress(rows))+chunk(b'IEND',b'')).decode()


def sample_probes(exe,sc,cases):
    with pipe(exe,sc) as (_,tool):
        sid,dims=begin(tool)
        frame,imgs=tool('scene_preview',{**dims,CAPTURE:True});assert len(imgs)==1
        token=frame['preview_receipt']
        hits=[]
        for xy,error in cases:
            h,p=tool(LOCATE,lookup(sid,token,xy),error);assert not p
            hits.append(h['error'] if error else h['hit'])
        tool('scene_close',{'scene_id':sid})
    return hits,imgs[0]


def painted(name,chart,depths,uv,image=0):
    obj=panel(name,chart,depths,uv,image)
    obj['base_color_texture']['filter']='linear'
    return obj


def additional_geometry(exe):
    # Tilted triangle and near/side clipping: independent camera against
    # original A from R128; no screen-affine substitutes and no clipped-fan
    # UV renumbering. Asymmetric pick points avoid accidental texel centers.
    a=named(A,'tilted');a['base_color_texture']['filter']='linear'
    clip=painted('clip',[(-70,-45),(91,3),(20,97)],[.01,.09,.11],[[1.14,-.39],[-.65,2.21],[2.83,.11]])
    chart=[(-21,4),(60,9),(33,68)]
    from verify_mcp_painted_pick import COLORS as tilted_colors
    count=0
    for obj,xy,tol in [(a,[p for name,p in SAMPLES if name=='orange'],2e-6),
                       (clip,[(54,28),(45,38),(33,56),(73,17)],8e-6)]:
        sc=scene([obj]); hits,img=sample_probes(exe,sc,[(p,None) for p in xy]);
        assert img==ordinary(exe,sc)
        for p,h in zip(xy,hits):
            assert_linear_sample(h,obj,projective_uv(obj,p),(3,2),tilted_colors,tol=tol)
        count+=len(hits)
    degenerate=[]
    for extent,raw,uv in [((1,2),COLORS[:2],(-1.25,1.75)),
                           ((3,1),[c[:3] for c in COLORS[3:]],(.0625,-2.25)),
                           ((1,1),[(21,59,103,0)],(-2.125,7.625)),
                           ((3,2),COLORS,(2.**84,-2.**35))]:
        obj=painted('bounded-uv',chart,[4]*3,[uv]*3)
        sc=scene([obj]);sc['images']=[encoded_image(extent,raw)]
        out,png=sample_probes(exe,sc,[((29,29),None)])
        h=assert_linear_sample(out[0],obj,uv,extent,raw)
        assert png==ordinary(exe,sc)
        degenerate.append({'size':extent,'uv':uv,'sample':h})
    return {'projective_and_clipped_hits':count,'one_dim_and_large_repeat_controls':degenerate}


def typed_guards(exe,native):
    checks=[]
    with pipe(exe,native) as (_,tool):
        sid,dims=begin(tool)
        tool('scene_preview',{**dims,CAPTURE:'true'},'invalid_arguments');checks.append('mode-type')
        for mode in [OLD_CAPTURE,OLD_STATIC]:
            tool('scene_preview',{**dims,CAPTURE:True,mode:True},'invalid_arguments');checks.append('conflict-'+mode)
        tool('scene_preview',{**dims,CAPTURE:True,'width':193},'pick_budget');checks.append('dims')
    with pipe(exe,native) as (_,tool):
        sid,dims=begin(tool)
        sid2=tool('scene_open',{})[0]['scene_id']
        f,_=tool('scene_preview',{**dims,CAPTURE:True});token=f['preview_receipt'];args=lookup(sid,token,card_pixel(3))
        tool(OLD_LOCATE,args,'stale_preview');tool(STATIC_LOCATE,args,'stale_preview');checks.append('split-profile')
        tool(LOCATE,{**args,'scene_id':sid2},'stale_preview');checks.append('session')
        tool(LOCATE,{**args,'preview_receipt':'preview_'+'4'*32},'stale_preview');checks.append('different-token')
        tool(LOCATE,{**args,'preview_receipt':'bogus'},'invalid_arguments');checks.append('malformed-token')
        tool(LOCATE,{**args,'pixel':[SIZE[0],1]},'invalid_arguments');checks.append('outside')
        prior=tool('scene_inspect',{'scene_id':sid,'full':True})[0]
        one,p=tool(LOCATE,args);two,p2=tool(LOCATE,args);assert one==two and not p and not p2
        assert prior==tool('scene_inspect',{'scene_id':sid,'full':True})[0];checks.append('no-edit-repeat')
        tool('scene_preview',{**dims,CAPTURE:True,'width':193},'pick_budget')
        tool(LOCATE,args,'stale_preview');checks.append('failed-preview-does-not-leave-receipt')
    with pipe(exe,native) as (_,tool):
        sid,dims=begin(tool);f,_=tool('scene_preview',{**dims,CAPTURE:True});args=lookup(sid,f['preview_receipt'],card_pixel(3))
        tool('scene_apply',{'scene_id':sid,'expected_revision':0,'batch':{'version':1,
             'commands':[{'op':'delete_object','id':'opaque-cover'}]}})
        tool(LOCATE,args,'revision_conflict');tool(LOCATE,{**args,'expected_revision':1},'stale_preview');checks.append('revision')
        f,p=tool('scene_preview',{**dims,CAPTURE:True});after=lookup(sid,f['preview_receipt'],card_pixel(3,(0,0)),1)
        h,_=tool(LOCATE,after);assert h['hit']['object_id']==native['objects'][3]['id'];checks.append('newly-revealed-real-owner')
        tool('scene_preview',dims);tool(LOCATE,after,'stale_preview');checks.append('ordinary-invalidation')
    c=copy.deepcopy(native)
    for o in c['objects'][:-1]:
        o['base_color_texture'].pop('filter',None)
    with pipe(exe,c) as (_,tool):
        sid,dims=begin(tool);f,_=tool('scene_preview',{**dims,OLD_CAPTURE:True});args=lookup(sid,f['preview_receipt'],card_pixel(3))
        tool(LOCATE,args,'stale_preview');checks.append('old-token-to-new-tool')
    # Two distinct triangles, near clip and same authored plane but different
    # cyclic fan words. Reject tie; adding an actual front occluder reveals it.
    a=painted('cyclic-a',[(-70,-45),(91,3),(20,97)],[.01,.09,.11],[[-.125,.375]]*3)
    b=named(a,'cyclic-b');b['geometry']['indices']=[1,2,0]
    xy=(54,28)
    sample_probes(exe,scene([a,b]),[(xy,'ambiguous_pick')]);checks.append('cyclic-tie')
    flat=painted('flat',[(7,9),(47,14),(22,66)],[4]*3,[[-.125,.375]]*3)
    front=named(flat,'front');tiny=f32(4-2**-22)
    for p in front['geometry']['positions']:p[2]=-tiny
    dup=named(flat,'dup'); h,_=sample_probes(exe,scene([dup,flat,front]),[((25,31),None)])
    assert h[0]['object_id']=='front';checks.append('hidden-tie-not-veto')
    # A supported nearest MASK / data role elsewhere must invalidate this
    # profile rather than reinterpret the painted target or give a token.
    for kind in ('mask','metallic_roughness','normal'):
        sc=copy.deepcopy(native);n=sc['objects'][9]
        if kind=='mask': n['base_color_texture']['alpha_cutoff']=0
        if kind=='metallic_roughness': n['metallic_roughness_texture']={'image':0}
        if kind=='normal':
            sc['images'].append(encoded_image((1,1),[(128,128,255,255)]))
            n['normal_texture']={'image':1,'scale':1,'tangents_f32le':base64.b64encode(struct.pack('<ffff',1,0,0,1)*4).decode()}
        with pipe(exe,sc) as (_,tool):
            sid,dims=begin(tool); plain,im=tool('scene_preview',dims);assert len(im)==1
            r,no=tool('scene_preview',{**dims,CAPTURE:True},'pick_scope')
            assert r['error']['path']=='objects[9]' and not no and 'preview_receipt' not in r
            checks.append(kind+'-anywhere');tool('scene_close',{'scene_id':sid})
    return checks


def malformed_native(exe, baseline, native, out):
    found={}
    for tag,attrs,code,path in [
        ('unknown_filter',{'filter':'mipmap'},'invalid_json','$'),
        ('absent_image',{'image':99},'invalid_texture','objects[0]'),
        ('linear_mask',{'alpha_cutoff':0},'unsupported_texture','objects[0]'),
    ]:
        sc=copy.deepcopy(native);sc['objects'][0]['base_color_texture'].update(attrs)
        content=encode(sc); origin=out/(tag+'.json');origin.write_bytes(content)
        errors=[]
        for program in (exe,baseline):
            p=subprocess.run([program,'mcp','--scene',origin],input=b'',capture_output=True,timeout=12)
            assert p.returncode==1 and not p.stdout and origin.read_bytes()==content,(p.returncode,p.stdout,p.stderr)
            error=json.loads(p.stderr)['error'];assert (error['code'],error['path'])==(code,path),error
            errors.append(error)
        assert errors[0]==errors[1]
        found[tag]=errors[0]
    return found


def alpha_and_legacy(exe,native,reference,expect):
    colors=[(*c[:3],255-c[3]) for c in COLORS]
    sc=copy.deepcopy(native);sc['images']=[encoded_image((3,2),colors)]
    # The legacy older transport gets exactly the same hit payload in
    # its text result, while the actual OPAQUE image ignores new alpha.
    with open_pipe(exe,legacy=True,source=encode(sc)) as (_,tool):
        sid,dims=begin(tool)
        frame,img=tool('scene_preview',{**dims,CAPTURE:True});assert img==[reference]
        d,no=tool(LOCATE,lookup(sid,frame['preview_receipt'],card_pixel(3)))
        assert not no
        info=assert_linear_sample(d['hit'],sc['objects'][3],UVS[3],(3,2),colors)
        assert info['linear_rgb']==expect['linear_rgb']
        assert all(t['rgba8'][3]==255-q['rgba8'][3] for t,q in zip(info['taps'],expect['taps']))
        tool('scene_close',{'scene_id':sid})
    return info


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('engine',type=Path);p.add_argument('--baseline',required=True,type=Path)
    p.add_argument('--proof-dir',required=True,type=Path);p.add_argument('--red',action='store_true')
    a=p.parse_args(); out=a.proof_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): raise SystemExit('Choose a new/empty --proof-dir.')
    exe,baseline=a.engine.resolve(),a.baseline.resolve()
    assert digest(baseline.read_bytes())==R128,'wrong R128 Linux Release'
    native,xy=compile_fixture(baseline,out)
    if a.red:
        assert digest(exe.read_bytes())==R128
        r=red(exe,native); img=r.pop('image'); n,nimg=nearest_control(exe,native)
        (out/'linear.png').write_bytes(img);(out/'nearest-control.png').write_bytes(nimg)
        assert img!=nimg
        points=[{'i':i,'xy':card_pixel(i),'id':native['objects'][i]['id'], 'uv0':UVS[i],
                **footprint(UVS[i],(3,2),COLORS)} for i in range(9)]
        assert points[3]['uv0']==(-.125,.375) and points[3]['taps'][0]['texel']==[2,0]
        r.update({'binary_sha256':R128,'frame':SIZE,'source_glb_sha256':digest((out/'source.glb').read_bytes()),
                  'committed_scene_sha256':digest((out/'committed.json').read_bytes()),'nearest_control_hit':n,
                  'nearest_png_sha256':digest(nimg),'oracle':points,'occluded_xy':xy,
                  'independent_scalar_control_diff_px':rgb_controls(exe,native,img)})
    else:
        r=snapshot(exe,native,xy)
        _,ref,re=denied_old(baseline,native); assert r['image']==ref and r['old_linear_error']==re
        n,np=nearest_control(baseline,native); assert r['old_bound_nearest']==n and r['old_nearest_png']==np
        image=r.pop('image'); (out/'linear.png').write_bytes(image);(out/'nearest-control.png').write_bytes(r.pop('old_nearest_png'))
        r.update(additional_geometry(exe));r['guard_checks']=typed_guards(exe,native)
        r['independent_scalar_control_diff_px']=rgb_controls(exe,native,image)
        r['malformed_native_failures']=malformed_native(exe,baseline,native,out)
        r['legacy_transport_alpha_flip']=alpha_and_legacy(exe,native,image,r['new_linear_samples'][3])
        r.update({'candidate_sha256':digest(exe.read_bytes()),'baseline_sha256':R128,'unchanged_png_sha256':digest(image)})
    (out/'receipt.json').write_bytes(encode(r)+b'\n')
    print(digest((out/'receipt.json').read_bytes()))


if __name__=='__main__':
    main()
