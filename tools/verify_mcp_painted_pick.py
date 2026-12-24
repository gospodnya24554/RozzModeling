#!/usr/bin/env python3
"""Independent pinhole/PNG oracle against the real painted-pick MCP stdio tools (Linux)."""
import argparse
import base64
import copy
import hashlib
import json
import math
from pathlib import Path
import subprocess
import struct
import time
import zlib
from verify_mcp_visible_receipt import open_pipe

SIZE = (96, 72)
F = SIZE[1] / (2 * math.tan(math.pi / 6))
COLORS = [(181, 7, 37, 0), (15, 173, 46, 27), (31, 69, 217, 92),
          (244, 136, 23, 109), (17, 211, 199, 183), (231, 219, 69, 255)]
MODE = 'painted_pick_receipt'
LOCATE = 'scene_locate_painted_texel'
OLD = 'scene_locate_static_bend_anchor'

def chunk(kind, data):
    return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))

def png(colors=COLORS):
    raw = b''.join(b'\0' + bytes(n for color in colors[row*3:row*3+3] for n in color) for row in range(2))
    hi = struct.pack('>IIBBBBB', 3, 2, 8, 6, 0, 0, 0)
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', hi) + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b'')

def panel(name, screen, depths, uv, image=0):
    # z is distance along -Z. World positions are rounded by JSON -> f32 in the engine.
    points = [[(x + .5 - SIZE[0]/2)*z/F, (SIZE[1]/2 - .5 - y)*z/F, -z]
              for (x,y),z in zip(screen,depths)]
    obj = {'id':name, 'position':[0,0,0], 'geometry':{'kind':'mesh','positions':points,
           'normals':[[0,0,1]]*3,'indices':[0,1,2], 'uv':uv},
           'material':{'base_color':[.77,.91,.69],'roughness':.8,'metallic':0}}
    if image is not None:
        obj['base_color_texture'] = {'image':image, 'alpha_factor':0.0}
    return obj

def scene(objects):
    # 0 and 1 are deliberately distinct table slots with identical encoded bytes.
    b = base64.b64encode(png()).decode()
    return {'version':1, 'camera':{'eye':[0,0,0], 'target':[0,0,-1],'fov_y_deg':60},
        'light':{'direction':[.2,.3,.85], 'color':[1,1,1], 'intensity':0},
        'images':[b,b], 'objects':objects}

LEFT = [(7,9), (47,14), (22,66)]
RIGHT = [(47,10), (94,19), (61,67)]
UV_A = [[-1.11, .26],[2.25, -.67], [.39, 2.91]]
UV_B = [[1.14, -.39],[-.65, 2.21], [2.83, .11]]
A = panel('orange', LEFT, [2.25,3,5], UV_A)
B = panel('teal', RIGHT, [5,2.5,3], UV_B, 1)
SAMPLES = [('orange', xy) for xy in [(19,21),(32,22),(25,31),(28,44),(23,52),(16,35)]] + [
          ('teal', xy) for xy in [(59,23),(73,24),(69,32),(62,36),(60,44),(65,52)]]

def bary2(xy, abc):
    (x,y)=xy; (ax,ay),(bx,by),(cx,cy)=abc
    d=(bx-ax)*(cy-ay)-(cx-ax)*(by-ay)
    b=((x-ax)*(cy-ay)-(cx-ax)*(y-ay))/d
    c=((bx-ax)*(y-ay)-(x-ax)*(by-ay))/d
    return [1-b-c,b,c]

def oracle(obj, pixel):
    f32 = lambda v:struct.unpack('<f',struct.pack('<f',v))[0]
    v = [list(map(f32,v)) for v in obj['geometry']['positions']]
    z = [-p[2] for p in v]
    proj = [[SIZE[0]/2-.5 + F*p[0]/d, SIZE[1]/2-.5 - F*p[1]/d] for p,d in zip(v,z)]
    screen_b = bary2(pixel,proj)
    w = [s/d for s,d in zip(screen_b,z)]
    w = [x/sum(w) for x in w]
    assert min(w)>0 and max(w)<1, (pixel,w)
    uv = [sum(x*f32(t[k]) for x,t in zip(w,obj['geometry']['uv'])) for k in (0,1)]
    cell = [math.floor((t%1)*n) for t,n in zip(uv,(3,2))]
    return uv,cell,COLORS[cell[1]*3+cell[0]]

def pipe(exe, sc):
    return open_pipe(exe,source=json.dumps(sc,allow_nan=False).encode())

def begin(tool):
    sid=tool('scene_open',{})[0]['scene_id']
    return sid, {'scene_id':sid,'width':SIZE[0],'height':SIZE[1]}

def lookup(sid,receipt,pixel,rev=0):
    return {'scene_id':sid,'expected_revision':rev,'preview_receipt':receipt,'pixel':pixel}

def run(exe):
    sc=scene([A,B]); hit_count=0
    with pipe(exe,sc) as (_,tool):
        sid,dims=begin(tool)
        ordinary,reference = tool('scene_preview',dims)
        frame,img=tool('scene_preview',{**dims,MODE:True})
        assert img == reference, 'receipt preview changed ordinary PNG'
        receipt=frame['preview_receipt']
        for owner,pix in SAMPLES:
            time.sleep(.31)  # Keep a complete stdio sweep inside the service charging policy.
            h=tool(LOCATE,lookup(sid,receipt,pix))[0]['hit']
            ob=A if owner=='orange' else B
            uv,xy,color=oracle(ob,pix)
            assert h['object_id']==owner and h['triangle_index']==0 and h['vertex_indices']==[0,1,2],h
            assert all(abs(a-b)<2e-6 for a,b in zip(h['uv0'],uv)),(h['uv0'],uv)
            t=h['base_color_texture']
            assert t['image']==ob['base_color_texture']['image'] and t['size']==[3,2],t
            assert t['texel']==xy and list(color)==t['rgba8'] and t['filter']=='nearest' and t['wrap']=='repeat',t
            hit_count+=1
        assert tool(LOCATE,lookup(sid,receipt,[0,0]))[0]['hit'] is None
        tool(OLD,lookup(sid,receipt,[25,31]),'stale_preview')
        tool('scene_preview',dims)
        tool(LOCATE,lookup(sid,receipt,[25,31]),'stale_preview')
        tool('scene_close',{'scene_id':sid})
    return {'independent_hits':hit_count,'png_sha256':hashlib.sha256(reference[0]).hexdigest()}


def ordinary(exe, sc):
    with pipe(exe,sc) as (_,tool):
        sid,dims=begin(tool)
        _,pngs=tool('scene_preview',dims)
        tool('scene_close',{'scene_id':sid})
    return pngs[0]


def rgb(png_bytes):
    out=subprocess.run(['ffmpeg','-nostdin','-v','error','-threads','1','-f','image2pipe',
        '-vcodec','png','-i','pipe:0','-frames:v','1','-f','rawvideo','-pix_fmt','rgb24',
        '-threads','1','pipe:1'],input=png_bytes,stdout=subprocess.PIPE,check=True,timeout=12).stdout
    assert len(out)==SIZE[0]*SIZE[1]*3
    return out


def shade_witness(exe, baseline=None):
    sc=scene([A,B]); ref=ordinary(exe,sc); actual=rgb(ref)
    if baseline:
        assert ordinary(baseline,sc)==ref, 'ordinary frame differs from R127 PNG'
    uniform=[]
    for color in COLORS:
        flat=base64.b64encode(png([color]*6)).decode()
        uniform.append(rgb(ordinary(exe,{**sc,'images':[flat,flat]})))
    for owner,pix in SAMPLES:
        _,xy,_=oracle(A if owner=='orange' else B,pix)
        off=3*(pix[1]*SIZE[0]+pix[0]); n=xy[0]+3*xy[1]
        at=[s[off:off+3] for s in uniform]
        assert len(set(at))==len(at) and actual[off:off+3]==at[n],(pix,xy,at)
    return {'distinct_uniform_shader_controls':len(uniform),'actual_pixel_rgbs':len(SAMPLES),
            'unchanged_r127_png':bool(baseline)}


def probe_scene(exe, sc, probes):
    with pipe(exe,sc) as (_,tool):
        sid,dims=begin(tool)
        d,r=tool('scene_preview',{**dims,MODE:True})
        assert len(r)==1
        results=[]
        for xy,error in probes:
            h,extra=tool(LOCATE,lookup(sid,d['preview_receipt'],xy),error)
            assert not extra
            results.append(h['error'] if error else h['hit'])
        tool('scene_close',{'scene_id':sid})
    return results


def named(o,name):
    t=copy.deepcopy(o);t['id']=name;return t


def guards(exe, with_linear=False):
    count=0
    # Coplanar scalar or painted ties do not inherit submission order from a
    # different purpose (legacy bend picker). This includes cyclic indexing.
    dup=named(A,'copy');dup['geometry']['indices']=[1,2,0]
    pixels=[p for n,p in SAMPLES if n=='orange']
    probe_scene(exe,scene([A,dup]),[(p,'ambiguous_pick') for p in pixels]); count+=len(pixels)
    same_mesh=named(A,'two-faces');same_mesh['geometry']['indices']=[0,1,2,1,2,0]
    probe_scene(exe,scene([same_mesh]),[(pixels[0],'ambiguous_pick')]);count+=1
    # Not duplicate vertices or one object: independently authored triangles
    # on the very same slanted dyadic plane, z=-4+x/4+y/2.
    wide=named(A,'wide'); narrow=named(B,'narrow')
    for obj,xy in [(wide,[(-2,-1),(2,-1),(0,2)]),(narrow,[(-1,-1.25),(1.5,-.75),(-.5,1.5)])]:
        obj['geometry']['positions']=[[x,y,-4+x/4+y/2] for x,y in xy]
    probe_scene(exe,scene([wide,narrow]),[((47,36),'ambiguous_pick'),((50,39),'ambiguous_pick')]);count+=2
    # True adjacent reciprocal f32 words (not an epsilon). Hidden ties have
    # no effect in either submission order. A scalar front is not paint-through.
    back=panel('back',LEFT,[4]*3,UV_A); tied=named(back,'other-back')
    near=struct.unpack('<f',struct.pack('<I',0x407fffff))[0]
    front=panel('front',LEFT,[near]*3,UV_B,1)
    assert struct.unpack('<I',struct.pack('<f',1/near))[0]==0x3e800001
    for order in [[tied,front,back],[front,tied,back],[tied,back,front]]:
        h=probe_scene(exe,scene(order),[(pixels[0],None)])[0]
        assert h['object_id']=='front' and h['base_color_texture']['image']==1
        count+=1
    blocker=named(front,'solid');del blocker['base_color_texture']
    h=probe_scene(exe,scene([back,blocker]),[(pixels[0],None)])[0]
    assert h['object_id']=='solid' and h['base_color_texture'] is None and h['uv0'] is None
    count+=1
    # Tests a clipped fan: a vertex is behind z=.02 and outside two sides.
    clip=panel('clip',[(-70,-45),(91,3),(20,97)],[.01,.09,.11],UV_B)
    clip_xy=[(54,28),(45,38),(33,56),(73,17)]
    hits=probe_scene(exe,scene([clip]),[(p,None) for p in clip_xy]);
    for h,p in zip(hits,clip_xy):
        uv,xy,color=oracle(clip,p)
        assert h['object_id']=='clip' and max(abs(a-b) for a,b in zip(h['uv0'],uv))<8e-6,(p,h,uv)
        assert h['base_color_texture']['texel']==xy and h['base_color_texture']['rgba8']==list(color)
    count+=len(hits)
    # Native sampler uses half-open repeating coordinates even across negative
    # integral seams, with top-left v=0 and original encoded bytes (OPAQUE).
    constant=panel('boundary',LEFT,[4]*3,[[-2.,3.]]*3)
    h=probe_scene(exe,scene([constant]),[(pixels[0],None)])[0]
    assert h['uv0']==[-2.,3.] and h['base_color_texture']['texel']==[0,0] and h['base_color_texture']['rgba8']==list(COLORS[0]);count+=1
    # Genuine, valid PNG maps, not malformed descriptor rejections. An authored
    # MASK (even if alpha cutoff zero accepts all fragments) is still out-of-scope.
    for kind in ['mask','normal','metallic_roughness']:
        sc=scene([named(A,'first'),named(B,'unsupported')]); o=sc['objects'][1]
        if kind=='mask': o['base_color_texture']['alpha_cutoff']=0
        if kind=='normal':
            sc['images'].append(base64.b64encode(png([(128,128,255,255)]*6)).decode())
            o['normal_texture']={'image':2,'scale':1,'tangents_f32le':base64.b64encode(struct.pack('<ffff',1,0,0,1)*3).decode()}
        if kind=='metallic_roughness': o['metallic_roughness_texture']={'image':1}
        with pipe(exe,sc) as (_,tool):
            sid,dims=begin(tool); d0,base=tool('scene_preview',dims)
            d,imgs=tool('scene_preview',{**dims,MODE:True},'pick_scope')
            assert not imgs and d['error']['path']=='objects[1]' and 'preview_receipt' not in d
            assert tool('scene_preview',dims)==(d0,base);tool('scene_close',{'scene_id':sid})
        count+=1
    # Old receipts cannot be presented to new tool; no implicit recapture,
    # actor switches, offline ID substitution, preview retries or mutation.
    sc=scene([A,B]);
    with pipe(exe,sc) as (_,tool):
        sid,dims=begin(tool); prior=tool('scene_inspect',{'scene_id':sid,'full':True})[0]
        tool('scene_preview',{**dims,'pick_receipt':True},'pick_scope')
        tool('scene_preview',{**dims,MODE:True,'pick_receipt':True},'invalid_arguments')
        tool('scene_preview',{**dims,MODE:'yes'},'invalid_arguments')
        tool('scene_preview',{**dims,MODE:True,'width':193},'pick_budget')
        frame,_=tool('scene_preview',{**dims,MODE:True}); token=frame['preview_receipt']
        tool(LOCATE,lookup(sid,token,[SIZE[0],23]),'invalid_arguments')
        assert tool('scene_inspect',{'scene_id':sid,'full':True})[0]==prior
        tool('scene_apply',{'scene_id':sid,'expected_revision':0,'batch':{'version':1,'commands':[{'op':'delete_object','id':'orange'}]}})
        tool(LOCATE,lookup(sid,token,pixels[0]),'revision_conflict')
        tool(LOCATE,lookup(sid,token,pixels[0],1),'stale_preview')
        frame,_=tool('scene_preview',{**dims,MODE:True}); new=frame['preview_receipt'];assert token!=new
        assert tool(LOCATE,lookup(sid,new,pixels[0],1))[0]['hit'] is None
        tool('scene_close',{'scene_id':sid})
    count+=8
    scalar=scene([blocker]);scalar.pop('images')
    with pipe(exe,scalar) as (_,tool):
        sid,dims=begin(tool); old,_=tool('scene_preview',{**dims,'pick_receipt':True})
        tool(LOCATE,lookup(sid,old['preview_receipt'],pixels[0]),'stale_preview')
        sid2=tool('scene_open',{})[0]['scene_id']
        one,_=tool('scene_preview',{**dims,MODE:True})
        tool(LOCATE,lookup(sid2,one['preview_receipt'],pixels[0]),'stale_preview')
        tool('scene_close',{'scene_id':sid});tool(LOCATE,lookup(sid,one['preview_receipt'],pixels[0]),'unknown_scene')
        tool('scene_close',{'scene_id':sid2})
    count+=3
    diff_pixels=None
    if with_linear:
        # BOTH bind the very SAME image slot; no per-image filter decision is valid.
        nearest=scene([named(A,'nearest'),named(B,'also-nearest')]);nearest['objects'][1]['base_color_texture']['image']=0
        lin=copy.deepcopy(nearest);lin['objects'][1]['base_color_texture']['filter']='linear'
        before=rgb(ordinary(exe,nearest));after=rgb(ordinary(exe,lin));
        diff_pixels=sum(before[i:i+3]!=after[i:i+3] for i in range(0,len(before),3));assert diff_pixels>0
        with pipe(exe,lin) as (_,tool):
            sid,dims=begin(tool); d,imgs=tool('scene_preview',{**dims,MODE:True},'pick_scope')
            assert not imgs and d['error']['path']=='objects[1]' and 'preview_receipt' not in d
            tool('scene_close',{'scene_id':sid})
        count+=1
    return {'guard_checks':count,'shared_slot_linear_changed_pixels':diff_pixels}

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('engine',type=Path); ap.add_argument('--with-linear',action='store_true')
    ap.add_argument('--baseline',type=Path,help='optional frozen R127 binary for byte-for-byte ordinary PNG')
    args=ap.parse_args(); exe=args.engine.resolve()
    print(json.dumps({**run(exe),**shade_witness(exe,args.baseline.resolve() if args.baseline else None),
                      **guards(exe,args.with_linear)},indent=2))
