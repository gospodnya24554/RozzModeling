#!/usr/bin/env python3
"""Authored raw G/B metallic-roughness checked against tessellated materials."""
import argparse
import base64
import copy
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import zlib

from verify_authored_normal_fixture import rgb, rozz, sha
from verify_normal_map import make_glb, unpack, image

R=65
DATA=[(245,20,232,0),(21,202,37,255),(89,127,127,13),
      (11,20,232,255),(202,0,255,8),(64,255,0,63)]
COLOR=[(106,43,172,0),(83,189,95,255),(126,99,53,0),
       (59,124,204,255),(214,187,131,0),(106,221,176,255)]
BASE=[.65,.29,.17]
RF=.62
MF=.73
CAM={'eye':[0,0,3.5],'target':[0,0,0],'fov_y_deg':45}
CLIP={'eye':[.25,0,.24],'target':[-1.4,0,-.5],'fov_y_deg':70}
LIGHT={'direction':[.26,.12,1.],'color':[1,1,1],'intensity':2.0}
QUAD=[(-1,-1),(1,-1),(1,1),(-1,1)]

def png(w,h,pixels):
    def ck(name,b):
        return struct.pack('>I',len(b))+name+b+struct.pack('>I',zlib.crc32(name+b))
    n=len(pixels[0]); b=bytes(c for p in pixels for c in p); stride=w*n
    assert n in (3,4) and len(b)==h*stride
    return (b'\x89PNG\r\n\x1a\n'+ck(b'IHDR',struct.pack('>IIBBBBB',w,h,8,6 if n==4 else 2,0,0,0))
            +ck(b'sRGB',b'\0')+ck(b'IDAT',zlib.compress(b''.join(b'\0'+b[y*stride:(y+1)*stride] for y in range(h))))
            +ck(b'IEND',b''))

def uv(x,y):
    return -.25+1.25*(x+1),1.5-.75*(y+1)

def asset(path,data=DATA,base=None,mirror=False,rough=RF,alpha_mode=None,normal=False):
    contents=bytearray(); views=[]; attrs=[]
    def view(blob,target=None):
        contents.extend(bytes((-len(contents))%4))
        entry={'buffer':0,'byteOffset':len(contents),'byteLength':len(blob)}
        if target:entry['target']=target
        views.append(entry); contents.extend(blob)
        return len(views)-1
    def a(rows,kind):
        attrs.append({'bufferView':view(b''.join(struct.pack('<'+'f'*len(row),*row) for row in rows),34962),
                      'type':kind,'componentType':5126,'count':len(rows)})
        return len(attrs)-1
    pos=a([(x,y,0) for x,y in QUAD],'VEC3'); attrs[pos].update(min=[-1,-1,0],max=[1,1,0])
    norms=a([(0,0,1)]*4,'VEC3'); coords=a([uv(x,y) for x,y in QUAD],'VEC2')
    attributes={'POSITION':pos,'NORMAL':norms,'TEXCOORD_0':coords}
    if normal: attributes['TANGENT']=a([(1,0,0,1)]*4,'VEC4')
    ix=len(attrs); attrs.append({'bufferView':view(struct.pack('<6H',0,1,2,0,2,3),34963),
                                'type':'SCALAR','componentType':5123,'count':6})
    imgs=[png(3,2,data)]
    mat={'pbrMetallicRoughness':{'baseColorFactor':BASE+[.5],'roughnessFactor':rough,
          'metallicFactor':MF,'metallicRoughnessTexture':{'index':0,'texCoord':0}}}
    if base=='alias': mat['pbrMetallicRoughness']['baseColorTexture']={'index':0}
    if base=='other':
        imgs.append(png(2,3,COLOR)); mat['pbrMetallicRoughness']['baseColorTexture']={'index':len(imgs)-1}
    if normal:
        sample=(128,128,255,0) if normal is True else (187,104,249,0)
        imgs.append(png(1,1,[sample])); mat['normalTexture']={'index':len(imgs)-1,'scale':0. if normal is True else normal}
    if alpha_mode: mat['alphaMode']=alpha_mode
    node={'mesh':0}
    if mirror: node['scale']=[-2,.75,1.5]
    doc={'asset':{'version':'2.0'},'scene':0,'scenes':[{'nodes':[0]}],'nodes':[node],
         'meshes':[{'primitives':[{'attributes':attributes,'indices':ix,'material':0,'mode':4}]}],
         'materials':[mat], 'accessors':attrs, 'samplers':[{'magFilter':9728,'minFilter':9728,'wrapS':10497,'wrapT':10497}],
         'textures':[{'source':i,'sampler':0} for i in range(len(imgs))],
         'images':[{'bufferView':view(b),'mimeType':'image/png'} for b in imgs],
         'bufferViews':views, 'buffers':[{'byteLength':len(contents)}]}
    make_glb(path,doc,contents)
    return imgs

def save(p,d):
    p.write_text(json.dumps(d,separators=(',',':'))); return p

def source(binary,p,m=None):
    out=p.with_suffix('.json')
    rozz(binary,['import','--asset',p,'--out',out],True)
    d=json.loads(out.read_text())
    assert 'metallic_roughness_texture' in d['objects'][0]
    assert len(d['objects'])==1
    d['camera']=m or CAM; d['light']=LIGHT
    return d

def capture(binary,work,name,d):
    scene=save(work/(name+'.json'),d)
    out=work/(name+'.png')
    rozz(binary,['render','--scene',scene,'--width',R,'--height',R,'--out',out],True)
    return rgb('ffmpeg',out,3*R*R)

def srgb(v):
    x=v/255
    return x/12.92 if x<=.04045 else ((x+.055)/1.055)**2.4

def sample(uv,pixels,w,h):
    u,v=uv
    return pixels[math.floor((v%1)*h)*w+math.floor((u%1)*w)]

def intervals(lo,hi,linear_a,linear_b,subdivisions):
    coords=[lo,hi]
    for n in subdivisions:
        coords += [x for i in range(-10*n,11*n)
                   if lo < (x:=(i/n-linear_b)/linear_a) < hi]
    values=sorted(set(coords))
    return list(zip(values,values[1:]))

def analytic(base,mirror,rough,cam,wrong=None):
    """Independent grid split at the union of repeated color/data texel edges."""
    nodes=[]
    ux=intervals(-1,1,1.25,1.,[3,2] if base=='other' else [3])
    vy=intervals(-1,1,-.75,.75,[2,3] if base=='other' else [2])
    for a,b in ux:
        for c,d in vy:
            s=uv((a+b)/2,(c+d)/2)
            _,g,m,_=sample(s,DATA,3,2)
            if wrong=='swap': g,m=m,g
            rg=lambda q:srgb(q) if wrong=='gamma-data' else q/255
            c0=sample(s,DATA,3,2) if base=='alias' else (sample(s,COLOR,2,3) if base=='other' else None)
            color=BASE if c0 is None else [k*(j/255 if wrong=='linear-color' else srgb(j)) for k,j in zip(BASE,c0)]
            corners=[(a,c),(b,c),(b,d),(a,d)]
            if mirror:corners.reverse()
            geo={'kind':'mesh','positions':[[-2*x,.75*y,0] if mirror else [x,y,0] for x,y in corners],
                 'normals':[[0,0,1]]*4,'indices':[0,1,2,0,2,3]}
            nodes.append({'id':f'cell{len(nodes)}','position':[0,0,0],'geometry':geo,
                          'material':{'base_color':color,'roughness':max(.04,rough*rg(g)),
                                      'metallic':MF*rg(m)}})
    return {'version':1,'camera':cam,'light':LIGHT,'objects':nodes}

def marks(cam,mirror,base):
    e,t=cam['eye'],cam['target']; delta=[b-a for a,b in zip(e,t)]
    l=math.sqrt(sum(a*a for a in delta)); f=[a/l for a in delta]; r=[-f[2],0,f[0]]
    if cam is CLIP:
        extent=2 if mirror else 1
        ends=[(x-e[0])*f[0]-e[2]*f[2] for x in [-extent,extent]]
        assert min(ends)<.02<max(ends),ends
    focal=.5*R/math.tan(math.radians(cam['fov_y_deg'])/2)
    locate=[]
    for py in range(7,R-7,4):
        for px in range(7,R-7,4):
            sx=(px+.5-R/2)/focal; sy=(R/2-py-.5)/focal
            rz=f[2]+r[2]*sx
            if rz>=0: continue
            depth=-e[2]/rz; X=e[0]+depth*(f[0]+r[0]*sx); Y=depth*sy
            x=-X/2 if mirror else X; y=Y/.75 if mirror else Y
            if not(depth>.04 and abs(x)<.97 and abs(y)<.94): continue
            u,v=uv(x,y)
            d=lambda x,n:abs(x*n-round(x*n))
            if d(u,3)<.15 or d(v,2)<.15 or base=='other' and (d(u,2)<.15 or d(v,3)<.15):continue
            locate.append((px,py))
    assert len(locate)>=15,(mirror,base,len(locate))
    return locate

def deltas(a,b,points):
    return [max(abs(a[i+j]-b[i+j]) for j in range(3))
            for x,y in points for i in [3*(y*R+x)]]

def refuse(binary,opt,out=None,needle=None,code=None,no_adapter=False):
    marker=b'preserve old output'
    if out:out.write_bytes(marker)
    env={**os.environ,'WGPU_BACKEND':'dx12','EGL_PLATFORM':'unavailable'} if no_adapter else None
    p=subprocess.run([str(binary),*map(str,opt)],env=env,capture_output=True,timeout=12)
    assert p.returncode and not p.stdout,(opt,p)
    e=json.loads(p.stderr)['error']
    if code:assert e['code']==code,(opt,e)
    if needle:assert needle in e['message'].lower(),(opt,e)
    if out:assert out.read_bytes()==marker,opt
    return e

def main(binary,work,red):
    p=work/'data-alias.glb'; imgs=asset(p,base='alias')
    if red:
        out=work/'baseline-sentinel.json'
        e=refuse(binary,['import','--asset',p,'--out',out],out,code='unsupported_texture')
        print('R43 RED: valid embedded OPAQUE metallicRoughnessTexture rejected; old native destination intact:',e)
        return

    alias=source(binary,p)
    assert len(alias['images'])==1
    assert base64.b64decode(alias['images'][0])==imgs[0]
    assert alias['objects'][0]['metallic_roughness_texture']['image']==alias['objects'][0]['base_color_texture']['image']
    q=marks(CAM,False,'alias')
    a=capture(binary,work,'actual-alias',alias)
    expected=capture(binary,work,'analytic-alias',analytic('alias',False,RF,CAM))
    correct=deltas(a,expected,q);assert max(correct)<=1,correct
    for wrong in ('swap','gamma-data','linear-color'):
        ctl=capture(binary,work,'control-'+wrong,analytic('alias',False,RF,CAM,wrong))
        bad=deltas(a,ctl,q);assert max(bad)>=8 and sum(e>=4 for e in bad)>=3,(wrong,bad)
    print('alias PNG has correct linear G/B and independent base sRGB at',len(q),'points, max',max(correct))

    for stem,mirror,kind,count in (('clipped-repeat',False,None,65),('clipped-reflected',True,'other',24)):
        p=work/(stem+'.glb');asset(p,mirror=mirror,base=kind)
        d=source(binary,p,CLIP); q=marks(CLIP,mirror,kind)
        assert len(q)==count,len(q)
        actual=capture(binary,work,stem,d)
        scalar=capture(binary,work,stem+'-analytic',analytic(kind,mirror,RF,CLIP))
        error=deltas(actual,scalar,q); assert max(error)<=1,(stem,error)
        print(stem,len(q),'strict footprint probes, max',max(error))

    p=work/'low-authored.glb'; imgs_low=asset(p,rough=.02)
    low=source(binary,p)
    assert struct.pack('<f',low['objects'][0]['material']['roughness'])==struct.pack('<f',.02)
    q=marks(CAM,False,None)
    low_frame=capture(binary,work,'low-actual',low)
    floor=capture(binary,work,'low-brdf-floor',analytic(None,False,.02,CAM))
    assert max(deltas(low_frame,floor,q))<=1
    # Same accepted shading, different authored green still survives.
    twin=work/'ra-changes.glb'; asset(twin,data=[(255-r,g,b,255-a) for r,g,b,a in DATA],rough=.02)
    assert capture(binary,work,'ra-ignored',source(binary,twin))==low_frame
    rgb_case=work/'data-rgb.glb'; asset(rgb_case,data=[p[:3] for p in DATA],rough=.02)
    assert capture(binary,work,'rgb-data',source(binary,rgb_case))==low_frame
    case=work/'normal-plus-data.glb'; asset(case,rough=.02,normal=True)
    assert capture(binary,work,'zero-normal-with-data',source(binary,case))==low_frame
    native=save(work/'saved-factor.json',low)
    for suffix in ['glb','gltf']:
        result=work/('roundtrip.'+suffix)
        rozz(binary,['export','--scene',native,'--out',result],True)
        d,b=unpack(result); material=d['materials'][0]['pbrMetallicRoughness']
        assert struct.pack('<ff',material['roughnessFactor'],material['metallicFactor'])==struct.pack('<ff',.02,MF),material
        assert image(d,b,material['metallicRoughnessTexture']['index'])==imgs_low[0]
        assert capture(binary,work,'reopened-'+suffix,source(binary,result))==low_frame
    print('original factor .02 and PNG survive both container roundtrips; shading floor, zero-normal mix and R/A twin exact')

    combined=work/'three-roles.glb'; asset(combined,base='alias',normal=.65)
    three=capture(binary,work,'three-roles-active',source(binary,combined))
    ref=analytic('alias',False,RF,CAM)
    raw=[(2*v/255-1)*(.65 if i<2 else 1.) for i,v in enumerate((187,104,249))]
    denom=math.sqrt(sum(x*x for x in raw)); n=[x/denom for x in raw]
    for o in ref['objects']:o['geometry']['normals']=[n]*4
    three_ref=capture(binary,work,'three-roles-baked-shading',ref)
    q=marks(CAM,False,'alias')
    error=deltas(three,three_ref,q); assert max(error)<=1,error
    assert max(deltas(three,a,q))>=8
    print('base + MR + nonzero normal: analytic geometric normals at',len(q),'points, max',max(error))

    for mode in ['MASK','BLEND']:
        danger=work/(mode+'.glb'); asset(danger,base='alias',alpha_mode=mode)
        out=work/(mode+'-sentinel.json')
        refuse(binary,['import','--asset',danger,'--out',out],out,code='unsupported_texture')
    # Five valid compressed 512² images exceed the existing shared decoded-pixel
    # budget before inflation, even though their encoded bytes are very small.
    doc,blob=unpack(work/'data-alias.glb'); raw=bytearray(blob)
    for i in range(5):
        raw.extend(bytes((-len(raw))%4)); packed=png(512,512,[(20+i,180,32)]*(512*512))
        doc['bufferViews'].append({'buffer':0,'byteOffset':len(raw),'byteLength':len(packed)})
        doc['images'].append({'mimeType':'image/png','bufferView':len(doc['bufferViews'])-1})
        raw.extend(packed)
    doc['buffers'][0]['byteLength']=len(raw)
    bad=work/'mr-over-pixel-budget.glb';make_glb(bad,doc,raw)
    out=work/'mr-over-budget-sentinel.json'
    refuse(binary,['import','--asset',bad,'--out',out],out,code='texture_budget')
    invalid=copy.deepcopy(alias)
    invalid['objects'][0]['base_color_texture']['alpha_cutoff']=.5
    outside=save(work/'mixed-native.json',invalid)
    dst=work/'mixed-native-sentinel.png'
    refuse(binary,['render','--scene',outside,'--out',dst],dst,code='unsupported_texture')
    unsafe_gpu=copy.deepcopy(low)
    unsafe_gpu['objects'][0]['geometry']['uv'][0]=[129.,0.]
    unsafe_scene=save(work/'unsafe-gpu-mr.json',unsafe_gpu)
    for cmd in ['render','bench']:
        dst=work/'gpu-sentinel.png' if cmd=='render' else None
        argv=[cmd,'--scene',unsafe_scene,'--backend','gpu']
        if dst:argv+=['--out',dst]
        refuse(binary,argv,dst,code='unsupported_texture_backend',no_adapter=True)
    dst=work/'trace-sentinel.png';refuse(binary,['trace','--scene',work/'three-roles-active.json','--out',dst],dst,code='unsupported_texture_backend')
    for fmt in ['obj','stl','ply','usda']:
        dst=work/('preserve.'+fmt)
        refuse(binary,['export','--scene',native,'--out',dst],dst,code='unsupported_texture_backend')
    print('typed alpha-mode, no-adapter GPU, trace and geometry-only export refusals retained sentinels; PNG',sha(imgs_low[0]))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('binary',type=Path)
    p.add_argument('--proof-dir',type=Path);p.add_argument('--expect-refusal',action='store_true');a=p.parse_args()
    if a.proof_dir:
        a.proof_dir.mkdir(parents=True,exist_ok=True);main(a.binary.resolve(),a.proof_dir.resolve(),a.expect_refusal)
    else:
        with tempfile.TemporaryDirectory(prefix='rozz-mr-witness-') as d:main(a.binary.resolve(),Path(d),a.expect_refusal)
