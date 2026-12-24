#!/usr/bin/env python3
"""Native GL authored-normal readback; reference geometry never samples a normal map."""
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

from verify_authored_normal_fixture import FOV, LIGHT, NORMAL, RES, ZCAM, glb, probe_positions, rgb, rozz

CAM = {'eye':[0,0,ZCAM],'target':[0,0,0],'fov_y_deg':FOV}
CLIPPED = {'eye':[.25,0,.24],'target':[-1.4,0,-.5],'fov_y_deg':70.}
SUN = {'direction':LIGHT,'color':[1,1,1],'intensity':1.3}

def encode(x):
    return base64.b64encode(x).decode()

def png(w,h,pixels,rgba=False):
    def chunk(key,b):
        return struct.pack('>I',len(b))+key+b+struct.pack('>I',zlib.crc32(key+b))
    pitch=w*(4 if rgba else 3)
    raw=b''.join(b'\0'+pixels[y*pitch:(y+1)*pitch] for y in range(h))
    return b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,6 if rgba else 2,0,0,0))+chunk(b'sRGB',b'\0')+chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b'')

def norm(v):
    d=math.sqrt(sum(x*x for x in v))
    return [x/d for x in v]

def signed_byte(c,gamma):
    x=c/255.
    if gamma:
        x=x/12.92 if x<=.04045 else ((x+.055)/1.055)**2.4
    return 2*x-1

def authored_reference(source,mirror,scale,wrong=None):
    """Bake per-texel geometric normals; independent of the importer or shader basis code."""
    d=copy.deepcopy(source); o=d['objects'][0]; o.pop('normal_texture')
    geo={'kind':'mesh','positions':[],'normals':[],'indices':[],'uv':[]}
    for panel in (0,1):
        for v in (0,1):
            for u in (0,1):
                offset=3*(v*2+u)
                x,y,z=(signed_byte(c,wrong=='gamma') for c in NORMAL[offset:offset+3])
                sign=1 if panel or wrong=='hand' else -1
                normal=norm([(-x if mirror else x)*scale,y*sign*scale,z]) if scale else [0.,0.,1.]
                corners=[(u/2,v/2),((u+1)/2,v/2),((u+1)/2,(v+1)/2),(u/2,(v+1)/2)]
                if (panel==0)!=mirror:
                    corners.reverse()
                i=len(geo['positions'])
                for a,b in corners:
                    X=panel-1+a; Y=(2*b-1) if panel else (1-2*b)
                    geo['positions'].append([-2*X,.75*Y,0.] if mirror else [X,Y,0.])
                    geo['normals'].append(normal)
                    geo['uv'].append([a,b])
                geo['indices'].extend(i+j for j in (0,1,2,0,2,3))
    o['geometry']=geo
    return d

def import_authored(binary,work,mirror=False):
    stem='mirrored' if mirror else 'source'
    p=work/(stem+'.glb')
    p.write_bytes(glb('candidate',mirror=mirror))
    native=work/(stem+'.json')
    rozz(binary,['import','--asset',p,'--out',native],True)
    d=json.loads(native.read_text()); d['camera']=CAM; d['light']=SUN
    t=d['objects'][0]['normal_texture']['tangents_f32le']
    assert struct.unpack_from('<ffff',base64.b64decode(t),0)==((-1.,0.,0.,1.) if mirror else (1.,0.,0.,-1.))
    return d

def write_json(work,name,d):
    p=work/(name+'.json'); p.write_text(json.dumps(d,separators=(',',':')))
    return p

def render(binary,work,name,d,angle):
    p=write_json(work,name,d); out=work/(name+'.png')
    report=rozz(binary,['render','--scene',p,'--backend','gpu','--width',RES,'--height',RES,
                        '--shadow-angle',angle,'--out',out],True)
    assert (report['adapter_is_software'] and 'llvmpipe' in report['adapter'].lower()
            and '(Gl,' in report['adapter'] and report['samples_per_pixel']==4),report
    assert report['shadow_filter']==('contact_hardening' if angle else 'fixed_pcf'),report
    return rgb('ffmpeg',out,RES*RES*3)

def refuse(binary,work,name,d,needle):
    p=write_json(work,name,d); out=work/(name+'.png'); out.write_bytes(b'prior GPU frame')
    env={**os.environ,'WGPU_BACKEND':'dx12','EGL_PLATFORM':'invalid-oracle-no-gl'}
    run=subprocess.run([str(binary),'render','--scene',str(p),'--backend','gpu','--out',str(out)],
                       env=env,capture_output=True,timeout=12)
    assert run.returncode and not run.stdout,(name,run)
    result=json.loads(run.stderr)
    assert result['error']['code']=='unsupported_texture_backend',result
    assert needle in result['error']['message'].lower(),result
    assert out.read_bytes()==b'prior GPU frame'
    return result['error']['message']

def clipped_points(mirror):
    eye,target=CLIPPED['eye'],CLIPPED['target']
    forward=norm([b-a for a,b in zip(eye,target)]); right=[-forward[2],0,forward[0]]
    extent=2 if mirror else 1
    endpoints=[(x-eye[0])*forward[0]-eye[2]*forward[2] for x in [-extent,extent]]
    assert min(endpoints)<.02<max(endpoints),endpoints
    focal=.5*RES/math.tan(math.radians(CLIPPED['fov_y_deg'])/2)
    probes=[]
    for py in range(7,RES-7,4):
        for px in range(7,RES-7,4):
            rx=(px+.5-RES/2)/focal; ry=(RES/2-py-.5)/focal
            rz=forward[2]+right[2]*rx
            if rz>=0: continue
            depth=-eye[2]/rz
            X=eye[0]+depth*(forward[0]+right[0]*rx); Y=depth*ry
            x=-X/2 if mirror else X; y=Y/.75 if mirror else Y
            if not (depth>.04 and abs(x)<.97 and abs(y)<.94): continue
            u=x+1 if x<0 else x; v=(1-y)/2 if x<0 else (1+y)/2
            if min(u,1-u,abs(u-.5),v,1-v,abs(v-.5))>=.075:
                probes.append((px,py))
    assert len(probes)==(44 if mirror else 28),(mirror,probes)
    return probes

def differences(a,b,places):
    return [max(abs(a[i+ch]-b[i+ch]) for ch in range(3))
            for x,y in places for i in [3*(y*RES+x)]]

def rig(source):
    o=copy.deepcopy(source['objects'][0])
    o['normal_texture']['scale']=.625
    # One exact RGBA PNG occupies both texture roles; alpha is deliberately not opacity.
    rgba=b''.join(NORMAL[i:i+3]+bytes([i*7]) for i in range(0,12,3))
    img=encode(png(2,2,rgba,True)); o['base_color_texture']['image']=0; o['normal_texture']['image']=0
    return {**source,'images':[img],'objects':[o]}

def invalid_budget(source):
    d=copy.deepcopy(source); d['images']=[]; d['objects']=[]
    for i in range(4):
        d['images'].append(encode(png(1024,256,bytes([30+i,180,220])*(1024*256))))
        o=copy.deepcopy(source['objects'][0]); o['id']='chart'+str(i)
        o['base_color_texture']['image']=i; o['normal_texture']['image']=i
        d['objects'].append(o)
    return d

def tilted_pair(source,tx,ty,sign):
    """One planar patch whose center is the same real world point in both cases.

    In the explicit reference, tilt its positions as well as its normals.
    Otherwise the legacy soft pass sees an inclined receiver plane on flat
    cast geometry and incorrectly detects a blocker. This proves shading
    independently of our unchanged base-plane bias.
    """
    candidate=copy.deepcopy(source)
    candidate['light']={**SUN,'direction':[0,0,1]}
    o=candidate['objects'][0]
    o['normal_texture']['tangents_f32le']=encode(struct.pack('<4f',1,0,0,sign)*4)
    uv=[(tx+.5)/2,(ty+.5)/2]
    xy=[(-1,-1),(1,-1),(1,1),(-1,1)]
    o['geometry']={'kind':'mesh','positions':[[x,y,0.] for x,y in xy],
                   'normals':[[0,0,1]]*4,'indices':[0,1,2,0,2,3],'uv':[uv]*4}
    ref=copy.deepcopy(candidate); other=ref['objects'][0]
    other.pop('normal_texture')
    i=3*(2*ty+tx)
    x,y,z=(signed_byte(c,False) for c in NORMAL[i:i+3])
    n=norm([x,sign*y,z]); t=norm([n[2],0.,-n[0]])
    b=[n[1]*t[2]-n[2]*t[1],n[2]*t[0]-n[0]*t[2],n[0]*t[1]-n[1]*t[0]]
    other['geometry']['positions']=[[a*c+d*e for c,e in zip(t,b)] for a,d in xy]
    other['geometry']['normals']=[n]*4
    return candidate,ref

def main(binary,work,baseline):
    source=import_authored(binary,work)
    if baseline:
        msg=refuse(binary,work,'baseline-valid-normal',source,'normal maps')
        print('R34 RED: valid authored OPAQUE GPU normal rejected before adapter or overwrite:',msg)
        return
    places=[(x,y) for _,_,_,x,y in probe_positions()]
    ambient=copy.deepcopy(source); ambient['light']={**SUN,'intensity':0.}
    first=render(binary,work,'ambient-authored',ambient,0)
    expected=render(binary,work,'ambient-analytic',authored_reference(ambient,False,1),0)
    error=differences(first,expected,places)
    assert max(error)<=1,error
    for wrong in ('hand','gamma'):
        control=render(binary,work,'ambient-wrong-'+wrong,authored_reference(ambient,False,1,wrong),0)
        delta=differences(first,control,places)
        assert max(delta)>=10 and sum(v>=5 for v in delta)>=2,(wrong,delta)
    print('ambient chart: all 8 raw normal probes match concrete controls, max',max(error))

    # All tilted points look at the identical world center/texel, away
    # from UV edges, geometry borders and any receiver overlap.
    center=[((RES-1)//2,(RES-1)//2)]
    for angle in (0,4):
        neutral=copy.deepcopy(source); neutral['objects'][0]['normal_texture']['scale']=0.
        flat=copy.deepcopy(source); flat['objects'][0].pop('normal_texture')
        assert render(binary,work,f'neutral-{angle}',neutral,angle)==render(binary,work,f'flat-{angle}',flat,angle)
        deltas=[]
        for u,v in ((0,0),(1,0),(0,1),(1,1)):
            for sign in (-1,1):
                name=f'tilted-{angle}-{u}-{v}-{sign}'
                candidate,ref=tilted_pair(source,u,v,sign)
                a=render(binary,work,name,candidate,angle)
                b=render(binary,work,name+'-ref',ref,angle)
                delta=differences(a,b,center)[0]
                assert delta<=1,(angle,u,v,sign,delta)
                deltas.append(delta)
        print(f'fixed/contact {angle}°: 8 directly lit center rays agree with physically tilted references, max {max(deltas)}; zero scale same full image')

    for name,candidate,s,mirror in [('alias-rgba',rig(source),.625,False),
                                   ('normal-only',copy.deepcopy(source),2.,False),
                                   ('clipped-normal',copy.deepcopy(source),1.,False),
                                   ('clipped-mirrored',import_authored(binary,work,True),1.,True)]:
        candidate['light']={**SUN,'intensity':0.}
        candidate['objects'][0]['normal_texture']['scale']=s
        if name=='normal-only':
            candidate['objects'][0].pop('base_color_texture')
        if name.startswith('clipped'):
            candidate['camera']=CLIPPED
        loc=clipped_points(mirror) if name.startswith('clipped') else places
        a=render(binary,work,name,candidate,0)
        b=render(binary,work,name+'-analytic',authored_reference(candidate,mirror,s),0)
        delta=differences(a,b,loc); assert max(delta)<=1,(name,delta)
        print(name,len(loc),'analytic ambient probes',max(delta))
    huge_uv=copy.deepcopy(source); huge_uv['objects'][0]['geometry']['uv'][0]=[129.,0.]
    refuse(binary,work,'normal-unsafe-uv',huge_uv,'uv0')
    refuse(binary,work,'distinct-role-gpu-budget',invalid_budget(source),'budget')
    bench=rozz(binary,['bench','--scene',write_json(work,'normal-bench',source),
                       '--backend','gpu','--width','32','--height','32','--warmup','0','--frames','1'],True)
    assert (bench['backend'],bench['adapter_is_software'],bench['samples_per_pixel'],bench['frames'])==('wgpu',True,1,1),bench
    print('UV and joint role allocation budget refused without writing, 1× synchronized draw completed without throughput claim')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('binary',type=Path)
    p.add_argument('--proof-dir',type=Path); p.add_argument('--expect-refusal',action='store_true')
    args=p.parse_args()
    if args.proof_dir:
        args.proof_dir.mkdir(parents=True,exist_ok=True)
        main(args.binary.resolve(),args.proof_dir.resolve(),args.expect_refusal)
    else:
        with tempfile.TemporaryDirectory(prefix='rozz-gpu-normal-oracle-') as tmp:
            main(args.binary.resolve(),Path(tmp),args.expect_refusal)
