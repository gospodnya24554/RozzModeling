#!/usr/bin/env python3
"""Actual Mesa wgpu OPAQUE LINEAR/REPEAT replay against issued R138 and a scalar oracle."""

import argparse
import base64
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess

from reference_scene_png import decoded_reference_rgb, inspect_png
from verify_linear_base_color import COLORS, FLAG, UVS, pack, png, source, unpack

ISSUED = 'c75df10f5163d442235137ac7f793381a362a37c1ceb9e2b4f6c439ed26c391d'
ISSUED_SOURCE = 'fa9234c5754f3f6a4d893a5d0967515b509274d015ae8472568bfc6ddbaf9cba'
W, H = 225, 99
CAMERA = {'eye':[0,0,5], 'target':[0,0,0], 'fov_y_deg':32}
DIRECT = {'direction':[.12,.18,1], 'color':[1,1,1], 'intensity':1.4}
AMBIENT = {**DIRECT, 'intensity':0}
WRONG = ('nearest','encoded','clamp','premultiplied')
ENV = {k:v for k,v in os.environ.items() if k not in ('DISPLAY','WAYLAND_DISPLAY')}
ENV.update(WGPU_BACKEND='gl', EGL_PLATFORM='surfaceless', LIBGL_ALWAYS_SOFTWARE='1',
           LP_NUM_THREADS='2', MESA_SHADER_CACHE_DISABLE='true')
SENTINEL = b'R139 prior frame\x00\xff\n'


def sha(x):
    return hashlib.sha256(x.read_bytes() if isinstance(x,Path) else x).hexdigest()


def dump(x):
    return (json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()


def write(path,x):
    path.write_bytes(dump(x))
    return path


def call(exe, work, *args, error=None):
    out = subprocess.run([exe,*map(str,args)], cwd=work, env=ENV, stdin=subprocess.DEVNULL,
                         capture_output=True, timeout=30)
    if error is not None:
        assert out.returncode and not out.stdout, (args,out)
        problem = json.loads(out.stderr)['error']
        assert (problem['code'],problem['path']) == error, (args,problem,error)
        return {'error':problem,'wire_sha256':sha(out.stderr)}
    assert out.returncode==0,(args,out.stderr)
    result=json.loads(out.stdout)
    assert result['ok'] is True,result
    return result


def measure(path):
    raw=path.read_bytes()
    info=inspect_png(path,W,H)
    nc=info['channels']
    assert nc in (3,4) and info['nonuniform']
    if nc==4:
        samples=subprocess.run(['ffmpeg','-nostdin','-v','error','-threads','1','-i',str(path),
                                '-frames:v','1','-pix_fmt','rgba','-f','rawvideo','-threads','1','-'],
                               capture_output=True,check=True,timeout=15).stdout
        assert len(samples)==W*H*4 and sha(samples)==info['pixel_sha256']
        assert samples[3::4]==b'\xff'*(W*H)
        rgb=b''.join(samples[i:i+3] for i in range(0,len(samples),4))
    else:
        _,rgb,_=decoded_reference_rgb(raw,W,H)
    return {'png_sha256':sha(raw),'rgb_sha256':sha(rgb)},rgb


def render(exe, work, tag, project, *, backend='gpu', angle=0, strips=False):
    data=write(work/f'{tag}.scene.json',project)
    png_path=work/f'{tag}.png'
    flags=('--shadow-angle',angle) if backend=='gpu' else ()
    if strips:
        flags+=('--gpu-png-strip-readback',)
    r=call(exe,work,'render','--backend',backend,'--scene',data,'--width',W,'--height',H,*flags,'--out',png_path)
    if backend=='gpu':
        assert r['backend']=='wgpu' and r['adapter_is_software'] and 'llvmpipe' in r['adapter'].lower() and '(Gl,' in r['adapter'],r
        assert r['shadow_filter']==('contact_hardening' if angle else 'fixed_pcf')
    info,rgb=measure(png_path)
    if backend=='gpu':
        info.update({k:r[k] for k in ('adapter','adapter_is_software','backend','samples_per_pixel','shadow_filter','renderer_bytes')})
    return info,rgb


def reject(exe,work,stem,project,error,*,route=None):
    path=write(work/f'{stem}.scene.json',project)
    png_path=work/f'{stem}.never.png'
    args=route or ('render','--backend','gpu','--width',W,'--height',H)
    assert not png_path.exists()
    a=call(exe,work,*args,'--scene',path,'--out',png_path,error=error)
    assert not png_path.exists()
    png_path.write_bytes(SENTINEL)
    b=call(exe,work,*args,'--scene',path,'--out',png_path,error=error)
    assert a==b and png_path.read_bytes()==SENTINEL
    png_path.unlink()
    return a


def glb_chart(exe,work):
    meta,payload=source(COLORS)
    origin=work/'real-source.glb'
    origin.write_bytes(pack(meta,payload))
    path=work/'real-native.scene.json'
    summary=call(exe,work,'import','--asset',origin,FLAG,'--out',path)
    assert summary['linear_objects']==9
    p=json.loads(path.read_bytes())
    assert p['images']==[base64.b64encode(png(COLORS)).decode()]
    for i,ob in enumerate(p['objects']):
        b=ob['base_color_texture']
        assert b.get('filter','nearest')==('linear' if i<9 else 'nearest') and b['image']==0 and 'alpha_cutoff' not in b
    p.update(camera=CAMERA,light=DIRECT)
    assert origin.read_bytes()==pack(meta,payload)
    return p


def decode(v):
    s=v/255
    return s/12.92 if s<=.04045 else ((s+.055)/1.055)**2.4


def filtered(uv, linear, wrong=None):
    """Independent sampler: sRGB decode each wrapped tap before LOD-0 interpolation."""
    u,v=uv
    if not linear or wrong=='nearest':
        t=COLORS[(math.floor(2*v)%2)*3+math.floor(3*u)%3]
        return [decode(c) for c in t[:3]]
    x,y=u*3-.5,v*2-.5
    bx,by=math.floor(x),math.floor(y)
    a,b=x-bx,y-by
    weight=((1-a)*(1-b),a*(1-b),(1-a)*b,a*b)
    taps=[]
    for tx,ty in ((bx,by),(bx+1,by),(bx,by+1),(bx+1,by+1)):
        if wrong=='clamp':
            tx,ty=max(0,min(tx,2)),max(0,min(ty,1))
        taps.append(COLORS[(ty%2)*3+(tx%3)])
    if wrong=='encoded':
        return [decode(sum(w*c[k] for w,c in zip(weight,taps))) for k in range(3)]
    return [sum(w*decode(c[k])*(c[3]/255 if wrong=='premultiplied' else 1) for w,c in zip(weight,taps)) for k in range(3)]


def oracle(project, wrong=None):
    ref=copy.deepcopy(project)
    ref.pop('images')
    for ob in ref['objects']:
        binding=ob.pop('base_color_texture')
        uv=ob['geometry']['uv'][0]
        sample=filtered(uv,binding.get('filter')=='linear',wrong)
        material=ob['material']
        material['base_color']=[a*b for a,b in zip(material['base_color'],sample)]
    return ref


def all_nearest(project):
    result=copy.deepcopy(project)
    for ob in result['objects']:
        ob['base_color_texture'].pop('filter',None)
    return result


def at(rgb,x,y):
    p=(y*W+x)*3
    return tuple(rgb[p:p+3])


def centered(ob):
    p=ob['geometry']['positions']
    x=sum(v[0] for v in p)/len(p)
    y=sum(v[1] for v in p)/len(p)
    step=2*5*math.tan(math.radians(CAMERA['fov_y_deg']*.5))/H
    px,py=round(W*.5+x/step-.5),round(H*.5-y/step-.5)
    return [(u,v) for u in range(px-4,px+5) for v in range(py-4,py+5)]


def compare(a,b):
    assert len(a)==len(b)==W*H*3
    dif=[max(abs(a[i+j]-b[i+j]) for j in range(3)) for i in range(0,len(a),3)]
    return {'max_abs_rgb':max(dif),'changed_pixels':sum(d!=0 for d in dif),'pixels_over_2':sum(d>2 for d in dif)}


def local_max(a,b,pts):
    return max(abs(v-w) for x,y in pts for v,w in zip(at(a,x,y),at(b,x,y)))


def normal_mr_chart(p):
    d=all_nearest(p)
    raw=[(196,158,253,0),(81,228,191,255),(210,60,176,35),(106,146,241,190),(154,210,226,240),(68,139,195,32)]
    d['images'].append(base64.b64encode(png(raw)).decode())
    for index in (0,1,3):
        ob=d['objects'][index]
        ob['normal_texture']={'image':1,'scale':.73,
                              'tangents_f32le':base64.b64encode(struct.pack('<4f',1,0,0,1)*4).decode()}
    for index in (2,3):
        ob=d['objects'][index]
        ob['metallic_roughness_texture']={'image':1}
        ob['material']['metallic']=.61
    d['objects'][0]['base_color_texture']['image']=1
    d['objects'][4]['base_color_texture']['alpha_cutoff']=.28
    d['objects'][4]['base_color_texture']['alpha_factor']=1.
    return d


def varied_scene(p):
    q=copy.deepcopy(p)
    d=q['objects'][0]
    d['geometry']['positions']=[[-2.8,-1.23,0],[2.8,-1.23,0],[2.8,1.23,0],[-2.8,1.23,0]]
    d['geometry']['uv']=[[-1.875,-1.3125],[1.75,-.9375],[2.,1.5],[-1.625,1.125]]
    q['objects']=[d]
    q['light']=AMBIENT
    return q


def varied_oracle(p):
    q=copy.deepcopy(p)
    q.pop('images')
    q['objects']=[]
    step=2*5*math.tan(math.radians(CAMERA['fov_y_deg']*.5))/H
    points=[]
    obj=p['objects'][0]
    for py in range(12,H-12,7):
        for px in range(14,W-14,9):
            x=(px+.5-W*.5)*step
            y=(H*.5-py-.5)*step
            xrel,yrel=(x+2.8)/5.6,(y+1.23)/2.46
            if not (.025<xrel<.975 and .025<yrel<.975):
                continue
            uv=(-1.875+3.625*xrel+.25*yrel,-1.3125+.375*xrel+2.4375*yrel)
            col=filtered(uv,True)
            # Three-pixel half-width avoids AA coverage at the sampled midpoint.
            delta=step*1.6
            corners=[[x-delta,y-delta,0],[x+delta,y-delta,0],[x+delta,y+delta,0],[x-delta,y+delta,0]]
            o=copy.deepcopy(obj);o.pop('base_color_texture')
            o['id']=f'oracle-{px}-{py}';o['geometry']['positions']=corners
            o['material']['base_color']=[a*b for a,b in zip(col,o['material']['base_color'])]
            q['objects'].append(o);points.append((px,py))
    assert 170<len(points)<=256,len(points)
    return q,points


def check_roundtrip(exe,work,p):
    path=write(work/'gpu-roundtrip-source.scene.json',p)
    dest=work/'gpu-roundtrip.glb'
    call(exe,work,'export','--scene',path,'--out',dest)
    meta,blob=unpack(dest.read_bytes())
    assert len(meta['images'])==1 and len(meta['textures'])==2 and len(meta['samplers'])==2
    for sp in meta['samplers']:
        assert sp['minFilter']==sp['magFilter'] in (9728,9729) and sp['wrapS']==sp['wrapT']==10497
    view=meta['bufferViews'][meta['images'][0]['bufferView']]
    assert blob[view['byteOffset']:view['byteOffset']+view['byteLength']]==png(COLORS)
    opened=work/'gpu-roundtrip-native.scene.json'
    call(exe,work,'import','--asset',dest,FLAG,'--out',opened)
    raw=json.loads(opened.read_bytes()); raw.update(camera=p['camera'],light=p['light'])
    assert raw['images']==p['images']
    assert [o['base_color_texture'] for o in raw['objects']]==[o['base_color_texture'] for o in p['objects']]
    return raw,sha(dest)


def freeze(exe,work):
    p=glb_chart(exe,work)
    refused=reject(exe,work,'issued-mixed-gpu',p,('unsupported_texture_backend','--backend'))
    assert 'requires the CPU rasterizer' in refused['error']['message']
    n=all_nearest(p); roles=normal_mr_chart(p)
    old={}
    old['nearest-hard']=render(exe,work,'issued-nearest-hard',n)[0]
    old['nearest-soft']=render(exe,work,'issued-nearest-soft',n,angle=1)[0]
    old['legacy-roles-hard']=render(exe,work,'issued-legacy-roles-hard',roles)[0]
    old['legacy-roles-soft']=render(exe,work,'issued-legacy-roles-soft',roles,angle=1)[0]
    old['scalar-gpu']=render(exe,work,'issued-scalar-gpu',oracle(p))[0]
    old['mixed-cpu']=render(exe,work,'issued-mixed-cpu',p,backend='cpu')[0]
    cpu,base=render(exe,work,'issued-scalar-cpu',oracle(p),backend='cpu')
    actual=measure(work/'issued-mixed-cpu.png')[1]
    assert actual==base
    return {'issued_elf_sha256':ISSUED,'issued_source_sha256':ISSUED_SOURCE,'actual_gpu_red':refused,
            'exact_legacy_outputs':old,'independent_cpu_scalar':cpu,
            'fixture_inventory':{f.name:sha(f) for f in sorted(work.iterdir())}}


def verify(exe,work,red,headless):
    p=json.loads((work/'issued-mixed-cpu.scene.json').read_bytes())
    n=all_nearest(p); roles=normal_mr_chart(p)
    old=red['exact_legacy_outputs']
    for tag,q,angle in [('nearest-hard',n,0),('nearest-soft',n,1),('legacy-roles-hard',roles,0),('legacy-roles-soft',roles,1),
                        ('scalar-gpu',oracle(p),0),('mixed-cpu',p,0)]:
        got,_=render(exe,work,'actual-'+tag,q,backend='cpu' if tag=='mixed-cpu' else 'gpu',angle=angle)
        assert got==old[tag],(tag,got,old[tag])
    actual={}
    for angle,tag in [(0,'hard'),(1,'soft')]:
        info,img=render(exe,work,'linear-'+tag,p,angle=angle)
        l,scalar=render(exe,work,'scalar-'+tag,oracle(p),angle=angle)
        stats=compare(img,scalar)
        assert info['adapter']==l['adapter']==old['nearest-'+tag]['adapter']
        assert stats['max_abs_rgb']<=2,stats
        assert info['renderer_bytes']==old['nearest-'+tag]['renderer_bytes'],(info,old['nearest-'+tag])
        old_near=measure(work/f'issued-nearest-{tag}.png')[1]
        near_points=centered(p['objects'][-1]); linear_points=centered(p['objects'][1])
        assert local_max(img,old_near,near_points)==0
        assert local_max(img,old_near,linear_points)>=12
        both=copy.deepcopy(roles)
        for i in (5,6,7,8): both['objects'][i]['base_color_texture']['filter']='linear'
        mixed,brgb=render(exe,work,'mixed-roles-'+tag,both,angle=angle)
        roles_old=measure(work/f'issued-legacy-roles-{tag}.png')[1]
        assert mixed['renderer_bytes']==old['legacy-roles-'+tag]['renderer_bytes']
        assert all(local_max(brgb,roles_old,centered(roles['objects'][i]))==0 for i in (0,1,2,3,4,9))
        assert sum(local_max(brgb,roles_old,centered(both['objects'][i]))>5 for i in (5,6,7,8))>=2
        actual[tag]={'real':info,'same_adapter_oracle':l,**stats,'shared_png_nearest_region_byte_exact':True,
                     'other_material_roles_in_mixed_frame_byte_exact':True}
        if not angle:
            for k in WRONG:
                _,wrong=render(exe,work,'wrong-'+k,oracle(p,k))
                delta=compare(img,wrong)
                assert delta['max_abs_rgb']>=12 and delta['pixels_over_2']>=40,(k,delta)
                actual.setdefault('wrong_alternatives',{})[k]=delta
    v=varied_scene(p); ov,pts=varied_oracle(v)
    gv,va=render(exe,work,'varying-linear',v)
    go,vb=render(exe,work,'varying-independent-scalar',ov)
    mx=local_max(va,vb,pts)
    assert mx<=3,(mx,next(((x,y,at(va,x,y),at(vb,x,y)) for x,y in pts if max(abs(a-b) for a,b in zip(at(va,x,y),at(vb,x,y)))>3),None))
    assert len({at(va,x,y) for x,y in pts})>60
    inv=copy.deepcopy(p)
    inv['images']=[base64.b64encode(png([(*rgb,255-alpha) for *rgb,alpha in COLORS])).decode()]
    for ob in inv['objects']:
        ob['base_color_texture']['alpha_factor']=0.99
    a,inv_rgb=render(exe,work,'linear-alpha-inverted',inv)
    assert a['png_sha256']==actual['hard']['real']['png_sha256']
    strip,strip_rgb=render(exe,work,'linear-strip',p,strips=True)
    assert strip['rgb_sha256']==actual['hard']['real']['rgb_sha256'] and strip_rgb==measure(work/'linear-hard.png')[1]
    q,gsha=check_roundtrip(exe,work,p)
    rot,rot_rgb=render(exe,work,'linear-roundtrip',q)
    assert rot['png_sha256']==actual['hard']['real']['png_sha256'] and inv_rgb==rot_rgb
    guarded={}
    for label,mut,problem in [
        ('gpu-uv-bound',lambda z:z['objects'][0]['geometry']['uv'].__setitem__(0,[129,0]),('unsupported_texture_backend','--backend')),
        ('linear-mask',lambda z:z['objects'][0]['base_color_texture'].update(alpha_cutoff=.5),('unsupported_texture','objects[0]')),
        ('linear-double-sided',lambda z:z['objects'][0].update(double_sided=True),('unsupported_texture','objects[0]')),
        ('linear-mr',lambda z:z['objects'][0].update(metallic_roughness_texture={'image':0}),('unsupported_texture','objects[0]')),
        ('linear-normal',lambda z:z['objects'][0].update(normal_texture={'image':0,'scale':1,'tangents_f32le':base64.b64encode(struct.pack('<4f',1,0,0,1)*4).decode()}),('unsupported_texture','objects[0]')),
    ]:
        bad=copy.deepcopy(p);mut(bad);guarded[label]=reject(exe,work,label,bad,problem)
    guarded['default-trace']=reject(exe,work,'default-trace',p,('unsupported_texture_backend','geometry'),route=('trace','--width',W,'--height',H))
    if headless:
        guarded['headless-textured']=reject(headless,work,'headless-textured',p,('unsupported_texture_backend','--backend'))
        guarded['headless-scalar']=reject(headless,work,'headless-scalar',oracle(p),('gpu_disabled','--backend'))
    assert all(sha(work/k)==v for k,v in red['fixture_inventory'].items())
    return {'actual':actual,'varying':{'points':len(pts),'max_abs_rgb':mx,'actual':gv,'same_adapter_scalar':go},
            'same_native_glb_roundtrip_png':rot,'glb_sha256':gsha,'alpha_ignored_exact':a,'strip_rgb_exact':strip,
            'legacy_nearest_normal_mr_mask_cpu_exact':True,'typed_refusals':guarded}


def main():
    if not __debug__:
        raise SystemExit('verification requires assertions, omit -O')
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('issued','issued-source','work'):
        p.add_argument('--'+k,type=Path,required=True)
    for k in ('candidate','frozen','headless'):
        p.add_argument('--'+k,type=Path)
        p.add_argument('--'+k+'-sha256')
    a=p.parse_args()
    issued=a.issued.resolve();work=a.work.resolve()
    assert sha(issued)==ISSUED and sha(a.issued_source)==ISSUED_SOURCE
    if a.candidate:
        assert sha(a.candidate)==a.candidate_sha256 and a.candidate_sha256!=ISSUED and sha(a.frozen)==a.frozen_sha256
    if a.headless:
        assert sha(a.headless)==a.headless_sha256 and a.headless_sha256 not in (ISSUED,a.candidate_sha256)
    work.mkdir()
    red=freeze(issued,work)
    f=write(work/'R139-gpu-linear-RED.json',red)
    print(sha(f),f,flush=True)
    if a.candidate:
        assert f.read_bytes()==a.frozen.read_bytes()
        report=verify(a.candidate.resolve(),work,red,a.headless.resolve() if a.headless else None)
        assert sha(a.candidate)==a.candidate_sha256 and sha(issued)==ISSUED
        if a.headless:
            assert sha(a.headless)==a.headless_sha256
        actual=write(work/'R139-gpu-linear-candidate.json',{'candidate_sha256':a.candidate_sha256,
                      'frozen_red_sha256':a.frozen_sha256,'headless_sha256':a.headless_sha256,**report})
        print(sha(actual),actual)


if __name__=='__main__':
    main()
