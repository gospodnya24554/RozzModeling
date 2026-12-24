#!/usr/bin/env python3
"""Static OPAQUE GPU G/B map versus independently tessellated scalar references."""
import argparse
import base64
import copy
import math
from pathlib import Path
import struct
import tempfile

import verify_metallic_roughness as m

def render(binary,work,tag,d,angle=0):
    p=m.save(work/(tag+'.json'),d); out=work/(tag+'.png')
    r=m.rozz(binary,['render','--scene',p,'--backend','gpu','--shadow-angle',angle,
                    '--width',m.R,'--height',m.R,'--out',out],True)
    assert r['backend']=='wgpu' and r['adapter_is_software'] and 'llvmpipe' in r['adapter'].lower() and '(Gl,' in r['adapter'],r
    assert r['samples_per_pixel']==4 and r['shadow_filter']==('contact_hardening' if angle else 'fixed_pcf'),r
    return m.rgb('ffmpeg',out,3*m.R*m.R)

def opaque(d,rough,metal,base=None):
    d=copy.deepcopy(d); o=d['objects'][0]
    o.pop('metallic_roughness_texture',None); o.pop('normal_texture',None);o.pop('base_color_texture',None)
    d.pop('images',None)
    o['material']['roughness']=rough; o['material']['metallic']=metal
    if base is not None:o['material']['base_color']=base
    return d

def floor_case(binary,work,seed,angle):
    chart=copy.deepcopy(seed); obj=chart['objects'][0]
    obj.pop('base_color_texture',None);obj['metallic_roughness_texture']['image']=0
    obj['material'].update(base_color=[.31,.24,.19],roughness=.02,metallic=.73)
    # Keep the centered ray strictly inside one lit primitive. A quad's
    # diagonal splits MSAA centroid samples and blurs this very narrow lobe.
    obj['geometry']={'kind':'mesh','positions':[[-1,-1,0],[1,-1,0],[0,1,0]],
                     'normals':[[0,0,1]]*3,'indices':[0,1,2],'uv':[[.5,.5]]*3}
    chart['light']={'direction':[0,0,1],'color':[1,1,1],'intensity':.0002}
    def tex(d,g):d['images']=[base64.b64encode(m.png(1,1,[(137,g,0,0)])).decode()]
    tex(chart,255)
    below=render(binary,work,f'floor-below-{angle}',chart,angle)
    floor=render(binary,work,f'floor-scalar-{angle}',opaque(chart,.04,0.),angle)
    assert below==floor,('GPU floor must inhibit subfloor roughness',angle)
    near=copy.deepcopy(chart); near['objects'][0]['material']['roughness']=.50; tex(near,16)
    assert render(binary,work,f'floor-sampled-{angle}',near,angle)==floor
    wide=copy.deepcopy(chart);wide['objects'][0]['material']['roughness']=.50; tex(wide,33)
    actual=render(binary,work,f'floor-above-{angle}',wide,angle)
    expected=render(binary,work,f'floor-above-ref-{angle}',opaque(wide,.50*33/255,0.),angle)
    i=3*(m.R*m.R//2); a=tuple(actual[i:i+3]); b=tuple(floor[i:i+3])
    assert max(m.deltas(actual,expected,[(m.R//2,m.R//2)]))<=1,(a,expected[i:i+3])
    assert max(b)<230 and min(a)>20 and max(abs(x-y) for x,y in zip(a,b))>=12,(b,a)
    print('GPU own floor 0.045 after G: below',b,'faint above-floor highlight',a,'at',angle)

def triple_alias(binary,work,src):
    chart=copy.deepcopy(src); chart['light']={**m.LIGHT,'intensity':0.}
    pixel=(187,104,249,0)
    encoded=m.png(1,1,[pixel]);chart['images']=[base64.b64encode(encoded).decode()]
    o=chart['objects'][0]
    o['base_color_texture']['image']=0; o['metallic_roughness_texture']['image']=0
    o['normal_texture']={'image':0,'scale':.65,'tangents_f32le':base64.b64encode(struct.pack('<4f',1,0,0,1)*4).decode()}
    reference=opaque(chart,m.RF*pixel[1]/255,m.MF*pixel[2]/255,[a*m.srgb(v) for a,v in zip(m.BASE,pixel)])
    vec=[(2*v/255-1)*(.65 if i<2 else 1.) for i,v in enumerate(pixel[:3])]
    mag=math.sqrt(sum(v*v for v in vec)); n=[v/mag for v in vec]
    reference['objects'][0]['geometry']['normals']=[n]*4
    actual=render(binary,work,'all-three-alias',chart)
    oracle=render(binary,work,'all-three-analytic',reference)
    q=m.marks(m.CAM,False,'alias')
    errors=m.deltas(actual,oracle,q)
    assert max(errors)<=1,errors
    flat=copy.deepcopy(reference);flat['objects'][0]['geometry']['normals']=[[0,0,1]]*4
    assert max(m.deltas(actual,render(binary,work,'all-three-flat',flat),q))>=7
    print('same exact PNG in base, normal and MR roles;',len(q),'analytic ambient samples, max',max(errors))

def main(binary,work,red):
    p=work/'native-valid.glb'; original=m.asset(p,base='alias'); chart=m.source(binary,p)
    native=m.save(work/'valid-mr.json',chart)
    dst=work/'preserve.png'
    if red:
        e=m.refuse(binary,['render','--scene',native,'--backend','gpu','--out',dst],dst,
                   needle='metallic',code='unsupported_texture_backend',no_adapter=True)
        print('R46 RED: suitable static OPAQUE MR still refused by GPU before overwriting:',e)
        return
    for angle in (0,4):
        real=render(binary,work,f'raw-data-{angle}',chart,angle)
        ref=render(binary,work,f'scalar-tiles-{angle}',m.analytic('alias',False,m.RF,m.CAM),angle)
        q=m.marks(m.CAM,False,'alias'); error=m.deltas(real,ref,q)
        assert max(error)<=1,(angle,error)
        for wrong in ('swap','gamma-data','linear-color'):
            bad=render(binary,work,f'wrong-{wrong}-{angle}',m.analytic('alias',False,m.RF,m.CAM,wrong),angle)
            d=m.deltas(real,bad,q); assert max(d)>=8 and sum(v>=4 for v in d)>=3,(angle,wrong,d)
        print(angle,len(q),'raw/alias samples against scalar GL tiles, max',max(error))
        neutral=copy.deepcopy(chart); neutral['objects'][0].pop('base_color_texture')
        neutral['images']=[base64.b64encode(m.png(1,1,[(71,255,255,0)])).decode()]
        assert render(binary,work,f'neutral-{angle}',neutral,angle)==render(binary,work,f'neutral-ref-{angle}',opaque(neutral,m.RF,m.MF),angle)
        floor_case(binary,work,chart,angle)
    p=work/'reflected-clipped.glb';m.asset(p,mirror=True,base='other')
    clipped=m.source(binary,p,m.CLIP); q=m.marks(m.CLIP,True,'other')
    assert len(q)==24
    a=render(binary,work,'clipped',clipped,4)
    b=render(binary,work,'clipped-ref',m.analytic('other',True,m.RF,m.CLIP),4)
    error=m.deltas(a,b,q);assert max(error)<=1,error
    print('nonuniform reflected clip with separate texture footprints:',len(q),'samples max',max(error))
    triple_alias(binary,work,chart)
    assert base64.b64decode(chart['images'][0])==original[0]
    no_uv=copy.deepcopy(chart)
    no_uv['objects'][0].pop('base_color_texture')
    no_uv['objects'][0]['geometry']['uv'][0]=[129.,0.]
    p=m.save(work/'mr-uv-outside-gpu.json',no_uv)
    m.refuse(binary,['render','--scene',p,'--backend','gpu','--out',dst],dst,needle='uv0',
             code='unsupported_texture_backend',no_adapter=True)
    broad=copy.deepcopy(chart); broad['images']=[]; broad['objects']=[]
    for i in range(3):
        png=m.png(512,512,[(71+i,200,212)]*(512*512))
        broad['images'].append(base64.b64encode(png).decode())
        o=copy.deepcopy(chart['objects'][0]);o['id']=f'layer{i}'
        o['base_color_texture']['image']=o['metallic_roughness_texture']['image']=i
        broad['objects'].append(o)
    fits=copy.deepcopy(broad);fits['objects'].pop();fits['images'].pop()
    render(binary,work,'exact-four-mib-authored-formats',fits)
    p=m.save(work/'two-formats-over-budget.json',broad)
    m.refuse(binary,['render','--scene',p,'--backend','gpu','--out',dst],dst,needle='budget',
             code='unsupported_texture_backend',no_adapter=True)
    bench=m.rozz(binary,['bench','--scene',native,'--backend','gpu','--width','32','--height','32','--warmup','0','--frames','1'],True)
    assert (bench['backend'],bench['adapter_is_software'],bench['samples_per_pixel'],bench['frames'])==('wgpu',True,1,1),bench
    print('combined 4 MiB exact boundary, typed no-device budget/UV refusals, synchronized 1× draw only; no throughput claim')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('binary',type=Path);p.add_argument('--proof-dir',type=Path);p.add_argument('--expect-refusal',action='store_true')
    a=p.parse_args()
    if a.proof_dir:
        a.proof_dir.mkdir(parents=True,exist_ok=True)
        main(a.binary.resolve(),a.proof_dir.resolve(),a.expect_refusal)
    else:
        with tempfile.TemporaryDirectory(prefix='rozz-native-mr-oracle-') as td:main(a.binary.resolve(),Path(td),a.expect_refusal)
