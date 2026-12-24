#!/usr/bin/env python3
"""CPU MASK + authored normals: geometry holes and independent baked directions."""
import argparse
import base64
import copy
import json
import math
from pathlib import Path
import struct
import tempfile
import zlib

from verify_authored_normal_fixture import COLOR, NORMAL, glb, rgb, rozz, sha, srgb_byte, normalized
from verify_normal_map import image, make_glb, tangent_values, unpack
from verify_metallic_roughness import png, refuse

ALPHA=(255,254,0,128)
CAM={'eye':[0,0,6],'target':[0,0,0],'fov_y_deg':48}
CLIP={'eye':[.25,0,.24],'target':[-1.4,0,-.5],'fov_y_deg':70}
SUN={'direction':[2.5,0,1],'color':[1,1,1],'intensity':4.}
AMBIENT={**SUN,'intensity':0.}
SCALE=.65

def write(p,d):
    p.write_text(json.dumps(d,separators=(',',':'))); return p

def asset(p, factor=.5, cutoff=.5, mirror=False, alias=False, opposite_alpha=False, scale=SCALE):
    blob=glb('candidate',scale=scale,mirror=mirror)
    jlen,=struct.unpack_from('<I',blob,12)
    d=json.loads(blob[20:20+jlen]); payload=bytearray(blob[28+jlen:])
    def add_texels(texels):
        payload.extend(bytes((-len(payload))%4))
        data=png(2,2,texels)
        d['bufferViews'].append({'buffer':0,'byteOffset':len(payload),'byteLength':len(data)})
        payload.extend(data)
        return {'bufferView':len(d['bufferViews'])-1,'mimeType':'image/png'},data
    def rgba(raw,a):
        return [tuple(raw[i*3:i*3+3])+(x,) for i,x in enumerate(a)]
    a,original=add_texels(rgba(NORMAL if alias else COLOR,ALPHA))
    q,raw=add_texels(rgba(NORMAL,[255-x if opposite_alpha else x for x in ALPHA])) if not alias else (a,original)
    d['images']=[a] if alias else [a,q]
    d['textures']=[{'source':i,'sampler':0} for i in range(len(d['images']))]
    mat=d['materials'][0]; mat['alphaMode']='MASK'
    if cutoff is not None:mat['alphaCutoff']=cutoff
    mat['normalTexture']['index']=0 if alias else 1
    mat['pbrMetallicRoughness']['baseColorFactor']=[1.,1.,1.,factor]
    d['buffers'][0]['byteLength']=len(payload)
    make_glb(p,d,payload)
    return original,raw

def rect(name,corners,n,color):
    return {'id':name,'position':[0,0,0],
            'geometry':{'kind':'mesh','positions':corners,'normals':[n]*4,'indices':[0,1,2,0,2,3]},
            'material':{'base_color':color,'roughness':.64,'metallic':0}}

def receiver(extent=4.):
    w=extent;h=2.5 if w==4 else w
    return rect('receiver',[[-w,-h,-.8],[w,-h,-.8],[w,h,-.8],[-w,h,-.8]],[0,0,1],[.23,.24,.26])

def shade_dir(i,panel,scaled,mirror,wrong=None):
    v=NORMAL[3*i:3*i+3]
    raw=[2*(srgb_byte(b) if wrong=='gamma' else b/255)-1 for b in v]
    w=1 if panel or wrong=='hand' else -1
    if not scaled:return [0,0,1]
    return normalized([(-1 if mirror else 1)*raw[0]*scaled, w*raw[1]*scaled,raw[2]])

def tiles(factor,cutoff,cam,light,alias=False,mirror=False,shaded=SCALE,rear=None,wrong=None):
    objects=[] if rear is None else [rear]
    base=NORMAL if alias else COLOR
    for panel in (0,1):
        for i,a in enumerate(ALPHA):
            if a/255*factor<cutoff:continue
            u=i%2;v=i//2
            q=[(u/2,v/2),((u+1)/2,v/2),((u+1)/2,(v+1)/2),(u/2,(v+1)/2)]
            if (panel==0)!=mirror:q.reverse()
            p=[]
            for x,y in q:
                X=panel-1+x;Y=(2*y-1) if panel else (1-2*y)
                p.append([-2*X,.75*Y,0.] if mirror else [X,Y,0.])
            color=[srgb_byte(x) for x in base[3*i:3*i+3]]
            objects.append(rect(f'tile-{panel}-{i}',p,shade_dir(i,panel,shaded,mirror,wrong),color))
    return {'version':1,'objects':objects,'camera':cam,'light':light}

def load(binary,p,name=None):
    native=p.with_suffix('.json') if name is None else p.with_name(name+'.json')
    rozz(binary,['import','--asset',p,'--out',native],True)
    return json.loads(native.read_text())

def scene(native,cam,light,rear,reverse=False):
    n=copy.deepcopy(native);n['camera']=cam;n['light']=light
    if rear:n['objects']=[rear]+n['objects'] if reverse else n['objects']+[rear]
    return n

def capture(binary,work,tag,d,res):
    p=write(work/(tag+'.json'),d);out=work/(tag+'.png')
    rozz(binary,['render','--scene',p,'--width',res,'--height',res,'--out',out],True)
    return rgb('ffmpeg',out,res*res*3)

def probe(buf,res,x,y):
    i=3*(res*y+x)
    return tuple(buf[i:i+3])

def diff(a,b,res,pixels):
    return [max(abs(i-j) for i,j in zip(probe(a,res,x,y),probe(b,res,x,y))) for x,y in pixels]

def regular_probes(res=161):
    p=[]
    for shadow in (False,True):
        z=-.8 if shadow else 0
        f=.5*res/((6-z)*math.tan(math.radians(24)))
        for panel in (0,1):
            for u in (.25,.75):
                for v in (.25,.75):
                    x=panel-1+u-(2 if shadow else 0)
                    y=(2*v-1) if panel else (1-2*v)
                    p.append((round((res-1)/2+x*f),round((res-1)/2-y*f)))
    return p

def clipped(mirror):
    e=CLIP['eye']; t=CLIP['target']; F=normalized([b-a for a,b in zip(e,t)])
    radius=math.tan(math.radians(35));rr=[-F[2],0,F[0]]
    extent=2 if mirror else 1
    bounds=[(x-e[0])*F[0]-e[2]*F[2] for x in [-extent,extent]]
    assert min(bounds)<.02<max(bounds)
    result=[]
    for py in range(7,58,4):
        for px in range(7,58,4):
            x=(px+.5-32.5)/32.5*radius;y=(32.5-py-.5)/32.5*radius
            rz=F[2]+rr[2]*x
            if rz>=0:continue
            depth=-e[2]/rz;X=e[0]+depth*(F[0]+rr[0]*x);Y=depth*y
            ax=-X/2 if mirror else X;ay=Y/.75 if mirror else Y
            if not (depth>.04 and abs(ax)<.97 and abs(ay)<.94):continue
            u=ax+1 if ax<0 else ax;v=(1-ay)/2 if ax<0 else (1+ay)/2
            if min(u,1-u,v,1-v,abs(u-.5),abs(v-.5))<.075:continue
            i=math.floor(u*2)+2*math.floor(v*2)
            result.append(((px,py),ALPHA[i]>=128))
    assert len(result)==(44 if mirror else 28),result
    assert {keep for _,keep in result}=={False,True}
    return result

def certify(out,base,raw,alias,condition,mirror,original_scale):
    d,b=unpack(out); matlab=d['materials'][0]
    assert matlab['alphaMode']=='MASK' and matlab['alphaCutoff']==condition[1]
    pbr=matlab['pbrMetallicRoughness'];norm=matlab['normalTexture']
    assert pbr['baseColorFactor'][3]==condition[0]
    assert struct.pack('<f',norm['scale'])==struct.pack('<f',original_scale)
    assert image(d,b,pbr['baseColorTexture']['index'])==base
    assert image(d,b,norm['index'])==raw
    assert (pbr['baseColorTexture']['index']==norm['index'])==alias
    w=[-1.]*4+[1.]*4
    assert tangent_values(d,b)==[(-1.,0.,0.,-s) if mirror else (1.,0.,0.,s) for s in w]
    assert len(d['images'])==(1 if alias else 2)

def main(binary,work,red):
    source=work/'factor-mask-normal.glb'; base,raw=asset(source)
    if red:
        prior=work/'preserved.json'
        e=refuse(binary,['import','--asset',source,'--out',prior],prior,code='unsupported_texture')
        print('R50 RED: valid binary MASK+normal rejected and prior native file preserved:',e)
        return
    rear=receiver()
    marks=regular_probes()
    open_frame=capture(binary,work,'open-receiver',tiles(1.,1.25,CAM,SUN,rear=rear),161)
    solid_frame=capture(binary,work,'solid-reference',tiles(1.,0.,CAM,SUN,rear=rear),161)
    assert min(diff(open_frame,solid_frame,161,marks))>=20
    for name,f,k in [('threshold',.5,.5),('default',1.,None),('all',1.,0.),('none',1.,1.25)]:
        p=work/(name+'.glb');asset(p,f,k)
        native=load(binary,p)
        expected=tiles(f,.5 if k is None else k,CAM,SUN,rear=rear)
        a=capture(binary,work,name+'-positive',scene(native,CAM,SUN,rear),161)
        b=capture(binary,work,name+'-geometry',expected,161)
        error=diff(a,b,161,marks); assert max(error)<=1,(name,error)
        print(name,len(marks),'physically open/occluded front and real shadow receiver probes, max',max(error))
    for mirror,alias in ((False,False),(True,True)):
        tag='reflected-alias' if mirror else 'clipped'
        p=work/(tag+'.glb');packed,normal=asset(p,1.,.5,mirror,alias)
        native=load(binary,p); back=receiver(20.)
        locations=clipped(mirror); xyz=[xy for xy,_ in locations]
        a=capture(binary,work,tag+'-a',scene(native,CLIP,AMBIENT,back),65)
        reversed_order=capture(binary,work,tag+'-rear-first',scene(native,CLIP,AMBIENT,back,True),65)
        assert a==reversed_order
        b=capture(binary,work,tag+'-ref',tiles(1.,.5,CLIP,AMBIENT,alias,mirror,rear=back),65)
        below=capture(binary,work,tag+'-only-receiver',tiles(1.,1.25,CLIP,AMBIENT,alias,mirror,rear=back),65)
        flat=capture(binary,work,tag+'-flat',tiles(1.,.5,CLIP,AMBIENT,alias,mirror,shaded=0.,rear=back),65)
        error=diff(a,b,65,xyz)
        assert max(error)<=1,(tag,error)
        assert all(probe(a,65,*xy)==probe(below,65,*xy) for xy,keep in locations if not keep)
        covered=[xy for xy,keep in locations if keep]
        assert max(diff(a,flat,65,covered))>=7,(tag,covered)
        bad=capture(binary,work,tag+'-wrong-gamma',tiles(1.,.5,CLIP,AMBIENT,alias,mirror,rear=back,wrong='gamma'),65)
        assert max(diff(a,bad,65,covered))>=4,(tag,covered)
        print(tag,len(xyz),'near-plane probes, exact rear in holes in both draw orders, active normal contrast, max',max(error))
        j=write(work/(tag+'-editable.json'),native)
        for suffix in ('glb','gltf'):
            out=work/(tag+'-round.'+suffix)
            rozz(binary,['export','--scene',j,'--out',out],True)
            certify(out,packed,normal,alias,(1.,.5),mirror,SCALE)
            again=load(binary,out,tag+'-reimported-'+suffix)
            assert capture(binary,work,tag+'-re-render-'+suffix,scene(again,CLIP,AMBIENT,back),65)==a
        co=copy.deepcopy(native)
        geo=co['objects'][0]['geometry']
        new={'kind':'mesh_compact','uv':geo['uv']}
        for k in ('positions','normals'):
            new[k]=base64.b64encode(b''.join(struct.pack('<fff',*v) for v in geo[k])).decode()
        new['indices']='u16le:'+base64.b64encode(struct.pack('<'+'H'*len(geo['indices']),*geo['indices'])).decode()
        co['objects'][0]['geometry']=new
        co_path=write(work/(tag+'-compact.json'),co); co_glb=work/(tag+'-compact.glb')
        rozz(binary,['export','--scene',co_path,'--out',co_glb],True)
        assert co_glb.read_bytes()==(work/(tag+'-round.glb')).read_bytes()

    first=load(binary,source)
    factor_native=write(work/'factor-editable.json',first)
    for suffix in ('glb','gltf'):
        out=work/('factor-round.'+suffix)
        rozz(binary,['export','--scene',factor_native,'--out',out],True)
        certify(out,base,raw,False,(.5,.5),False,SCALE)
    p=work/'ignored-normal-alpha.glb';asset(p,opposite_alpha=True)
    twin=load(binary,p)
    assert capture(binary,work,'normal-alpha-ordinary',scene(first,CAM,SUN,rear),161)==capture(binary,work,'normal-alpha-flipped',scene(twin,CAM,SUN,rear),161)
    valid=write(work/'typed-combined.json',first)
    invalid_gpu=copy.deepcopy(first)
    invalid_gpu['objects'][0]['geometry']['uv'][0]=[129.,0.]
    bad_uv=write(work/'typed-combined-bad-gpu-uv.json',invalid_gpu)
    for cmd in ['render','bench']:
        dst=work/'prior-gpu.png' if cmd=='render' else None
        args=[cmd,'--scene',bad_uv,'--backend','gpu']+(['--out',dst] if dst else [])
        error=refuse(binary,args,dst,code='unsupported_texture_backend',no_adapter=True)
        message=error['message'].lower()
        assert 'uv0' in message or 'tangent-space normal maps' in message,error
    dst=work/'prior-trace.png'
    refuse(binary,['trace','--scene',valid,'--out',dst],dst,code='unsupported_texture_backend')

    source_doc,source_bin=unpack(source)
    for name,tweak in [('blend',lambda d:d['materials'][0].update(alphaMode='BLEND')),
                        ('double-sided',lambda d:d['materials'][0].update(doubleSided=True)),
                        ('mask-mr',lambda d:d['materials'][0]['pbrMetallicRoughness'].update(metallicRoughnessTexture={'index':0})),
                        ('missing-tangent',lambda d:d['meshes'][0]['primitives'][0]['attributes'].pop('TANGENT'))]:
        negative=copy.deepcopy(source_doc);tweak(negative)
        p=work/(name+'.glb'); make_glb(p,negative,source_bin); dst=work/('prior-'+name+'.json')
        refuse(binary,['import','--asset',p,'--out',dst],dst,code='unsupported_texture')
    # A color tRNS key is not an explicit RGBA MASK. Also validate the
    # normal role's forward-data profile even when no fragments survive.
    color_rgb=png(2,2,[tuple(COLOR[i:i+3]) for i in range(0,12,3)])
    marker=struct.pack('>HHH',*COLOR[:3])
    trns=struct.pack('>I',len(marker))+b'tRNS'+marker+struct.pack('>I',zlib.crc32(b'tRNS'+marker))
    head_end=33
    keyed=color_rgb[:head_end]+trns+color_rgb[head_end:]
    for name,which,new_png,hide in [
        ('color-trns-key',0,keyed,False),
        ('invalid-normal-in-all-holes',1,png(2,2,[(128,128,127,0)]*4),True),
    ]:
        d=copy.deepcopy(source_doc); payload=bytearray(source_bin)
        payload.extend(bytes((-len(payload))%4))
        d['bufferViews'].append({'buffer':0,'byteOffset':len(payload),'byteLength':len(new_png)})
        payload.extend(new_png)
        d['buffers'][0]['byteLength']=len(payload)
        d['images'][which]['bufferView']=len(d['bufferViews'])-1
        if hide:d['materials'][0]['alphaCutoff']=1.25
        p=work/(name+'.glb');make_glb(p,d,payload);dst=work/('preserve-'+name+'.json')
        refuse(binary,['import','--asset',p,'--out',dst],dst,code='unsupported_texture')
    print('both original PNGs, normal scale/tangents and cutoff survive native/GLB/gltf/compact; ignored normal alpha and typed no-write refusals',sha(base),sha(raw))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('binary',type=Path);p.add_argument('--proof-dir',type=Path);p.add_argument('--expect-refusal',action='store_true')
    a=p.parse_args()
    if a.proof_dir:
        a.proof_dir.mkdir(parents=True,exist_ok=True); main(a.binary.resolve(),a.proof_dir.resolve(),a.expect_refusal)
    else:
        with tempfile.TemporaryDirectory(prefix='rozz-mask-normal-') as t:main(a.binary.resolve(),Path(t),a.expect_refusal)
