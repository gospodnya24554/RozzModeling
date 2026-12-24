#!/usr/bin/env python3
"""Independent glTF/PNG author and full-image scalar-swatch oracle for LINEAR/REPEAT, no dependencies."""
import argparse
import base64
import copy
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile
import zlib

FLAG = '--preserve-linear-base-color'
COLORS = [(248,17,36,0), (12,222,51,255), (3,31,245,17),
          (235,184,9,83), (19,103,166,0), (96,57,222,211)]
UVS = [(0.,0.),(.25,.5),(.75,.875),(-.125,.375),(1.125,-.25),
       (.5,.25),(.5,.75),(1.,1.),(-2.75,2.25),(.25,.5)]
NEAREST = 9728
LINEAR = 9729


def png(colors):
    def chunk(tag, b):
        return struct.pack('>I',len(b))+tag+b+struct.pack('>I',zlib.crc32(tag+b))
    rows = b''.join(b'\0'+b''.join(map(bytes, colors[y*3:y*3+3])) for y in range(2))
    return (b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',3,2,8,6,0,0,0))+
            chunk(b'sRGB',b'\0')+chunk(b'IDAT',zlib.compress(rows))+chunk(b'IEND',b''))


def source(colors):
    payload = bytearray()
    doc = {'asset':{'version':'2.0'},'scene':0,'scenes':[{'nodes':list(range(len(UVS)))}],
           'bufferViews':[],'accessors':[],'nodes':[],'meshes':[],'materials':[],
           'textures':[{'source':0,'sampler':0},{'source':0,'sampler':1}],
           'samplers':[{'minFilter':i,'magFilter':i,'wrapS':10497,'wrapT':10497} for i in [LINEAR,NEAREST]]}
    def view(data, target=None):
        payload.extend(b'\0'*(-len(payload)%4))
        d = {'buffer':0,'byteOffset':len(payload),'byteLength':len(data)}
        if target: d['target']=target
        doc['bufferViews'].append(d); payload.extend(data)
        return len(doc['bufferViews'])-1
    def acc(data,kind,shape,ct,num,**extra):
        i = len(doc['accessors']); doc['accessors'].append({'bufferView':view(data,kind),
                'componentType':ct,'type':shape,'count':num,**extra}); return i
    norm = acc(struct.pack('<12f',*( (0.,0.,1.)*4 )),34962,'VEC3',5126,4)
    ind = acc(struct.pack('<6H',0,1,2,0,2,3),34963,'SCALAR',5123,6)
    for i, uv in enumerate(UVS):
        x,y = (i%5-2)*1.125,(i//5-.5)*1.125
        positions=[(x+u,y+v,0) for u,v in [(-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5)]]
        p=acc(b''.join(struct.pack('<3f',*v) for v in positions),34962,'VEC3',5126,4,
              min=[x-.5,y-.5,0],max=[x+.5,y+.5,0])
        u=acc(struct.pack('<8f',*(uv*4)),34962,'VEC2',5126,4)
        doc['nodes'].append({'mesh':i,'name':f'paint-{i}'})
        doc['meshes'].append({'primitives':[{'attributes':{'POSITION':p,'NORMAL':norm,'TEXCOORD_0':u},'indices':ind,'material':i}]})
        doc['materials'].append({'pbrMetallicRoughness':{'baseColorFactor':[.75,.625,.875,.4375],
                'roughnessFactor':.625,'metallicFactor':0,'baseColorTexture':{'index':int(i+1==len(UVS))}}})
    doc['images']=[{'mimeType':'image/png','bufferView':view(png(colors))}]
    doc['buffers']=[{'byteLength':len(payload)}]
    return doc,bytes(payload)


def pack(doc, payload):
    j=json.dumps(doc,separators=(',',':')).encode(); j+=b' '*(-len(j)%4); payload+=b'\0'*(-len(payload)%4)
    return struct.pack('<4sII',b'glTF',2,28+len(j)+len(payload))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(payload),b'BIN\0')+payload


def unpack(b):
    n,=struct.unpack_from('<I',b,12); return json.loads(b[20:20+n]), b[28+n:]


def linear(c):
    x=c/255.; return x/12.92 if x<=.04045 else ((x+.055)/1.055)**2.4


def swatch(uv, nearest, mode='correct'):
    u,v=uv
    if nearest or mode=='nearest':
        return list(map(linear,COLORS[int((v%1)*2)*3+int((u%1)*3)][:3]))
    x,y=u*3-.5,v*2-.5; i,j=math.floor(x),math.floor(y); a,b=x-i,y-j
    taps=[]
    for dy,wy in [(0,1-b),(1,b)]:
        for dx,wx in [(0,1-a),(1,a)]:
            col=max(0,min(i+dx,2)) if mode=='clamp' else (i+dx)%3
            row=max(0,min(j+dy,1)) if mode=='clamp' else (j+dy)%2
            taps.append((COLORS[3*row+col],wx*wy))
    if mode=='encoded': return [linear(sum(t[k]*w for t,w in taps)) for k in range(3)]
    return [sum(linear(t[k])*w*(t[3]/255 if mode=='premultiplied' else 1) for t,w in taps) for k in range(3)]


def rgb24(encoded):
    """Independent unpacking of the bounded RGB8 PNG written by the CLI."""
    assert encoded.startswith(b'\x89PNG\r\n\x1a\n'); pos=8; chunks=[]
    while pos<len(encoded):
        n,tag=struct.unpack_from('>I4s',encoded,pos); data=encoded[pos+8:pos+8+n]; pos+=n+12
        assert zlib.crc32(tag+data)==struct.unpack_from('>I',encoded,pos-4)[0]
        if tag==b'IHDR':
            width,height,depth,color,_,_,interlace=struct.unpack('>IIBBBBB',data); assert (width,height,depth,color,interlace)==(225,99,8,2,0)
        elif tag==b'IDAT': chunks.append(data)
    width,height=225,99; stride=width*3; raw=zlib.decompress(b''.join(chunks)); assert len(raw)==height*(stride+1)
    prev=bytearray(stride); result=bytearray()
    for i in range(height):
        start=i*(stride+1); mode=raw[start]; row=bytearray(raw[start+1:start+1+stride]); assert 0<=mode<=4
        for x in range(stride):
            a=row[x-3] if x>=3 else 0; b=prev[x]; c=prev[x-3] if x>=3 else 0
            pa,pb,pc=abs(b-c),abs(a-c),abs(a+b-2*c); paeth=a if pa<=pb and pa<=pc else b if pb<=pc else c
            row[x]=(row[x]+(0,a,b,(a+b)//2,paeth)[mode])&255
        result.extend(row); prev=row
    return bytes(result)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('binary',type=Path); p.add_argument('--baseline',type=Path); p.add_argument('--proof-dir',type=Path)
    p.add_argument('--gpu-linear',action='store_true',help='Use a GPU-enabled R139+ build with a working adapter, rather than expecting the historical GPU refusal')
    args=p.parse_args()
    binary=args.binary.resolve(); baseline=args.baseline.resolve() if args.baseline else None
    tmp=tempfile.TemporaryDirectory(); work=args.proof_dir or Path(tmp.name); work.mkdir(parents=True,exist_ok=True)
    if any(work.iterdir()): raise SystemExit('Choose a new/empty --proof-dir; no existing files will be overwritten.')
    def call(*cmd, expect=None, bin_=binary):
        r=subprocess.run([str(bin_),*map(str,cmd)],cwd=work,capture_output=True)
        if expect is None:
            assert r.returncode==0,(cmd,r.stderr.decode()); return json.loads(r.stdout)
        assert r.returncode!=0,(cmd,'unexpected success'); err=json.loads(r.stderr)['error']; assert err['code'] in expect,(cmd,err); return err
    def write(name,obj): (work/name).write_text(json.dumps(obj,separators=(',',':')))
    def grab(name): return (work/name).read_bytes()
    def read(name): return json.loads(grab(name))
    def render(scene,dest,bin_=binary): call('render','--scene',scene,'--width','225','--height','99','--out',dest,bin_=bin_); return grab(dest)
    doc,buf=source(COLORS); (work/'linear.glb').write_bytes(pack(doc,buf))
    call('import','--asset','linear.glb','--out','unexpected.json',expect={'unsupported_texture'})
    if baseline:
        call('import','--asset','linear.glb','--out','unexpected.json',expect={'unsupported_texture'},bin_=baseline)
        call('import','--asset','linear.glb',FLAG,'--out','unexpected.json',expect={'usage'},bin_=baseline)
    # The first R127 red: same PNG bound to two filters cannot enter a native scene.
    call('import','--asset','linear.glb',FLAG,'--out','linear.json')
    native=read('linear.json'); assert len(native['objects'])==10 and native['images']==[base64.b64encode(png(COLORS)).decode()]
    assert [o['base_color_texture'].get('filter','nearest') for o in native['objects']]==['linear']*9+['nearest']
    assert all(o['base_color_texture']['image']==0 for o in native['objects'])
    native['camera']={'eye':[0,0,5],'target':[0,0,0],'fov_y_deg':32}
    native['light']={'direction':[0,0,1],'color':[1,1,1],'intensity':1.4}; write('framed.json',native)
    result=render('framed.json','actual.png')
    reference={}
    for mode in ('correct','nearest','encoded','clamp','premultiplied'):
        ref=copy.deepcopy(native); del ref['images']
        for i,o in enumerate(ref['objects']):
            del o['base_color_texture']; factor=o['material']['base_color']; color=swatch(UVS[i],i==9,mode)
            o['material']['base_color']=[a*b for a,b in zip(color,factor)]
        write(mode+'.json',ref); reference[mode]=render(mode+'.json',mode+'.png')
    assert result==reference['correct'], 'painted full PNG must equal independent scalar-material reference'
    raster=rgb24(result)
    wrong={}
    for key, encoded in reference.items():
        other=rgb24(encoded); wrong[key]=sum(raster[i:i+3]!=other[i:i+3] for i in range(0,len(raster),3))
    assert wrong['correct']==0 and all(n>100 for k,n in wrong.items() if k!='correct'), wrong
    # Replacing every alpha preserves the entire OPAQUE frame, including zero-alpha RGB.
    alpha=copy.deepcopy(native); alpha['images']=[base64.b64encode(png([(*c[:3],255-c[3]) for c in COLORS])).decode()]; write('alpha.json',alpha)
    assert render('alpha.json','alpha.png')==result
    call('export','--scene','framed.json','--out','again.glb'); out,outbuf=unpack(grab('again.glb'))
    assert len(out['images'])==1 and len(out['textures'])==2 and len(out['samplers'])==2
    img=out['bufferViews'][out['images'][0]['bufferView']]; start=img.get('byteOffset',0); assert outbuf[start:start+img['byteLength']]==png(COLORS)
    for i,m in enumerate(out['materials']):
        t=out['textures'][m['pbrMetallicRoughness']['baseColorTexture']['index']]; s=out['samplers'][t['sampler']]; assert t['source']==0
        assert (s['minFilter'],s['magFilter'],s['wrapS'],s['wrapT'])==((NEAREST if i==9 else LINEAR),)*2+(10497,10497)
    call('import','--asset','again.glb',FLAG,'--out','reopened.json'); re=read('reopened.json'); re.update(camera=native['camera'],light=native['light']); write('reopened.json',re)
    assert render('reopened.json','roundtrip.png')==result
    # Old CLI behavior and nearest-only native/export/PNG bytes remain frozen.
    nearest=copy.deepcopy(doc); nearest['samplers'][0].update(minFilter=NEAREST,magFilter=NEAREST); (work/'nearest.glb').write_bytes(pack(nearest,buf))
    call('import','--asset','nearest.glb','--out','nearest-native.json'); call('export','--scene','nearest-native.json','--out','nearest-out.glb')
    if baseline:
        call('import','--asset','nearest.glb','--out','old.json',bin_=baseline); call('export','--scene','old.json','--out','old.glb',bin_=baseline)
        assert grab('old.json')==grab('nearest-native.json') and grab('old.glb')==grab('nearest-out.glb')
        assert render('old.json','old.png',bin_=baseline)==render('nearest-native.json','new.png')
    # The glTF default for wrapping is REPEAT; filters, not image bytes,
    # still select the binding. Unspecified min/mag may not choose a fallback.
    implicit_wrap=copy.deepcopy(doc)
    for sampler in implicit_wrap['samplers']:
        sampler.pop('wrapS'); sampler.pop('wrapT')
    (work/'default-wrap.glb').write_bytes(pack(implicit_wrap,buf))
    call('import','--asset','default-wrap.glb',FLAG,'--out','default-wrap.json')
    assert read('default-wrap.json')==read('linear.json')
    call('import','--asset','nearest.glb',FLAG,'--out','unused.json',expect={'unsupported_texture'})
    # Stable typed rejects without replacing the sentinel.
    bad={'mixed':lambda d:d['samplers'][0].update(minFilter=NEAREST),'mip':lambda d:d['samplers'][0].update(minFilter=9987),
         'clamp':lambda d:d['samplers'][0].update(wrapT=33071),'missing_mag':lambda d:d['samplers'][0].pop('magFilter'),
         'no_sampler':lambda d:d['textures'][0].pop('sampler'),'bad_uv':lambda d:d['materials'][0]['pbrMetallicRoughness']['baseColorTexture'].update(texCoord=1),
         'mask':lambda d:d['materials'][0].update(alphaMode='MASK'),'blend':lambda d:d['materials'][0].update(alphaMode='BLEND'),
         'normal':lambda d:d['materials'][0].update(normalTexture={'index':0}),'mr':lambda d:d['materials'][0]['pbrMetallicRoughness'].update(metallicRoughnessTexture={'index':0})}
    bad.update({'missing_min':lambda d:d['samplers'][0].pop('minFilter'),
                'mirror':lambda d:d['samplers'][0].update(wrapS=33648),
                'uv1_extra':lambda d:d['meshes'][0]['primitives'][0]['attributes'].update(TEXCOORD_1=d['meshes'][0]['primitives'][0]['attributes']['TEXCOORD_0']),
                'color0':lambda d:d['meshes'][0]['primitives'][0]['attributes'].update(COLOR_0=0),
                'extension':lambda d:d.update(extensionsUsed=['KHR_texture_transform']),
                'cutoff_opaque':lambda d:d['materials'][0].update(alphaCutoff=0),
                'source_oob':lambda d:d['textures'][0].update(source=9),
                'wrap_null':lambda d:d['samplers'][0].update(wrapT=None),
                'alpha_mode_null':lambda d:d['materials'][0].update(alphaMode=None),
                'alpha_cutoff_null':lambda d:d['materials'][0].update(alphaCutoff=None),
                'uv_null':lambda d:d['materials'][0]['pbrMetallicRoughness']['baseColorTexture'].update(texCoord=None),
                'null_sampler_extension':lambda d:d['samplers'][0].update(extensions=None),
                'null_binding_extension':lambda d:d['materials'][0]['pbrMetallicRoughness']['baseColorTexture'].update(extensions=None)})
    guards={}
    for key,mut in bad.items():
        md=copy.deepcopy(doc); mut(md); (work/'bad.glb').write_bytes(pack(md,buf)); (work/'sentinel.json').write_bytes(b'preserve')
        # R127 already rejects an explicit null cutoff as malformed JSON metadata,
        # before any sampler-profile admission; preserve that exact error.
        expected={'invalid_glb'} if key=='alpha_cutoff_null' else {'unsupported_texture','invalid_texture'}
        err=call('import','--asset','bad.glb',FLAG,'--out','sentinel.json',expect=expected); guards[key]=[err['code'],err['path']]; assert grab('sentinel.json')==b'preserve',key
    (work/'sentinel.png').write_bytes(b'preserve')
    modes = [('trace',)] if args.gpu_linear else [('trace',),('render','--backend','gpu')]
    for mode in modes:
        call(*mode,'--scene','framed.json','--width','48','--height','32','--out','sentinel.png',expect={'unsupported_texture_backend'}); assert grab('sentinel.png')==b'preserve'
    if args.gpu_linear:
        gpu=call('render','--backend','gpu','--scene','framed.json','--width','48','--height','32','--out','gpu-linear.png')
        assert gpu['backend']=='wgpu' and grab('gpu-linear.png').startswith(b'\x89PNG\r\n\x1a\n')
    call('import','--asset','linear.glb',FLAG,'--out','sentinel.json',expect={'output_conflict'}); assert grab('sentinel.json')==b'preserve'
    call('trace-progressive','--scene','framed.json','--opaque-base-color','--width','48','--height','32','--preview-dir','progressive-previews','--out','progressive.png',expect={'unsupported_progressive'})
    assert not (work/'progressive.png').exists() and not (work/'progressive-previews').exists()
    (work/'preserved.obj').write_bytes(b'preserve')
    call('export','--scene','framed.json','--out','preserved.obj',expect={'unsupported_texture_backend'}); assert grab('preserved.obj')==b'preserve'
    receipt={'fixture':'10 static constant-UV quads; shared 3x2 embedded RGBA8 sRGB image; 9 LINEAR bindings and 1 NEAREST',
             'native_image_slots':len(native['images']),'export_images':len(out['images']),'export_textures':len(out['textures']),'export_samplers':len(out['samplers']),
             'frame':[225,99],'different_pixels_vs_scalar_controls':wrong,'different_pixels_after_alpha_inversion':0,'different_pixels_after_glb_roundtrip':0,
             'malformed_source_typed_errors':guards,'legacy_native_glb_png_exact':bool(baseline),
             'sha256':{k:hashlib.sha256(grab(k)).hexdigest() for k in ['linear.glb','again.glb','framed.json','actual.png','correct.png','roundtrip.png']},
             'rgb24_sha256':hashlib.sha256(raster).hexdigest()}
    if args.gpu_linear:
        receipt['gpu_linear_png_sha256']=hashlib.sha256(grab('gpu-linear.png')).hexdigest()
    assert grab('linear.glb')==pack(doc,buf), 'source GLB was modified'
    write('linear-proof.json',receipt)
    print(f'PASS: 10 swatches, 3x2 sRGB RGBA, shared image with 2 binding filters, native/GLB/CPU roundtrip, 4 distinct incorrect alternatives; {len(bad)} invalid import guards; legacy_match={bool(baseline)}; output_sha256={hashlib.sha256(result).hexdigest()}')


if __name__=='__main__': main()
