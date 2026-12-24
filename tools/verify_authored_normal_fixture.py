#!/usr/bin/env python3
"""Independent GLB/linear-raw normal witnesses. No Rozz writer or shader math imported.

This scripts a strict, intentionally red oracle against a baseline that does not
implement normalTexture yet. It also proves geometry-normal pixel controls on that
same real CPU renderer. No image SDK is used to build the marker PNGs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import zlib

NORMAL = bytes((128, 255, 224, 255, 128, 210, 128, 0, 224, 0, 128, 210))
COLOR = bytes((116, 139, 158, 162, 105, 79, 111, 156, 115, 147, 117, 151))
RES = 65
ZCAM = 3.5
FOV = 45.0
LIGHT = [0.37, 1.0, 0.68]
GLTF_PROFILE = {'minFilter':9728,'magFilter':9728,'wrapS':10497,'wrapT':10497}

def sha(blob):
    return hashlib.sha256(blob).hexdigest()

def png(rgb):
    def ck(name,data):
        return struct.pack('>I',len(data))+name+data+struct.pack('>I',zlib.crc32(name+data))
    return (b'\x89PNG\r\n\x1a\n' +
            ck(b'IHDR',struct.pack('>IIBBBBB',2,2,8,2,0,0,0)) +
            ck(b'sRGB',b'\0') +
            ck(b'IDAT',zlib.compress(b'\0'+rgb[:6]+b'\0'+rgb[6:])) +
            ck(b'IEND',b''))

def normalized(xyz):
    r=math.sqrt(sum(x*x for x in xyz))
    return [x/r for x in xyz]

def srgb_byte(b):
    t=b/255.0
    return t/12.92 if t<=0.04045 else ((t+0.055)/1.055)**2.4

def world_normal(u, v, panel, mode, scale):
    # Both charts have authored T=+X,N=+Z. Left V goes down, right V goes up.
    rgb=NORMAL[3*(2*v+u):3*(2*v+u)+3]
    c=[srgb_byte(x) if mode=='wrong-gamma' else x/255.0 for x in rgb]
    handedness=1 if panel or mode=='wrong-hand' else -1
    return normalized([(2*c[0]-1)*scale,handedness*(2*c[1]-1)*scale,2*c[2]-1])

def geometry(mode, scale):
    positions=[];uv=[];normals=[];tangents=[];indices=[]
    def q(panel,u0,v0,u1,v1,n):
        requested=[(u0,v0),(u1,v0),(u1,v1),(u0,v1)]
        if panel==0:
            requested.reverse()  # Clockwise UV becomes counterclockwise XYZ on left.
        first=len(positions)
        for u,v in requested:
            positions.append((panel-1+u,(2*v-1) if panel else (1-2*v),0.0))
            uv.append((u,v));normals.append(tuple(n))
            tangents.append((1.0,0.0,0.0,1.0 if panel else -1.0))
        indices.extend(first+i for i in (0,1,2,0,2,3))
    for panel in range(2):
        if mode in ('candidate','absent-tangent','bad-sign','mixed-sign','opaque'):
            q(panel,0,0,1,1,[0.,0.,1.])
        else:
            for v in range(2):
                for u in range(2):
                    q(panel,u/2,v/2,(u+1)/2,(v+1)/2,world_normal(u,v,panel,mode,scale))
    return positions,uv,normals,tangents,indices

def glb(mode, scale=1.0, mirror=False):
    pos,uv,n,t,indices=geometry(mode,scale)
    blob=bytearray(); views=[]; access=[]
    def append(data,target=None):
        while len(blob)%4:blob.append(0)
        record={'buffer':0,'byteOffset':len(blob),'byteLength':len(data)}
        if target:record['target']=target
        views.append(record);blob.extend(data)
        return len(views)-1
    def attribute(v,size,extents=None):
        record={'bufferView':append(b''.join(struct.pack('<'+'f'*size,*row) for row in v),34962),
                'componentType':5126,'type':f'VEC{size}','count':len(v)}
        if extents is not None:
            record.update(min=extents[0],max=extents[1])
        access.append(record)
        return len(access)-1
    attrs={'POSITION':attribute(pos,3,([-1,-1,0],[1,1,0])),
           'NORMAL':attribute(n,3),'TEXCOORD_0':attribute(uv,2)}
    if mode in ('candidate','bad-sign','mixed-sign'):
        if mode=='bad-sign':t[0]=(1,0,0,0)
        if mode=='mixed-sign':t[0]=(1,0,0,1)
        attrs['TANGENT']=attribute(t,4)
    access.append({'bufferView':append(struct.pack('<'+'H'*len(indices),*indices),34963),
                   'componentType':5123,'type':'SCALAR','count':len(indices)})
    idx=len(access)-1
    normal=mode in ('candidate','absent-tangent','bad-sign','mixed-sign')
    images=[{'name':'Base color marker','mimeType':'image/png','bufferView':append(png(COLOR))}]
    if normal:
        images.append({'name':'Linear normal marker','mimeType':'image/png','bufferView':append(png(NORMAL))})
    material={'name':'Opaque chart witness',
              'alphaMode':'OPAQUE',
              'pbrMetallicRoughness':{'baseColorTexture':{'index':0,'texCoord':0},
                                       'roughnessFactor':0.64,'metallicFactor':0.0}}
    if normal:material['normalTexture']={'index':1,'scale':scale,'texCoord':0}
    node={'mesh':0}
    if mirror:node['scale']=[-2.0,0.75,1.5]
    data={'asset':{'version':'2.0','generator':'independent authored normal witness'},
          'scene':0,'scenes':[{'nodes':[0]}],'nodes':[node],
          'meshes':[{'primitives':[{'attributes':attrs,'indices':idx,'material':0,'mode':4}]}],
          'materials':[material],'bufferViews':views,'accessors':access,
          'buffers':[{'byteLength':len(blob)}],'images':images,'samplers':[GLTF_PROFILE],
          'textures':[{'source':i,'sampler':0} for i in range(len(images))]}
    j=json.dumps(data,separators=(',',':'),ensure_ascii=True).encode()
    j+=b' '*((-len(j))%4);blob+=b'\0'*((-len(blob))%4)
    return (struct.pack('<4sII',b'glTF',2,28+len(j)+len(blob))+
            struct.pack('<I4s',len(j),b'JSON')+j+
            struct.pack('<I4s',len(blob),b'BIN\0')+blob)

def probe_positions():
    f=0.5*RES/math.tan(math.radians(FOV)/2)
    for panel in range(2):
        for u in range(2):
            for v in range(2):
                uu=(u+0.5)/2;vv=(v+0.5)/2
                x=panel-1+uu;y=(2*vv-1) if panel else (1-2*vv)
                yield (panel,u,v,round((RES-1)/2+x*f/ZCAM),round((RES-1)/2-y*f/ZCAM))

def emit(out):
    out.mkdir(parents=True,exist_ok=True)
    entries={'authored-normal':glb('candidate'),
             'authored-reflection':glb('candidate',mirror=True),
             'authored-zero-scale':glb('candidate',scale=0.0),
             'absent-tangent':glb('absent-tangent'),'bad-sign':glb('bad-sign'),
             'mixed-sign':glb('mixed-sign'),'opaque':glb('opaque'),
             'reference-linear':glb('linear'),'control-wrong-hand':glb('wrong-hand'),
             'control-wrong-gamma':glb('wrong-gamma'),'reference-flat':glb('linear',scale=0.0)}
    hashes={}
    for stem,blob in entries.items():
        (out/(stem+'.glb')).write_bytes(blob);hashes[stem+'.glb']=sha(blob)
    for name,rgb in [('color-marker.png',COLOR),('normal-marker.png',NORMAL)]:
        source=png(rgb);(out/name).write_bytes(source);hashes[name]=sha(source)
    report={'files':hashes,'marker_rgb':list(NORMAL),'probes':[]}
    for panel,u,v,x,y in probe_positions():
        report['probes'].append({'panel':panel,'texel':[u,v],'pixel':[x,y],
             'linear':world_normal(u,v,panel,'linear',1.0),
             'wrong_hand':world_normal(u,v,panel,'wrong-hand',1.0),
             'wrong_gamma':world_normal(u,v,panel,'wrong-gamma',1.0)})
    (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    return report

def rozz(exe,args,success):
    p=subprocess.run([str(exe),*map(str,args)],capture_output=True,timeout=12)
    assert (p.returncode==0)==success,(args,p)
    assert not (p.stderr if success else p.stdout),(args,p)
    msg=json.loads(p.stdout if success else p.stderr);assert msg['ok']==success
    return msg

def rgb(ffmpeg,png_path,expect):
    data=subprocess.check_output([ffmpeg,'-v','error','-threads','1','-i',str(png_path),
                                 '-frames:v','1','-pix_fmt','rgb24','-threads','1',
                                 '-f','rawvideo','pipe:1'],timeout=12)
    assert len(data)==expect,(png_path,len(data))
    return data

def red_and_controls(exe,ffmpeg,out,report):
    # Valid authored GLB must still be refused by this *pre-feature* binary.
    asset=out/'authored-normal.glb'; dst=out/'red-must-not-overwrite.json'; original=b'keep baseline output'
    dst.write_bytes(original)
    rejected=rozz(exe,['import','--asset',asset,'--out',dst],False)
    assert rejected['error']['code']=='unsupported_texture',rejected
    assert dst.read_bytes()==original and sha(asset.read_bytes())==report['files'][asset.name]
    print(json.dumps({'baseline_sha256':sha(exe.read_bytes()),'valid_map_current_cli_rejection':rejected}))
    assert rgb(ffmpeg,out/'normal-marker.png',12)==NORMAL
    assert rgb(ffmpeg,out/'color-marker.png',12)==COLOR
    captures={}
    for stem in ('opaque','reference-flat','reference-linear','control-wrong-hand','control-wrong-gamma'):
        native=out/(stem+'.json');picture=out/(stem+'.png')
        rozz(exe,['import','--asset',out/(stem+'.glb'),'--out',native],True)
        scene=json.loads(native.read_text())
        scene['camera']={'eye':[0,0,ZCAM],'target':[0,0,0],'fov_y_deg':FOV}
        scene['light']={'direction':LIGHT,'color':[1,1,1],'intensity':1.3}
        native.write_text(json.dumps(scene))
        rozz(exe,['render','--scene',native,'--backend','cpu','--width',RES,'--height',RES,'--out',picture],True)
        captures[stem]=rgb(ffmpeg,picture,RES*RES*3)
    probes=[]
    for p in report['probes']:
        x,y=p['pixel'];o=3*(RES*y+x)
        samples={name:list(buf[o:o+3]) for name,buf in captures.items()}
        assert samples['opaque']==samples['reference-flat'],(p,samples)
        if p['panel']==1:
            assert samples['reference-linear']==samples['control-wrong-hand'],(p,samples)
        probes.append({'panel':p['panel'],'texel':p['texel'],'pixel':[x,y],'rgb':samples})
    assert any(p['panel']==0 and p['rgb']['reference-linear']!=p['rgb']['control-wrong-hand'] for p in probes)
    assert sum(p['rgb']['reference-linear']!=p['rgb']['control-wrong-gamma'] for p in probes)>=4
    assert sum(p['rgb']['reference-linear']!=p['rgb']['reference-flat'] for p in probes)>=4
    print(json.dumps({'cpu_probes':probes,'pixel_stream_sha256':{k:sha(v) for k,v in captures.items()}},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out_dir',type=Path)
    p.add_argument('--pre-feature-binary',type=Path)
    p.add_argument('--ffmpeg',default='ffmpeg')
    p.add_argument('--expected-binary-sha256')
    args=p.parse_args()
    result=emit(args.out_dir.resolve())
    if args.pre_feature_binary:
        binary=args.pre_feature_binary.resolve()
        if args.expected_binary_sha256:
            assert sha(binary.read_bytes())==args.expected_binary_sha256
        red_and_controls(binary,args.ffmpeg,args.out_dir.resolve(),result)
    else:
        print(json.dumps(result['files'],indent=2))
