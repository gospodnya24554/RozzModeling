#!/usr/bin/env python3
"""Public-CLI OPAQUE normal-map roundtrip, CPU pixels, and refusal oracle."""
from __future__ import annotations

import argparse
import base64
import json
import math
from pathlib import Path
import struct
import tempfile

from verify_authored_normal_fixture import (
    COLOR, FOV, LIGHT, NORMAL, RES, ZCAM, emit, png, probe_positions, rgb, rozz, sha,
)

def unpack(path):
    raw=path.read_bytes()
    if path.suffix=='.gltf':
        doc=json.loads(raw)
        uri=doc['buffers'][0]['uri']
        prefix,payload=uri.split(',',1)
        assert prefix in ('data:application/gltf-buffer;base64','data:application/octet-stream;base64'),prefix
        return doc,base64.b64decode(payload,validate=True)
    magic,version,length,jlen,kind=struct.unpack_from('<4sIII4s',raw)
    assert (magic,version,length,kind)==(b'glTF',2,len(raw),b'JSON')
    blen,kind=struct.unpack_from('<I4s',raw,20+jlen)
    assert kind==b'BIN\0' and 28+jlen+blen==len(raw)
    return json.loads(raw[20:20+jlen]),raw[28+jlen:]

def make_glb(out, doc, raw):
    docbytes=json.dumps(doc,separators=(',',':')).encode()
    docbytes+=b' '*((-len(docbytes))%4)
    raw+=b'\0'*((-len(raw))%4)
    out.write_bytes(struct.pack('<4sIII4s',b'glTF',2,28+len(docbytes)+len(raw),len(docbytes),b'JSON')+
                    docbytes+struct.pack('<I4s',len(raw),b'BIN\0')+raw)

def image(doc,raw,idx):
    vi=doc['images'][doc['textures'][idx]['source']]['bufferView']
    view=doc['bufferViews'][vi]
    return raw[view.get('byteOffset',0):][:view['byteLength']]

def tangent_values(doc,raw):
    attributes=doc['meshes'][0]['primitives'][0]['attributes']
    accessor=doc['accessors'][attributes['TANGENT']]
    assert accessor['componentType']==5126 and accessor['type']=='VEC4'
    view=doc['bufferViews'][accessor['bufferView']]
    start=view.get('byteOffset',0)+accessor.get('byteOffset',0)
    return [struct.unpack_from('<4f',raw,start+v*view.get('byteStride',16))
            for v in range(accessor['count'])]

def certified_roundtrip(path, reflected=False):
    d,b=unpack(path)
    mat=d['materials'][0]
    assert mat.get('alphaMode','OPAQUE')=='OPAQUE' and 'alphaCutoff' not in mat
    idx=mat['normalTexture']['index']
    assert mat['normalTexture'].get('texCoord',0)==0
    assert mat['normalTexture'].get('scale',1.0)==1.0
    assert image(d,b,idx)==png(NORMAL),'original normal PNG bytes changed'
    assert image(d,b,mat['pbrMetallicRoughness']['baseColorTexture']['index'])==png(COLOR)
    t=tangent_values(d,b)
    signs=[-1.]*4+[1.]*4
    if reflected:
        assert t==[(-1.,0.,0.,-w) for w in signs],t
    else:
        assert t==[(1.,0.,0.,w) for w in signs],t
    return t

def write_camera(path):
    scene=json.loads(path.read_text())
    scene['camera']={'eye':[0,0,ZCAM],'target':[0,0,0],'fov_y_deg':FOV}
    scene['light']={'direction':LIGHT,'color':[1,1,1],'intensity':1.3}
    path.write_text(json.dumps(scene))
    return scene

def run_all(binary,ffmpeg,work):
    fixture=work/'in'
    emit(fixture)
    native=work/'authored.json'
    rozz(binary,['import','--asset',fixture/'authored-normal.glb','--out',native],True)
    scene=write_camera(native)
    obj=scene['objects'][0]
    n=obj['normal_texture']
    assert n['scale']==1 and base64.b64decode(scene['images'][n['image']])==png(NORMAL)
    raw=base64.b64decode(n['tangents_f32le'])
    assert len(raw)==128 and tuple(struct.unpack_from('<4f',raw,0))==(1.,0.,0.,-1.)
    assert 'alpha_cutoff' not in obj['base_color_texture']

    out_glb=work/'round.glb';out_gltf=work/'round.gltf'
    for out in [out_glb,out_gltf]:
        rozz(binary,['export','--scene',native,'--out',out],True)
        certified_roundtrip(out)
        reopened=work/(out.suffix[1:]+'-reopened.json')
        rozz(binary,['import','--asset',out,'--out',reopened],True)
        copy=json.loads(reopened.read_text())
        binding=copy['objects'][0]['normal_texture']
        assert binding['tangents_f32le']==n['tangents_f32le'] and binding['scale']==n['scale']
        assert base64.b64decode(copy['images'][binding['image']])==png(NORMAL)

    # The existing compact mesh representation keeps vertex order and leaves
    # the separate bounded tangent binding attached.
    geo=obj['geometry']
    compact=dict(kind='mesh_compact',uv=geo['uv'])
    for field in ['positions','normals']:
        compact[field]=base64.b64encode(b''.join(struct.pack('<3f',*v) for v in geo[field])).decode()
    compact['indices']='u16le:'+base64.b64encode(struct.pack('<'+'H'*len(geo['indices']), *geo['indices'])).decode()
    obj['geometry']=compact
    compact_scene=work/'compact.json';compact_scene.write_text(json.dumps(scene))
    compact_export=work/'compact.glb'
    rozz(binary,['export','--scene',compact_scene,'--out',compact_export],True)
    assert compact_export.read_bytes()==out_glb.read_bytes()

    reflected=work/'reflection.json'; reflected_export=work/'reflection.glb'
    rozz(binary,['import','--asset',fixture/'authored-reflection.glb','--out',reflected],True)
    rozz(binary,['export','--scene',reflected,'--out',reflected_export],True)
    certified_roundtrip(reflected_export,True)
    for name in ['authored-zero-scale','reference-linear','reference-flat','control-wrong-hand','control-wrong-gamma']:
        path=work/(name+'.json')
        rozz(binary,['import','--asset',fixture/(name+'.glb'),'--out',path],True)
        write_camera(path)
    captures={}
    for name in ['authored','authored-zero-scale','reference-linear','reference-flat','control-wrong-hand','control-wrong-gamma']:
        out=work/(name+'.png')
        rozz(binary,['render','--scene',work/(name+'.json'),'--backend','cpu','--width',RES,'--height',RES,'--out',out],True)
        captures[name]=rgb(ffmpeg,out,RES*RES*3)
    assert captures['authored-zero-scale']==captures['reference-flat'],'zero strength changed base shading'
    probes=[]
    for panel,u,v,x,y in probe_positions():
        i=3*(RES*y+x)
        values={k:list(b[i:i+3]) for k,b in captures.items()}
        assert values['authored']==values['reference-linear'],((panel,u,v,x,y),values)
        probes.append({'panel':panel,'texel':[u,v],'pixel':[x,y],'rgb':values})
    wdiff=sum(p['rgb']['authored']!=p['rgb']['control-wrong-hand'] for p in probes)
    gdiff=sum(p['rgb']['authored']!=p['rgb']['control-wrong-gamma'] for p in probes)
    flat=sum(p['rgb']['authored']!=p['rgb']['reference-flat'] for p in probes)
    assert (wdiff,gdiff,flat)==(3,8,8),(wdiff,gdiff,flat)

    # Independent perspective/near-plane case: this camera's clip plane
    # intersects the chart plane, and the analytic eye rays identify strict
    # texel interiors. The reference uses geometry normals, not texture code.
    eye=[0.25,0.,0.24];target=[-1.4,0.,-0.5];clip_fov=70.
    forward=[b-a for a,b in zip(eye,target)]
    r=math.sqrt(sum(p*p for p in forward));forward=[p/r for p in forward]
    right=[-forward[2],0.,forward[0]]
    corner_depths=[(x-eye[0])*forward[0] - eye[2]*forward[2] for x in (-1.,1.)]
    assert min(corner_depths)<0.02<max(corner_depths)
    perspective={}
    for name in ['authored','reference-linear']:
        path=work/(name+'.json')
        scene=json.loads(path.read_text())
        scene['camera']={'eye':eye,'target':target,'fov_y_deg':clip_fov}
        case=work/(name+'-clipped.json');case.write_text(json.dumps(scene))
        out=work/(name+'-clipped.png')
        rozz(binary,['render','--scene',case,'--backend','cpu','--width',RES,'--height',RES,'--out',out],True)
        perspective[name]=rgb(ffmpeg,out,RES*RES*3)
    focal=0.5*RES/math.tan(math.radians(clip_fov)/2)
    clip_probes=[]
    for y in range(7,RES-7,5):
        for x in range(7,RES-7,5):
            rx=(x+0.5-RES/2)/focal;ry=(RES/2-y-0.5)/focal
            rz=forward[2]+right[2]*rx
            if rz>=0.0:continue
            depth=-eye[2]/rz
            px=eye[0]+depth*(forward[0]+right[0]*rx);py=depth*ry
            if not (-0.97<px<0.97 and -0.94<py<0.94 and depth>0.04):continue
            u=px+1 if px<0 else px
            v=(1-py)/2 if px<0 else (1+py)/2
            if min(u,1-u,abs(u-0.5),v,1-v,abs(v-0.5))<0.075:continue
            i=3*(RES*y+x)
            actual=perspective['authored'][i:i+3]; expected=perspective['reference-linear'][i:i+3]
            assert actual==expected,('near-clip interior probe',x,y,tuple(actual),tuple(expected))
            clip_probes.append([x,y])
    assert len(clip_probes)>=8,clip_probes

    refusals=[]
    def rejects(label,args,out,codes):
        prior=b'keep prior bytes'
        out.write_bytes(prior)
        resp=rozz(binary,args,False)
        assert resp['error']['code'] in codes,(label,resp)
        assert out.read_bytes()==prior,label
        refusals.append([label,resp['error']['code']])
    for stem in ['absent-tangent','bad-sign','mixed-sign']:
        output=work/'preserve.json'
        rejects(stem,['import','--asset',fixture/(stem+'.glb'),'--out',output],output,{'unsupported_texture'})
    for label in ['mask-without-base','blend-mix','uv1','scale','color-only-normal-map','missing-image-index','no-authored-normal']:
        d,b=unpack(fixture/'authored-normal.glb')
        mat=d['materials'][0]
        if label=='mask-without-base':
            mat['alphaMode']='MASK'
            mat['pbrMetallicRoughness'].pop('baseColorTexture')
        if label=='blend-mix':mat['alphaMode']='BLEND'
        if label=='uv1':mat['normalTexture']['texCoord']=1
        if label=='scale':mat['normalTexture']['scale']=2.1
        if label=='color-only-normal-map':
            # Replace its data PNG with a valid RGB8 image whose B channel
            # implies a backward-facing normal outside the documented profile.
            view=d['bufferViews'][d['images'][1]['bufferView']]
            new=png(bytes([128,128,127])*4)
            blob=bytearray(b)
            while len(blob)%4:blob.append(0)
            view['byteOffset']=len(blob);view['byteLength']=len(new)
            blob.extend(new);b=bytes(blob);d['buffers'][0]['byteLength']=len(b)
        if label=='missing-image-index':mat['normalTexture'].pop('index')
        if label=='no-authored-normal':d['meshes'][0]['primitives'][0]['attributes'].pop('NORMAL')
        invalid=work/(label+'.glb')
        make_glb(invalid,d,b)
        dst=work/'preserve.json'
        rejects(label,['import','--asset',invalid,'--out',dst],dst,{'unsupported_texture','invalid_texture'})
    # A normal-only object still cannot be reinterpreted as untextured content.
    d,b=unpack(fixture/'authored-normal.glb')
    d['materials'][0]['pbrMetallicRoughness'].pop('baseColorTexture')
    source=work/'no-base.glb';make_glb(source,d,b)
    path=work/'no-base.json'
    rozz(binary,['import','--asset',source,'--out',path],True)
    j=write_camera(path)
    assert 'base_color_texture' not in j['objects'][0] and 'normal_texture' in j['objects'][0]
    png_path=work/'no-base-cpu.png'
    rozz(binary,['render','--scene',path,'--out',png_path,'--width',RES,'--height',RES],True)
    for ext in ['obj','ply','stl','usda']:
        dst=work/('preserve.'+ext)
        rejects(ext,['export','--scene',path,'--out',dst],dst,{'unsupported_texture_backend','output_format'})
    dst=work/'preserve.png'
    for role,original_input in [('normal-only',path),('opaque-base-and-normal',native)]:
        input_scene=work/('unsupported-gpu-uv-'+role+'.json')
        unsafe=json.loads(original_input.read_text())
        unsafe['objects'][0]['geometry']['uv'][0]=[129.,0.]
        input_scene.write_text(json.dumps(unsafe))
        rejects('gpu-render-'+role,
                ['render','--scene',input_scene,'--backend','gpu','--out',dst],dst,{'unsupported_texture_backend'})
        reply=rozz(binary,['bench','--scene',input_scene,'--backend','gpu','--frames','1','--warmup','0'],False)
        assert reply['error']['code']=='unsupported_texture_backend' and 'normal maps' in reply['error']['message'],reply
        refusals.append(['gpu-bench-'+role,reply['error']['code']])
    rejects('trace',['trace','--scene',path,'--out',dst],dst,{'unsupported_texture_backend'})
    bad=work/'bad-frame.json'
    copy=json.loads(native.read_text())
    frame=bytearray(base64.b64decode(copy['objects'][0]['normal_texture']['tangents_f32le']))
    struct.pack_into('<f',frame,12,0.0)
    copy['objects'][0]['normal_texture']['tangents_f32le']=base64.b64encode(frame).decode()
    bad.write_text(json.dumps(copy))
    rejects('native-bad-sign',['render','--scene',bad,'--out',dst],dst,{'unsupported_texture','invalid_texture'})
    command=work/'geometry-change.json'
    old=json.loads(native.read_text())['objects'][0]
    command.write_text(json.dumps({'version':1,'commands':[{'op':'modify_object','id':old['id'],
                   'geometry':{'kind':'box','size':[1,1,1]}}]}))
    new=work/'geometry-shall-not-change.json'
    rejects('geometry-replacement',['apply','--scene',native,'--commands',command,'--out',new],new,{'unsupported_texture'})
    print(json.dumps({'roundtrip':{'glb_sha256':sha(out_glb.read_bytes()),'text_sha256':sha(out_gltf.read_bytes()),
                                  'normal_image_sha256':sha(png(NORMAL)),'compact_exact':True},
                      'pixel_hashes':{k:sha(b) for k,b in captures.items()},'probes':probes,'clip_probes':clip_probes,'refusals':refusals},indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary',type=Path)
    parser.add_argument('--ffmpeg',default='ffmpeg')
    parser.add_argument('--proof-dir',type=Path)
    args=parser.parse_args()
    if args.proof_dir:
        args.proof_dir.mkdir(parents=True,exist_ok=True)
        run_all(args.binary.resolve(),args.ffmpeg,args.proof_dir.resolve())
    else:
        with tempfile.TemporaryDirectory(prefix='rozz-normal-map-oracle-') as td:
            run_all(args.binary.resolve(),args.ffmpeg,Path(td))
