#!/usr/bin/env python3
"""Independent non-render readback of stock garment opt-in and legacy GLBs."""
import argparse
import base64
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import zlib

RZV_SHA='e560cdbb14c3196712f6dc1c88fd929d61b00e160dfcfa4bc6d1cf037a2874f2'
GEOMETRY_SHA='6bdbbf17e8140d2ff8c23fd057ba661bafdbda9b70bab359b6bf0452a4497bdd'
OLD_SHA='04e115144219c3666c1b16b9fc1b5d9609d7d0605709fa22ef719cab4e10f4c3'
FLAG='--stock-athletic-top'
ACTOR='adult_manikin'
LIMIT=8*1024*1024
ROOT=Path(__file__).resolve().parents[1]
STOCK_KEYS={'walk':70,'run':47}
FIELDS=(('POSITION',5126,'VEC3',0),('NORMAL',5126,'VEC3',12),
        ('JOINTS_0',5121,'VEC4',24),('WEIGHTS_0',5126,'VEC4',28))
SIZES={5121:1,5123:2,5125:4,5126:4}
SLOTS={'SCALAR':1,'VEC3':3,'VEC4':4,'MAT4':16}


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def emit(**v):
    print(json.dumps(v,sort_keys=True),flush=True)


class Glb:
    def __init__(self,source):
        with source.open('rb') as f:
            self.raw=f.read(LIMIT+1)
        assert 28<=len(self.raw)<=LIMIT
        magic,ver,total,jlen,jtype=struct.unpack_from('<4sIII4s',self.raw)
        assert (magic,ver,total,jtype)==(b'glTF',2,len(self.raw),b'JSON') and jlen%4==0
        assert 20+jlen+8<=len(self.raw)
        self.doc=json.loads(self.raw[20:20+jlen])
        n,ty=struct.unpack_from('<I4s',self.raw,20+jlen)
        assert ty==b'BIN\0' and 28+jlen+n==len(self.raw) and n%4==0
        self.chunk=self.raw[28+jlen:]
        assert self.doc['asset']['version']=='2.0'
        assert self.doc['buffers']==[{'byteLength':len(self.chunk)}]

    def info(self,i):
        a=self.doc['accessors'][i]
        view=self.doc['bufferViews'][a['bufferView']]
        size=SIZES[a['componentType']]*SLOTS[a['type']]
        base=view.get('byteOffset',0)
        off=a.get('byteOffset',0)
        stride=view.get('byteStride',size)
        count=a['count']
        assert view['buffer']==0 and 'sparse' not in a and not a.get('normalized',False)
        assert 0<=off and 0<=base and base+view['byteLength']<=len(self.chunk)
        assert count>0 and size<=stride and off+(count-1)*stride+size<=view['byteLength']
        assert (base+off)%SIZES[a['componentType']]==0
        return a,view,base+off,stride,size,count

    def bytes(self,i):
        a,view,at,stride,size,n=self.info(i)
        if stride==size:
            return self.chunk[at:at+n*size]
        return b''.join(self.chunk[at+k*stride:at+k*stride+size] for k in range(n))


def expanded(data,width,larger):
    return b''.join(int.from_bytes(data[i:i+width],'little').to_bytes(larger,'little')
                    for i in range(0,len(data),width))


def verify_pair(old,new,asset):
    b,d=old.doc,new.doc
    for k in ('asset','scene','scenes','nodes','skins','animations'):
        assert b[k]==d[k],f'stock {k} changed'
    assert d['nodes'][0]['mesh']==0 and d['nodes'][0]['skin']==0 and len(d['skins'])==1
    assert len(d['skins'][0]['joints'])==163 and len(d['nodes'])==164
    assert set(d['skins'][0]['joints'])==set(range(1,164))
    assert len(d['meshes'])==len(b['meshes'])==1
    assert len(b['meshes'][0]['primitives'])==1 and len(d['meshes'][0]['primitives'])==2
    assert d['meshes'][0]['primitives'][0]==b['meshes'][0]['primitives'][0]
    assert d['meshes'][0]['name']==b['meshes'][0]['name']
    assert d['accessors'][:len(b['accessors'])]==b['accessors']
    assert d['bufferViews'][:len(b['bufferViews'])]==b['bufferViews']
    assert len(d['accessors'])==len(b['accessors'])+5 and len(d['bufferViews'])==len(b['bufferViews'])+2
    for i in range(len(b['accessors'])):
        assert old.bytes(i)==new.bytes(i),f'stock accessor bytes {i}'
    assert new.chunk[:len(old.chunk)]==old.chunk,'stock BIN prefix'
    assert new.chunk[len(old.chunk):]==asset[16:],'opt-in output must stream exact RZV1 payload'
    assert len(d['materials'])==2 and d['materials'][0]==b['materials'][0]
    assert not {'images','samplers','textures','extensionsUsed','extensionsRequired'}&d.keys()
    mat=d['materials'][1]
    assert mat['name']=='Stock athletic top' and mat['alphaMode']=='OPAQUE'
    assert set(mat)=={'name','alphaMode','pbrMetallicRoughness'}
    assert set(mat['pbrMetallicRoughness'])=={'baseColorFactor','metallicFactor','roughnessFactor'}
    assert mat['pbrMetallicRoughness']['baseColorFactor'][3]==1.0
    p=d['meshes'][0]['primitives'][1]
    assert set(p)=={'mode','material','indices','attributes'} and p['mode']==4 and p['material']==1
    assert set(p['attributes'])=={s[0] for s in FIELDS}
    decoded={}
    for k,component,ty,offset in FIELDS:
        j=p['attributes'][k]
        a,v,start,stride,size,n=new.info(j)
        assert (a['componentType'],a['type'],n)==(component,ty,1118)
        assert (v['target'],v['byteOffset'],stride,start)==(34962,len(old.chunk),44,len(old.chunk)+offset)
        decoded[k]=new.bytes(j)
    pi=p['attributes']['POSITION']
    encoded=list(struct.iter_unpack('<3f',decoded['POSITION']))
    assert struct.pack('<3f',*d['accessors'][pi]['min'])==struct.pack('<3f',*map(min,zip(*encoded)))
    assert struct.pack('<3f',*d['accessors'][pi]['max'])==struct.pack('<3f',*map(max,zip(*encoded)))
    a,v,start,stride,size,n=new.info(p['indices'])
    assert (a['componentType'],a['type'],v['target'],start,stride,size,n)==(5123,'SCALAR',34963,
                 len(old.chunk)+49_192,2,2,6180)
    ix=new.bytes(p['indices'])
    assert sha(decoded['POSITION']+expanded(ix,2,4)+expanded(decoded['JOINTS_0'],1,2)+decoded['WEIGHTS_0'])==GEOMETRY_SHA
    top_crc=struct.unpack_from('<I',asset,12)[0]
    assert top_crc==zlib.crc32(new.chunk[len(old.chunk):])&0xffffffff
    return {'legacy_bin_bytes':len(old.chunk),'cloth_bin_bytes':61_552,'original_accessors':len(b['accessors']),
            'cloth_geometry_sha256':GEOMETRY_SHA}


def call(exe,args,room):
    return subprocess.run([str(exe),*args],cwd=room,capture_output=True,timeout=25,
                          env={**os.environ,'RAYON_NUM_THREADS':'1'},check=False)


def succeed(exe,args,room):
    r=call(exe,args,room)
    assert r.returncode==0 and not r.stderr,(args,r.stderr)
    out=json.loads(r.stdout)
    assert out['ok'] is True
    return out


def export_args(scene='stock.json',clip='walk',actor=ACTOR):
    return ['export-animation','--scene',scene,'--actor',actor,'--clip',clip,'--fps','60']


def refuse(exe,room,args,kind,path,suffix='.glb'):
    existed=room/f'sentinel{suffix}'
    absent=room/f'absent{suffix}'
    keep=b'caller previous output\n'
    existed.write_bytes(keep)
    for dest in (existed,absent):
        before=sorted(x.name for x in room.iterdir())
        r=call(exe,[*args,'--out',dest.name],room)
        assert r.returncode!=0 and not r.stdout,(args,r.stdout,r.stderr)
        diag=json.loads(r.stderr)['error']
        assert (diag['code'],diag['path'])==(kind,path),(args,diag)
        assert existed.read_bytes()==keep and not absent.exists()
        assert before==sorted(x.name for x in room.iterdir())
    existed.unlink()


def scene_fixture(room):
    p=ROOT/'examples'/'human.scene.json'
    data=p.read_bytes(); (room/'stock.json').write_bytes(data)
    return sha(data)


def write_variant(room,name,route,key,value):
    d=json.loads((room/'stock.json').read_text())
    q=d
    for k in route:
        q=q[k]
    q[key]=value
    (room/name).write_text(json.dumps(d))


def png_pixel():
    def ch(name,data):
        return struct.pack('>I',len(data))+name+data+struct.pack('>I',zlib.crc32(name+data)&0xffffffff)
    return b'\x89PNG\r\n\x1a\n'+ch(b'IHDR',struct.pack('>IIBBBBB',1,1,8,2,0,0,0))+ch(b'IDAT',zlib.compress(b'\0\x40\x50\x60'))+ch(b'IEND',b'')


def negatives(exe,room):
    g=export_args()+[FLAG]
    genome=('objects',0,'geometry')
    obj=('objects',0)
    for s,k,v in (('morph.json','height',1.7600002),('moved.json','position',[0.,1e-7,0.]),
                  ('bent.json','point_bend',{'id':'nose','space':'object_local_m','anchor_m':[0,1.63,.03],'axis':[0,1,0],
                    'radius_m':.045,'angle_deg':0,'falloff':'quartic_sphere'}),
                  ('pose.json','joint_pose',{'joint':'lowerarm01.R','axis':[0,0,1],'angle_deg':0,'base_clip':'walk','base_seconds':.12}),
                  ('custom.json','custom_joint',{'id':'demo_forearm_leaf','profile':'stock_weighted_leaf_v1','parent':'lowerarm02.R',
                    'triangle_index':7217,'barycentric':[.48152469947719395,.2611103980192575,.2573649025035485],
                    'radius_m':.028,'axis':'x','angle_deg':10})):
        write_variant(room,s,obj if k=='position' else genome,k,v)
        refuse(exe,room,export_args(scene=s)+[FLAG],'stock_garment_profile',ACTOR)
    textured=json.loads((room/'stock.json').read_text())
    textured['images']=[base64.b64encode(png_pixel()).decode()]
    textured['objects'][0]['base_color_texture']={'image':0,'alpha_factor':1.}
    (room/'textured.json').write_text(json.dumps(textured))
    refuse(exe,room,export_args(scene='textured.json')+[FLAG],'unsupported_texture','objects[0]')
    for actor in ('Adult_manikin','studio_ground','missing'):
        refuse(exe,room,export_args(actor=actor)+[FLAG],'not_human','actor')
    for clip in ('wave','jaw','idle'):
        refuse(exe,room,export_args(clip=clip)+[FLAG],'stock_garment_profile',FLAG)
    for at in [1,3,5,7]:
        refuse(exe,room,g[:at]+g[at+2:],'stock_garment_profile',FLAG)
    wrong_rate=g.copy();wrong_rate[8]='30'
    refuse(exe,room,wrong_rate,'stock_garment_profile',FLAG)
    for extra in (['--commands','not-read.json'],['--script','not-read.rozz'],['--preset','human'],
                  ['--custom-wave-export','leaf'],['--wave-arm-mode','forearm'],['--saved-joint-pose'],
                  ['--custom-joint-pose','leaf'],['--bake-point-bend','nose']):
        refuse(exe,room,g+extra,'stock_garment_profile',FLAG)
    for suffix in ('','.gltf','.OBJ','.PNG'):
        refuse(exe,room,g,'output_format','--out',suffix)
    if os.name=='posix':
        target=room/'foreign.prior'; target.write_bytes(b'do not follow')
        link=room/'linked.glb'; link.symlink_to(target.name)
        r=call(exe,g+['--out',link.name],room)
        assert r.returncode!=0 and json.loads(r.stderr)['error']['code']=='output_io'
        assert link.is_symlink() and target.read_bytes()==b'do not follow'
    emit(native_refusal_matrix='existing and absent outputs checked for every gated case',
         old_actor_case_tested=True,incompatible_modes_and_actual_source_controls_tested=True)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--old',type=Path,required=True)
    a.add_argument('--new',type=Path,required=True)
    a.add_argument('--proof-dir',type=Path,required=True)
    a.add_argument('--red-only',action='store_true',help='confirm the old binary lacks the exact new route')
    c=a.parse_args()
    old,new,room=c.old.resolve(),c.new.resolve(),c.proof_dir.resolve()
    assert sha(old.read_bytes())==OLD_SHA
    room.mkdir(mode=0o700)
    source=scene_fixture(room)
    if c.red_only:
        refuse(old,room,export_args()+[FLAG],'usage',FLAG)
        emit(negative='issued R84 rejects opt-in before writing')
        return 0
    asset=(ROOT/'assets'/'stock-athletic-top.rzv').read_bytes()
    assert len(asset)==61_568 and sha(asset)==RZV_SHA
    for action,n in STOCK_KEYS.items():
        args=export_args(clip=action)
        b=f'old-{action}.glb'; l=f'legacy-{action}.glb'; t=f'clothed-{action}.glb'
        expect=succeed(old,args+['--out',b],room)
        plain=succeed(new,args+['--out',l],room)
        assert not ('garment' in expect or 'garment' in plain)
        assert (room/b).read_bytes()==(room/l).read_bytes()
        actual=succeed(new,args+[FLAG,'--out',t],room)
        assert (actual['clip'].lower(),actual['fps'],actual['keys'],actual['joints'])==(action,60,n,163)
        assert actual['garment']==dict(profile='stock_athletic_top_v1',vertices=1118,triangles=2060,alpha_mode='OPAQUE')
        assert actual['scope']=='stock_athletic_top_glb'
        emit(clip=action,legacy_entire_GLB_identical=True,
             exact_readback=verify_pair(Glb(room/b),Glb(room/t),asset),clothed_file_sha256=sha((room/t).read_bytes()))
    for action in ('wave','jaw','idle'):
        args=export_args(clip=action)[:-2]
        x=f'old-{action}.glb'; y=f'legacy-{action}.glb'
        succeed(old,args+['--out',x],room);succeed(new,args+['--out',y],room)
        assert (room/x).read_bytes()==(room/y).read_bytes()
    negatives(new,room)
    assert sha((room/'stock.json').read_bytes())==source
    emit(legacy_extra_clips=['wave','jaw','idle'], stock_input_unchanged=True, display=False)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
