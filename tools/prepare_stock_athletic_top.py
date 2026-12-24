#!/usr/bin/env python3
"""Offline author/verifier for one immutable stock garment; no Cargo or GLB input."""
import argparse
import hashlib
import os
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import zlib

import numpy as np
import stock_athletic_top_recipe as recipe

BODY_SHA='d1bb1eb0971f2a7ae9ead1ed38f87ba916d2eea65d116e1ae7c8ed84ac5aab59'
RIG_SHA='68a5f31438458d702104fa91e6937150547d3050bdafd7c3afdffc108ab21acc'
GEOMETRY_SHA='6bdbbf17e8140d2ff8c23fd057ba661bafdbda9b70bab359b6bf0452a4497bdd'
STOCK_SHAPE=(1.76,.12,.16,38.)
COUNT,TRIANGLES,JOINTS=1118,2060,163
HEAD=struct.Struct('<4s4HI')
ROW=np.dtype([('p','<f4',(3,)),('n','<f4',(3,)),('j','u1',(4,)),('w','<f4',(4,))],align=False)
LENGTH=HEAD.size+COUNT*ROW.itemsize+TRIANGLES*6
assert HEAD.size==16 and ROW.itemsize==44 and LENGTH==61568


def pinned(path,n,sha,label):
    # A bounded read before trusting even the size in the file's header.
    with path.open('rb') as content:
        blob=content.read(n+1)
    if len(blob)!=n or hashlib.sha256(blob).hexdigest()!=sha:
        raise ValueError(f'{label} fingerprint differs from the frozen stock input')
    return blob


def stock(assets):
    body=pinned(assets/'human-body.rzm',240828,BODY_SHA,'stock body')
    rig=pinned(assets/'human-rig.rzg',166566,RIG_SHA,'stock rig')
    nv,nf=struct.unpack_from('<II',body,4)
    nj,nrig=struct.unpack_from('<HI',rig,4)
    if body[:4]!=b'RZM1' or rig[:4]!=b'RZG1' or (nv,nf,nj,nrig)!=(13380,26756,163,13380):
        raise ValueError('unexpected stock body/rig header')
    f32=np.float32
    packed=np.frombuffer(body,dtype='<i2',count=3*nv,offset=12).reshape(-1,3)
    x,y,z=(packed.astype('<f4')*(f32(1.)/f32(32767.))).T
    faces=np.frombuffer(body,dtype='<u2',offset=12+6*nv).reshape(-1,3)
    height,build,shoulder,age=map(f32,STOCK_SHAPE)

    # Deliberately mirror the f32 grouping of character::form_vertex;
    # quantized stock positions and this fixed public stock shape only.
    def bell(a,center,width):
        k=np.minimum(np.abs((a-f32(center))/f32(width)),f32(1.))
        q=f32(1.)-k*k
        return q*q
    torso,pelvis,legs,jaw,collar=(bell(y,c,w) for c,w in ((.635,.24),(.52,.15),(.36,.28),(.88,.08),(.775,.14)))
    maturity=np.clip((age-f32(42.))/f32(38.),f32(-1.),f32(1.))
    side=np.minimum(np.abs(x)*f32(25.),f32(1.))
    xx=(f32(1.)+build*(f32(.14)*torso+f32(.07)*pelvis+f32(.06)*legs)
        +f32(.10)*collar*side*shoulder+f32(.025)*jaw*maturity)
    zz=f32(1.)+build*(f32(.18)*torso+f32(.10)*pelvis+f32(.055)*legs)+f32(.032)*jaw*maturity
    curve=y*y*(f32(.016)*maturity-(y-f32(.56))*f32(.027)*maturity)
    pos=(np.column_stack((x*xx,y,z*zz+curve))*height).astype('f8')

    at=10
    names={}
    parent=[]
    for i in range(nj):
        width=rig[at]
        par=struct.unpack_from('<H',rig,at+1)[0]
        if not (par==65535 if i==0 else par<i):
            raise ValueError('noncanonical stock hierarchy')
        name=rig[at+27:at+27+width].decode('utf-8')
        if not name or name in names:
            raise ValueError('noncanonical stock joint name')
        names[name]=i
        parent.append(par)
        at+=27+width
    if len(rig)-at!=12*nv:
        raise ValueError('invalid stock weight length')
    js=np.ndarray((nv,4),dtype='u1',buffer=rig,offset=at,strides=(12,1)).astype('<u2')
    u16=np.ndarray((nv,4),dtype='<u2',buffer=rig,offset=at+4,strides=(12,2))
    raw=(u16.astype('<f4')/f32(65535.)).astype('f8')
    # Match the released stock bind GLB's normalization, on which the sealed
    # recipe operated. This normalization is of STOCK input, never the result.
    ws=(raw/raw.sum(1,keepdims=True)).astype('<f4')
    js[ws==0.]=0
    arm={}
    for name in 'LR':
        family={names['upperarm01.'+name]}
        for i,p in enumerate(parent):
            if p in family:
                family.add(i)
        arm[name]=(ws*np.isin(js,sorted(family))).sum(1)
    return SimpleNamespace(pos=pos,faces=faces,js=js,ws=ws,arm=arm,joint_names=names)


def weighted_normals(pos,tri):
    x,y,z=pos[tri].astype('f8').transpose(1,0,2)
    face=np.cross(y-x,z-x)
    pile=np.zeros(pos.shape,dtype='f8')
    for corner in range(3):
        np.add.at(pile,tri[:,corner],face)
    length=np.linalg.norm(pile,axis=1)
    if not np.isfinite(length).all() or np.any(length<=1.e-8):
        raise ValueError('a garment vertex has an invalid normal fan')
    return (pile/length[:,None]).astype('<f4')


def sections(b):
    rows=np.frombuffer(b,dtype=ROW,count=COUNT,offset=HEAD.size)
    tri=np.frombuffer(b,dtype='<u2',offset=HEAD.size+COUNT*ROW.itemsize).reshape(-1,3).astype('<i4')
    return rows,tri


def validate_transport(b):
    # Transport validation deliberately does not replace the separate frozen SHA
    # identity proof. A fresh CRC must not allow a malformed field.
    if len(b)!=LENGTH:
        raise ValueError('wrong garment length')
    magic,nv,nt,nj,reserved,crc=HEAD.unpack_from(b)
    if (magic,nv,nt,nj,reserved)!=(b'RZV1',COUNT,TRIANGLES,JOINTS,0):
        raise ValueError('wrong garment header/count')
    if (zlib.crc32(b[HEAD.size:])&0xffffffff)!=crc:
        raise ValueError('wrong garment payload CRC32')
    rows,tri=sections(b)
    p,n,j,w=(rows[k] for k in ('p','n','j','w'))
    if (not np.isfinite(p).all() or np.any(p<[-.20,1.03,-.22]) or np.any(p>[.20,1.52,.10])):
        raise ValueError('nonfinite or out of bounds garment position')
    norm_sq=(n.astype('f8')**2).sum(1)
    if (not np.isfinite(n).all() or np.max(abs(norm_sq-1.))>1.e-4):
        raise ValueError('nonunit garment normal')
    if (not np.isfinite(w).all() or (w<0.).any() or (w>1.).any() or
        np.max(abs(w.astype('f8').sum(1)-1.))>2.e-7 or (j>=JOINTS).any() or ((w==0.)&(j!=0)).any()):
        raise ValueError('invalid garment influence')
    for i in range(4):
        for k in range(i):
            if ((j[:,i]==j[:,k])&(w[:,i]>0.)&(w[:,k]>0.)).any():
                raise ValueError('duplicate active garment influence')
    if tri.max()>=COUNT or np.any(tri==np.roll(tri,1,axis=1)):
        raise ValueError('invalid garment indices')
    a,b,c=p[tri].astype('f8').transpose(1,0,2)
    n2=(np.cross(b-a,c-a)**2).sum(1)
    if (n2<=1.e-14).any():
        raise ValueError('degenerate garment triangle')


def geometry_digest(pos,faces,j,w):
    return hashlib.sha256(pos.astype('<f4').tobytes()+faces.astype('<i4').tobytes()+
        j.astype('<u2').tobytes()+w.astype('<f4').tobytes()).hexdigest()


def identity(b):
    rows,tri=sections(b)
    return geometry_digest(rows['p'],tri,rows['j'],rows['w'])


def author(assets):
    g=recipe.make(stock(assets))
    p,j,w,f=(g[k] for k in ('pos','js','ws','faces'))
    if (len(p),len(f),int(j.max()))!=(COUNT,TRIANGLES,74) or float(g['alpha'])!=1.:
        raise ValueError('prototype bounds do not match the pinned stock garment')
    if geometry_digest(p,f,j,w)!=GEOMETRY_SHA:
        raise ValueError('stock garment geometry/weights fingerprint has drifted')
    rows=np.empty(len(p),dtype=ROW)
    rows['p']=p;rows['n']=weighted_normals(p,f)
    rows['j']=j;rows['w']=w
    payload=rows.tobytes()+f.astype('<u2').tobytes()
    b=HEAD.pack(b'RZV1',COUNT,TRIANGLES,JOINTS,0,zlib.crc32(payload)&0xffffffff)+payload
    validate_transport(b)
    if identity(b)!=GEOMETRY_SHA:
        raise ValueError('packing changed the sampled geometry or its weights')
    return b


def publish(out,b):
    # Preflight before opening even a sibling temporary file.
    validate_transport(b)
    if identity(b)!=GEOMETRY_SHA:
        raise ValueError('garment bytes have wrong geometry fingerprint')
    rows,tri=sections(b)
    if not np.array_equal(rows['n'],weighted_normals(rows['p'],tri)):
        raise ValueError('garment bytes differ from the authored normals')
    stem='.'+out.name+'.'
    temp=None
    try:
        with tempfile.NamedTemporaryFile(dir=out.parent,prefix=stem,delete=False) as new:
            temp=Path(new.name)
            new.write(b)
            new.flush()
            os.fsync(new.fileno())
        os.chmod(temp,0o644)
        os.replace(temp,out)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def main(argv=None):
    root=Path(__file__).resolve().parents[1]
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--assets',type=Path,default=root/'assets',help='folder with the two SHA-pinned project stock assets')
    a.add_argument('--write',type=Path,help='opt in to atomic authoring; default compares to the checked-in asset without writing')
    q=a.parse_args(argv)
    try:
        b=author(q.assets)
        if q.write is not None:
            publish(q.write,b)
        else:
            with (q.assets/'stock-athletic-top.rzv').open('rb') as stored:
                prior=stored.read(LENGTH+1)
            validate_transport(prior)
            if prior!=b:
                raise ValueError('checked-in garment asset differs from the reproducible authoring result')
        print(f'RZV1 {COUNT} vertices/{TRIANGLES} triangles ({len(b)} bytes) crc32={HEAD.unpack_from(b)[-1]:08x}')
        print('packed_sha256',hashlib.sha256(b).hexdigest())
        print('proved_geometry_sha256',identity(b))
    except (OSError,ValueError) as error:
        print(f'stock garment: {error}',file=sys.stderr)
        return 1
    return 0


if __name__=='__main__':
    raise SystemExit(main())
