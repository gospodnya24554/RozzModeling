"""Reproducible local R147 native asset-store acceptance; no third-party deps.

python tools/asset_project_witness.py ./rozzmodeling /new/disposable/witness-dir
Optionally pass --baseline /path/to/rozz-R146 for the previous negative control.
The output directory must not already exist. Nothing leaves the computer.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import random
import shutil
import struct
import subprocess
import zlib


def png(width, height, rgb):
    def chunk(tag, b):
        return struct.pack('>I', len(b))+tag+b+struct.pack('>I', zlib.crc32(tag+b))
    stride = width*3
    rows = b''.join(b'\0'+rgb[j:j+stride] for j in range(0,len(rgb),stride))
    return (b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',width,height,8,2,0,0,0))
            +chunk(b'IDAT',zlib.compress(rows,1))+chunk(b'IEND',b''))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('binary',type=Path);p.add_argument('new_output',type=Path);p.add_argument('--baseline',type=Path)
    opts=p.parse_args();binary=opts.binary.resolve(strict=True);old=opts.baseline.resolve(strict=True) if opts.baseline else None
    root=opts.new_output.resolve();root.mkdir();inputs=root/'inputs';inputs.mkdir()
    def call(args,ok=True,exe=binary):
        r=subprocess.run([str(exe),*map(str,args)],cwd=root,capture_output=True,timeout=180,check=False)
        if bool(r.returncode==0)!=ok:raise RuntimeError(' '.join(map(str,args))+': '+(r.stdout+r.stderr).decode(errors='replace'))
        return json.loads(r.stdout if ok else r.stderr)
    material={'base_color':[0.98,0.98,0.98],'roughness':.8,'metallic':0}
    quad={'kind':'mesh','positions':[[-.7,-.85,0],[.7,-.85,0],[.7,.85,0],[-.7,.85,0]],'normals':[[0,0,1]]*4,'uv':[[0,0],[1,0],[1,1],[0,1]],'indices':[0,1,2,0,2,3]}
    camera={'eye':[.0,.07,4.0],'target':[0,0,0],'fov_y_deg':43};light={'direction':[0.09,.15,1],'color':[1,1,1],'intensity':2.8}
    common=png(2,2,bytes([45,183,120,255,90,35,13,22,247,233,251,59]));(inputs/'shared.png').write_bytes(common)
    pack=['asset-project','pack','--out','world.rzassets'];large_png=None;refs={};pages=32;large=19
    for n in range(pages):
        w,h=(1024,640) if n==large else (448,448)
        b=png(w,h,random.Random(777+n).randbytes(3*w*h));(inputs/f'p{n}.png').write_bytes(b)
        if n==large:large_png=b
        objects=[]
        for j in range(13):
            # Two neighboring textured surfaces visible; other authored objects span the world.
            position=[-.74+j*1.48,0,0] if j<2 else [j*2,0,-1]
            objects.append({'id':f'block-{n}-{j}','position':position,'geometry':quad,'material':material,'base_color_texture':{'image':0 if j%2==0 else 1,'alpha_factor':1}})
        scene={'version':1,'camera':camera,'light':light,'objects':objects}
        (inputs/f'p{n}.json').write_text(json.dumps(scene,separators=(',',':')))
        pack.extend(['--scene',f'inputs/p{n}.json','--png',f'inputs/p{n}.png','--png','inputs/shared.png'])
        if n in [0,pages-1,large]:
            scene['images']=[base64.b64encode(x).decode() for x in [b,common]]
            (root/f'inline-{n}.json').write_text(json.dumps(scene,separators=(',',':')))
    if old:
        assert call(pack,False,old)['error']['code']=='usage'
        assert call(['render','--scene','inline-19.json','--out','no.png'],False,old)['ok'] is False
    made=call(pack);assert (made['objects'],made['unique_images'],made['image_refs'],made['pages'])==(416,33,64,32),made
    store=root/'world.rzassets';assert store.stat().st_size==made['file_bytes'];before=hashlib.sha256(store.read_bytes()).hexdigest()
    # The source pathnames disappear before any render/open/replace.
    inputs.rename(root/'withheld')
    info=call(['asset-project','info','--store',store]);assert info['logical_reads']==2 and info['payload_bytes_read']==0
    assert info['catalog_bytes_read']<4096
    def render(scene,out,page=None,exe=binary):
        args=['render','--scene',scene,'--out',out,'--width','176','--height','112'];
        if page is not None:args.extend(['--asset-page',page])
        call(args,exe=exe);return (root/out).read_bytes()
    def probe(n): return call(['asset-project','probe','--store',store,'--page',n])
    for n in [0,pages-1]:
        frame=render('world.rzassets',f'active-{n}.png',None if n==0 else str(n));other=render(f'inline-{n}.json',f'ref-{n}.png',exe=old or binary);assert frame==other
        refs[n]=hashlib.sha256(frame).hexdigest()
    assert refs[0]!=refs[pages-1]
    big=probe(large);assert len(large_png)>1024*1024 and big['active_images']==2 and big['active_objects']==13
    assert big['payload_bytes_read']<store.stat().st_size//3
    bigframe=render('world.rzassets','big.png',str(large));assert hashlib.sha256(bigframe).hexdigest() not in refs.values()
    call(['asset-project','image','--store',store,'--page',large,'--slot',0,'--out','a.png']);assert (root/'a.png').read_bytes()==large_png
    call(['asset-project','extract','--store',store,'--page',large,'--out','large.json'],False);assert not (root/'large.json').exists()
    call(['asset-project','extract','--store',store,'--page',large,'--out','large.rzassets']);assert render('large.rzassets','large-again.png')==bigframe
    call(['asset-project','replace','--store',store,'--page',0,'--scene',f'inline-{pages-1}.json','--out','updated.rzassets']);assert hashlib.sha256(store.read_bytes()).hexdigest()==before
    assert render('updated.rzassets','new-first.png')==(root/f'ref-{pages-1}.png').read_bytes();assert render('updated.rzassets','untouched.png',str(large))==bigframe
    corrupt=root/'damaged.rzassets';shutil.copyfile(store,corrupt)
    with corrupt.open('r+b') as f:
        header=f.read(32);catlen=struct.unpack_from('<I',header,16)[0];f.seek(struct.unpack_from('<Q',header,8)[0]);cat=f.read(catlen);nr=struct.unpack_from('<I',cat)[0];offset=32
        for k in range(nr):
            kind,length,crc=struct.unpack_from('<III',cat,8+12*k)
            if kind==2 and length==len(large_png) and crc==zlib.crc32(large_png): break
            offset+=length
        else:raise AssertionError('large record absent')
        f.seek(offset+100);v=f.read(1);f.seek(offset+100);f.write(bytes([v[0]^1]))
    assert render(corrupt,'safe.png')==(root/'ref-0.png').read_bytes()
    bad=call(['render','--scene',corrupt,'--asset-page',large,'--out','bad.png'],False);assert bad['error']['code']=='asset_format' and not(root/'bad.png').exists()
    result={'large_png_bytes':len(large_png),'large_dimensions':[1024,640],'store_sha256':before,'catalog':info,'first':probe(0),'large':big,'ordinary_png_sha256':refs,'large_png_frame_sha256':hashlib.sha256(bigframe).hexdigest(),'r146_executed':old is not None,'source_names_withheld':True,'unchanged_page_materialized_after_replacing_other':True,'unselected_corrupt_record_isolated':True}
    (root/'receipt.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
