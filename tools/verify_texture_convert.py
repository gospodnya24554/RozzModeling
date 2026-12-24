#!/usr/bin/env python3
"""Black-box public CLI proof; only Python stdlib, no KTX or PNG SDK."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import zlib

def check(cond, message):
    if not cond:
        raise AssertionError(message)

HASHES = [
    'a261c1320ce13e1e8d9b6b44912a9be5338e92f4b5a8ffc41d3052c17d5bf006',
    '23ca9dcf35679d923735ab11f5189b41c7e4ff3c67ff54afd1937c479f3ead0f',
    'e96ff3ac81516d72c00069ea22e1f36d9838db1fb00b1cf6dd6d77c66c5cbe35',
]
SHAPES = [(5, 3), (2, 1), (1, 1)]

def read_rgbapng(raw):
    # Tiny decoder for our fixed, non-interlaced 8-bit RGBA oracle PNGs only.
    check(raw[:8] == b'\x89PNG\r\n\x1a\n', 'PNG signature')
    pos, chunks = 8, []
    while pos < len(raw):
        n, = struct.unpack_from('>I', raw, pos)
        key = raw[pos+4:pos+8]; data = raw[pos+8:pos+8+n]
        crc, = struct.unpack_from('>I', raw, pos+8+n)
        check(zlib.crc32(key + data) == crc, 'PNG CRC')
        chunks.append((key, data)); pos += n+12
    check(chunks[0][0] == b'IHDR' and chunks[-1] == (b'IEND', b''), 'PNG structure')
    width, height, depth, mode, comp, filter_, interlace = struct.unpack('>IIBBBBB',chunks[0][1])
    check((depth,mode,comp,filter_,interlace)==(8,6,0,0,0), 'not standard RGBA8')
    check([data for k,data in chunks if k == b'sRGB'] == [b'\0'], 'missing/wrong sRGB intent')
    row_size = 4*width; expected = height * (1+row_size)
    d = zlib.decompress(b''.join(v for k,v in chunks if k == b'IDAT'))
    check(len(d)==expected,'scanline size'); prev, output = bytes(row_size), bytearray()
    for y in range(height):
        offset = y*(1+row_size); filter_type=d[offset]; check(filter_type in range(5),'filter')
        row=bytearray(d[offset+1:offset+1+row_size])
        for x in range(row_size):
            left=row[x-4] if x>=4 else 0; upper=prev[x]; diag=prev[x-4] if x>=4 else 0
            p=left+upper-diag; distances=[abs(p-left),abs(p-upper),abs(p-diag)]
            paeth=(left,upper,diag)[distances.index(min(distances))]
            row[x]=(row[x]+(0,left,upper,(left+upper)//2,paeth)[filter_type])&255
        output.extend(row); prev=row
    return (width,height),bytes(output)

def verify(bin_path, work):
    fixtures=Path(__file__).resolve().parents[1]/'tests'/'fixtures'
    src=work/'authored levels.KTX2'
    fixtures_by_orientation=[('ktx2-rgba8-srgb-5x3.ktx2',None),('ktx2-khronos-4.4.2-rgba8-srgb-5x3.ktx2','rd')]
    dst=work/'chosen level.PNG'; original=b'keep preexisting file'; count=0
    def call(argv, code=None):
        nonlocal count
        proc=subprocess.run([str(bin_path),*map(str,argv)],capture_output=True,timeout=15)
        check((proc.returncode==0)==(code is None), f'{argv}: unexpected exit status: {proc.stderr!r}')
        msg=json.loads(proc.stdout if code is None else proc.stderr)
        check(not (proc.stderr if code is None else proc.stdout), 'unexpected extra output')
        check(msg['ok']==(code is None), 'unexpected status')
        if code: check(msg['error']['code']==code, f'expected {code}, got {msg}')
        count+=1
        return msg
    for fixture, orientation in fixtures_by_orientation:
        base=(fixtures/fixture).read_bytes();src.write_bytes(base)
        for n,(w,h) in enumerate(SHAPES):
            msg=call(['texture-convert','--asset',src,'--out',dst]+([] if n==0 else ['--mip',str(n)]))
            check(msg['command']=='texture-convert' and msg['selected_mip']==n, 'selection')
            check(msg['source_orientation']==orientation and msg['source_format']=='VK_FORMAT_R8G8B8A8_SRGB','source metadata')
            check([(m['level'],m['width'],m['height']) for m in msg['authored_mips']]==[(i,*s) for i,s in enumerate(SHAPES)],'mip metadata')
            check((msg['width'],msg['height'])==(w,h),'reported shape')
            shape,rgba=read_rgbapng(dst.read_bytes())
            check(shape==(w,h) and hashlib.sha256(rgba).hexdigest()==HASHES[n], f'level {n}: pixel mismatch')
            check(src.read_bytes()==base,'input file changed')
    def rejects(args,code,tracked=dst):
        tracked.write_bytes(original)
        call(['texture-convert',*args],code)
        check(tracked.read_bytes()==original,'clobbered existing destination')
    data=(fixtures/fixtures_by_orientation[0][0]).read_bytes()
    for field, val, reason in [(44,1,'ktx2_unsupported'),(44,2,'ktx2_unsupported'),(44,3,'ktx2_unsupported'),(12,0,'ktx2_unsupported'),(12,37,'ktx2_unsupported'),(20,2048,'input_too_large'),(40,9,'ktx2_invalid')]:
        b=bytearray(data);struct.pack_into('<I',b,field,val);src.write_bytes(b)
        rejects(['--asset',src,'--out',dst],reason)
    src.write_bytes(data)
    rejects(['--asset',src,'--mip','3','--out',dst],'mip_out_of_range')
    for value in ['-1','1.5','999999999999999999999999999999999999999999']:
        rejects(['--asset',src,'--mip',value,'--out',dst],'usage')
    for bad_arg in ['--script','--commands','--scene','--preset','--width','--asset','--out']:
        rejects(['--asset',src,'--out',dst,bad_arg,'unused'],'usage')
    wrong_source=work/'no.ext';wrong_source.write_bytes(data)
    rejects(['--asset',wrong_source,'--out',dst],'input_format')
    for basename in ['wrong.jpg','wrong']:
        bad=work/basename;rejects(['--asset',src,'--out',bad],'output_format',tracked=bad)
    call(['texture-convert','--asset',src,'--out',src],'output_conflict')
    check(src.read_bytes()==data,'overwrote input')
    src.write_bytes(data[:-1]);rejects(['--asset',src,'--out',dst],'ktx2_invalid')
    src.write_bytes(b'not a texture');rejects(['--asset',src,'--out',dst],'ktx2_invalid')
    src.write_bytes(bytes(2*1024*1024+1));rejects(['--asset',src,'--out',dst],'input_too_large')
    src.write_bytes(data); missing=work/'no-file.ktx2';rejects(['--asset',missing,'--out',dst],'input_io')
    if hasattr(os, 'symlink') and os.name != 'nt':
        alias=work/'alias.png';alias.symlink_to(src);call(['texture-convert','--asset',src,'--out',alias],'output_conflict')
        check(src.read_bytes()==data and alias.is_symlink(),'changed alias')
        hard=work/'hardlink.png';os.link(src,hard);call(['texture-convert','--asset',src,'--out',hard],'output_conflict')
        check(src.read_bytes()==data and hard.read_bytes()==data and os.path.samefile(src,hard),'changed hardlink')
    check(not list(work.glob('.rozz-*.tmp')), 'left temporary output behind')
    print(f'{count} CLI calls passed; 6 color-managed RGBA8 PNGs agree with exact reference pixels; failures preserved existing files.')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('binary',type=Path);options=ap.parse_args()
    with tempfile.TemporaryDirectory(prefix='rozz-ktx2-') as wd: verify(options.binary.resolve(),Path(wd))
