#!/usr/bin/env python3
"""Independently generate PNGs, test reverse conversion and optionally cross-check Khronos ktx."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import zlib

PNG = b"\x89PNG\r\n\x1a\n"
KTX2 = b"\xabKTX 20\xbb\r\n\x1a\n"
CHRM = (31270, 32900, 64000, 33000, 30000, 60000, 15000, 6000)
COLORS = [(b"sRGB", b"\x00"), (b"gAMA", struct.pack(">I", 45455)), (b"cHRM", struct.pack(">8I", *CHRM))]
SHAPE = (5, 5)
RAW = bytes(byte for i in range(25)
            for byte in ((17 + 59*i) % 256, (41 + 73*i) % 256, (9 + 37*i) % 256,
                         (0, 1, 127, 254, 255)[i % 5]))

def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind+data))

def paeth(a, b, c):
    pred = a + b - c
    return min((a, b, c), key=lambda x: abs(x-pred))

def filtered(raw, channels, filters, width=SHAPE[0]):
    rowbytes = width * channels
    upper = bytes(rowbytes)
    for y, f in enumerate(filters):
        row = raw[y*rowbytes:(y+1)*rowbytes]
        yield bytes([f])
        for i, sample in enumerate(row):
            a = row[i-channels] if i >= channels else 0
            b = upper[i]
            c = upper[i-channels] if i >= channels else 0
            yield bytes([(sample-(0, a, b, (a+b)//2, paeth(a,b,c))[f]) % 256])
        upper = row

def png(color=6, colors=COLORS, data=None, shape=SHAPE, depth=8, interlace=0,
        before=(), after=(), bad_crc=None, end=True):
    ihdr = struct.pack(">IIBBBBB", *shape, depth, color, 0, 0, interlace)
    if data is None:
        n = {0:1,2:3,3:1,4:2,6:4}[color]
        raw = RAW if n==4 else bytes(RAW[i] for i in range(len(RAW)) if i%4<n)
        data = zlib.compress(b''.join(filtered(raw, n, range(5))))
    mid = len(data)//2
    chunks = [(b"IHDR", ihdr), *colors, *before, (b"IDAT", data[:mid]), (b"IDAT", data[mid:]), *after]
    if end:
        chunks.append((b"IEND", b""))
    output=bytearray(PNG)
    for kind, value in chunks:
        block = chunk(kind, value)
        if kind == bad_crc:
            block = block[:-1] + bytes([block[-1] ^ 1])
            bad_crc = None
        output.extend(block)
    return bytes(output)

def compare_official(raw, khronos, root, ktx2, rgba, stem):
    if not khronos:
        return
    subprocess.run([str(khronos), 'validate', '--warnings-as-errors', str(ktx2)], check=True, timeout=15)
    extracted = root / f'{stem}-official.rgba'
    subprocess.run([str(khronos), 'extract', '--raw', '--level', '0', str(ktx2), str(extracted)],
                   check=True, timeout=15)
    assert extracted.read_bytes() == rgba, 'official KTX decode differs'
    ktx_reference = root / f'{stem}-official.ktx2'
    pixels = root / f'{stem}-input.rgba'
    pixels.write_bytes(rgba)
    subprocess.run([str(khronos), 'create', '--raw', '--format', 'R8G8B8A8_SRGB',
                    '--width', '5', '--height', '5', '--assign-tf', 'srgb',
                    '--assign-primaries', 'bt709', '--assign-texcoord-origin', 'top-left',
                    str(pixels), str(ktx_reference)], check=True, timeout=15)
    reference = ktx_reference.read_bytes()
    own_offset, own_size = struct.unpack_from('<II',raw,48)
    ref_offset, ref_size = struct.unpack_from('<II',reference,48)
    assert (own_size,raw[own_offset:own_offset+own_size])==(ref_size,reference[ref_offset:ref_offset+ref_size])
    print(stem, 'official raw SHA256', hashlib.sha256(extracted.read_bytes()).hexdigest())

def verify(exe, khronos, root):
    src, dst = root/'image source.PNG', root/'single level.KTX2'
    back = root/'reverse again.png'
    count=0
    def run(args, error=None):
        nonlocal count
        p=subprocess.run([str(exe),'texture-convert',*map(str,args)],capture_output=True,timeout=12)
        if error:
            assert p.returncode != 0 and not p.stdout, (args,p)
            msg=json.loads(p.stderr)
            assert msg['error']['code']==error and not msg['ok'], (error,msg)
        else:
            assert p.returncode==0 and not p.stderr, (args,p)
            msg=json.loads(p.stdout)
            assert msg['ok']
        count+=1
        return msg
    rgba_rgb = bytes(255 if n%4==3 else x for n,x in enumerate(RAW))
    for mode, rgba, ancillary, intent, label in [
        (6,RAW,COLORS,0,'RGBA8'),
        (2,rgba_rgb,[(b"sRGB",b"\x01")],1,'RGB8'),
    ]:
        payload=png(color=mode,colors=ancillary)
        src.write_bytes(payload)
        report=run(['--asset',src,'--out',dst])
        assert report['source_format']==f'sRGB {label} PNG'
        assert report['width']==5 and report['height']==5 and report['source_orientation']=='rd'
        assert report['source_rendering_intent']==intent and report['copies_png_metadata_to_ktx2'] is False
        assert report['authored_mips']==[{'level':0,'width':5,'height':5}]
        raw=dst.read_bytes()
        assert raw[:12]==KTX2 and struct.unpack_from('<9I',raw,12)==(43,1,5,5,0,0,1,1,0)
        offset,length,last=struct.unpack_from('<QQQ',raw,80)
        assert length==last==len(rgba) and raw[offset:]==rgba
        assert b'KTXorientation\x00rd\x00' in raw[104:offset]
        compare_official(raw,khronos,root,dst,rgba,label)
        assert src.read_bytes()==payload
        run(['--asset',dst,'--out',back])
        # Reversal should change only the representation, not one channel.
        from verify_texture_convert import read_rgbapng
        assert read_rgbapng(back.read_bytes()) == (SHAPE,rgba)
    # One-pixel rows use equal RGB+filter and final RGBA byte budgets. Test
    # backward expansion here to detect an off-by-one or overwritten row.
    skinny_rgb=bytes((i*17)%256 for i in range(15))
    skinny_rgba=b''.join(skinny_rgb[i:i+3]+b'\xff' for i in range(0,15,3))
    skinny=zlib.compress(b''.join(filtered(skinny_rgb,3,range(5),width=1)))
    src.write_bytes(png(color=2,shape=(1,5),data=skinny))
    r=run(['--asset',src,'--out',dst])
    assert (r['width'],r['height'])==(1,5)
    blob=dst.read_bytes()
    assert blob[struct.unpack_from('<Q',blob,80)[0]:] == skinny_rgba
    sentinel=b'prior output'
    def reject(payload, code, extras=()):
        src.write_bytes(payload)
        dst.write_bytes(sentinel)
        run(['--asset',src,'--out',dst,*extras],code)
        assert dst.read_bytes()==sentinel
    reject(png(), 'usage', ('--mip','0'))
    reject(png(), 'usage', ('--mip','1'))
    reject(png(colors=[]), 'png_unsupported')
    reject(png(color=2,before=[(b'tRNS',bytes(6))]), 'png_unsupported')
    reject(png(colors=COLORS[1:]), 'png_unsupported')
    reject(png(colors=[COLORS[0],(b"gAMA",struct.pack(">I",100000))]), 'png_unsupported')
    reject(png(colors=[COLORS[0],(b"cHRM",struct.pack(">8I",34000,*CHRM[1:]))]), 'png_unsupported')
    for name,data in [
        (b'iCCP',b'Declined\0\0'+zlib.compress(b'unsupported profile')),
        (b'cICP',bytes([9,16,0,1])), (b'acTL',struct.pack('>II',1,0)),
        (b'tRNS',bytes(6)), (b'eXIf',b'II*\x00'), (b'iTXt',b'not imported'),
    ]:
        reject(png(before=[(name,data)]), 'png_unsupported')
    reject(png(colors=[(b'sRGB',b'\x04')]), 'png_invalid')
    reject(png(colors=[COLORS[0],COLORS[0]]), 'png_invalid')
    reject(png(colors=[COLORS[0],(b'gAMA',b'\x00')]), 'png_invalid')
    reject(png(after=[COLORS[0]]), 'png_invalid')
    reject(png(bad_crc=b'sRGB'), 'png_invalid')
    reject(png(bad_crc=b'IDAT'), 'png_invalid')
    reject(png(bad_crc=b'IEND'), 'png_invalid')
    short=zlib.compress(b'\x00' * (SHAPE[0]*4+1))
    reject(png(data=short), 'png_invalid')
    bad_adler=bytearray(zlib.compress(b''.join(filtered(RAW,4,range(5)))))
    bad_adler[-1] ^= 1
    reject(png(data=bad_adler), 'png_invalid')
    reject(png(data=zlib.compress(b''.join(filtered(RAW,4,range(5))) + b'\x00')), 'png_invalid')
    reject(png(end=False), 'png_invalid')
    reject(png()+b'\x00', 'png_invalid')
    reject(png(shape=(0,5)), 'png_invalid')
    reject(png(shape=(1025,1)), 'input_too_large')
    reject(bytes(2*1024*1024+1), 'input_too_large')
    reject(png(shape=(513,512)), 'input_too_large')
    reject(png(depth=16), 'png_unsupported')
    reject(png(color=3,before=[(b'PLTE',b'\x00\x00\x00')]), 'png_unsupported')
    reject(png(interlace=1), 'png_unsupported')
    invalid=bytearray(b''.join(filtered(RAW,4,range(5))))
    invalid[0] = 5
    reject(png(data=zlib.compress(invalid)), 'png_invalid')
    src.write_bytes(png())
    for out in [root/'missing',root/'wrong.jpg',root/'another.png']:
        run(['--asset',src,'--out',out], 'output_format')
        assert not out.exists()
    run(['--asset',src,'--out',src],'output_conflict')
    assert src.read_bytes()==png()
    if os.name!='nt':
        hardlink=root/'alias.ktx2'
        os.link(src,hardlink)
        run(['--asset',src,'--out',hardlink], 'output_conflict')
        hardlink.unlink()
        hardlink.symlink_to(src)
        run(['--asset',src,'--out',hardlink], 'output_conflict')
        assert hardlink.is_symlink() and src.read_bytes()==png()
    assert not list(root.glob('.rozz-*.tmp'))
    print(f'{count} PNG→KTX2 checks passed; complete inverse mips decoded with exact RGBA bytes.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('binary',type=Path)
    p.add_argument('--khronos',type=Path)
    o=p.parse_args()
    with tempfile.TemporaryDirectory(prefix='rozz-png-into-ktx2-') as path:
        verify(o.binary.resolve(),o.khronos.resolve() if o.khronos else None, Path(path))
