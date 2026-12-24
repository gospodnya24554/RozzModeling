"""Build a tiny asymmetric uncompressed KTX2 oracle using only Python's stdlib."""
import argparse
import struct
from pathlib import Path

U32 = struct.Struct('<I')
INDEX = struct.Struct('<QQQ')
IDENTIFIER = bytes.fromhex('ab 4b 54 58 20 32 30 bb 0d 0a 1a 0a')
# RGBs and alpha are independent, including nonzero color behind zero alpha.
MIPS = [
    bytes.fromhex('12 34 56 00  aa bb cc 01  ff 0d 42 7f  08 ff 00 fe  1f 2f 3f ff '
                  '10 20 30 40  13 57 9b df  00 00 00 11  22 33 44 55  9c 8b 7a 69 '
                  '01 23 45 67  98 76 54 32  01 f1 7d 88  55 66 77 03  12 34 56 f0'),
    bytes.fromhex('ef dd bb 02  3a b5 71 a5'),
    bytes.fromhex('de ad be 42'),
]

def fixture():
    dfd = struct.pack('<IIHH4B4B8B', 92, 0, 2, 88, 1, 1, 2, 0,
                      0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0)
    for bit_offset, channel in ((0, 0), (8, 1), (16, 2), (24, 31)):
        dfd += struct.pack('<HBBIII', bit_offset, 7, channel, 0, 0, 255)
    index_end = 80 + 3 * INDEX.size
    header = IDENTIFIER + struct.pack('<13I2Q', 43, 1, 5, 3, 0, 0, 1, 3, 0,
                                      index_end, len(dfd), 0, 0, 0, 0)
    image_start = index_end + len(dfd)
    table = [INDEX.pack(image_start + sum(map(len, MIPS[n+1:])), len(image), len(image))
             for n, image in enumerate(MIPS)]
    return header + b''.join(table) + dfd + b''.join(reversed(MIPS))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output', type=Path)
    ap.add_argument('--raw-prefix', type=Path, help='also write each authored raw RGBA level')
    options = ap.parse_args()
    options.output.write_bytes(fixture())
    if options.raw_prefix:
        for n, image in enumerate(MIPS):
            Path(f'{options.raw_prefix}-{n}.rgba').write_bytes(image)
