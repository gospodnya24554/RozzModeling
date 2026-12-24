#!/usr/bin/env python3
"""Write the fixed local RZHF1 source for examples/finite-landmarks.scene.json."""
import argparse
from pathlib import Path
import struct
import zlib


def write_atlas(path):
    n = 16
    xmin, zmin = -4, -3
    x_tiles, z_tiles = 12, 8
    width, height = x_tiles*n+3, z_tiles*n+3
    header = bytearray(64)
    header[:8] = b"RZHF1\0\0\0"
    struct.pack_into("<IIiiIIIf", header, 8, 64, 0, xmin, zmin, x_tiles, z_tiles, n, 1.1)
    struct.pack_into("<I", header, 60, zlib.crc32(header[:60]))
    # New-only publication; no downloads and no inferred input paths.
    with path.open("xb") as file:
        file.write(header)
        for row in range(height):
            z = zmin*n-1+row
            for col in range(0, width, 64):
                data = bytearray(256)
                for i in range(min(64, width-col)):
                    x = xmin*n-1+col+i
                    value = (x*3+z*7) % 19 / 256 + max(24-abs(x+5)-abs(z-3), 0) / 64
                    struct.pack_into("<f", data, 4*i, value)
                file.write(struct.pack("<I", zlib.crc32(data)))
                file.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="new .rzhf file")
    args = parser.parse_args()
    if args.out.suffix.lower() != ".rzhf":
        parser.error("--out must end in .rzhf")
    write_atlas(args.out)
