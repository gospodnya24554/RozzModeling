"""Read exact samples from the engine's bounded, opaque PNG capture profile.

This is not a general PNG decoder or an assessment of visual quality. The
CPU encoder emits RGB8; the offscreen GPU encoder emits opaque RGBA8. Both
use noninterlaced scanlines and can write an sRGB chunk before IDAT.
"""

import hashlib
import io
import os
import stat
import struct
import zlib


MAX_FILE_BYTES = 40 * 1024 * 1024
_MAX_SIDE = 4096
_MAX_PIXELS = 4096 * 2160
# The native stream writer emits 4 KiB IDAT chunks, including at max size.
_MAX_CHUNKS = 16_384
_BLOCK = 64 * 1024
_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class PngError(ValueError):
    """The capture is unreadable, malformed, or outside the output profile."""


class _Reader:
    def __init__(self, stream, size):
        self.stream = stream
        self.left = size
        self.digest = hashlib.sha256()

    def take(self, size):
        if size > self.left:
            raise PngError("truncated PNG")
        data = self.stream.read(size)
        if len(data) != size:
            raise PngError("truncated PNG")
        self.left -= size
        self.digest.update(data)
        return data

    def header(self):
        size, tag = struct.unpack(">I4s", self.take(8))
        if size + 4 > self.left:
            raise PngError("truncated PNG chunk")
        return size, tag

    def crc(self, actual):
        if int.from_bytes(self.take(4), "big") != actual:
            raise PngError("PNG chunk CRC mismatch")

    def small_chunk(self, tag, size):
        data = self.take(size)
        self.crc(zlib.crc32(data, zlib.crc32(tag)))
        return data


def _paeth(left, above, corner):
    estimate = left + above - corner
    a, b, c = abs(estimate - left), abs(estimate - above), abs(estimate - corner)
    if a <= b and a <= c:
        return left
    if b <= c:
        return above
    return corner


def _unfilter(method, row, prev, channels):
    if method == 0:
        return
    if method == 1:
        for i in range(channels, len(row)):
            row[i] = (row[i] + row[i - channels]) & 255
    elif method == 2:
        for i, above in enumerate(prev):
            row[i] = (row[i] + above) & 255
    elif method == 3:
        for i, above in enumerate(prev):
            left = row[i - channels] if i >= channels else 0
            row[i] = (row[i] + (left + above) // 2) & 255
    elif method == 4:
        for i, above in enumerate(prev):
            left = row[i - channels] if i >= channels else 0
            corner = prev[i - channels] if i >= channels else 0
            row[i] = (row[i] + _paeth(left, above, corner)) & 255
    else:
        raise PngError("invalid PNG scanline filter")


class _Pixels:
    def __init__(self, width, height, channels, samples):
        self.width = width
        self.channels = channels
        self.samples = samples
        self.srgb_intent = None
        self.stride = 1 + width * channels
        self.expected = height * self.stride
        self.produced = 0
        self.inflater = zlib.decompressobj()
        self.pending = bytearray()
        self.previous = bytearray(self.stride - 1)
        self.digest = hashlib.sha256()
        self.rgb_min = [255, 255, 255]
        self.rgb_max = [0, 0, 0]

    def _rows(self, filtered):
        view = memoryview(filtered)
        offset = 0
        while offset < len(view):
            end = min(len(view), offset + self.stride - len(self.pending))
            self.pending.extend(view[offset:end])
            offset = end
            if len(self.pending) != self.stride:
                continue
            row = self.pending[1:]
            _unfilter(self.pending[0], row, self.previous, self.channels)
            self.pending.clear()
            if self.channels == 4 and row[3::4].count(255) != self.width:
                raise PngError("engine RGBA PNG must be opaque")
            self.digest.update(row)
            if self.samples is not None:
                self.samples.extend(row)
            for c in range(3):
                channel = row[c::self.channels]
                self.rgb_min[c] = min(self.rgb_min[c], min(channel))
                self.rgb_max[c] = max(self.rgb_max[c], max(channel))
            self.previous = row

    def idat(self, payload):
        if self.inflater.eof and payload:
            raise PngError("extra compressed bytes after the PNG zlib stream")
        while payload:
            self._inflate(payload)
            payload = self.inflater.unconsumed_tail

    def _inflate(self, payload):
        # Permit one extra output byte to detect overflow, not to decode it.
        # Never use unbounded decompress() or flush().
        limit = min(_BLOCK, self.expected - self.produced + 1)
        try:
            filtered = self.inflater.decompress(payload, limit)
        except zlib.error as exc:
            raise PngError("invalid PNG zlib stream") from exc
        tail = self.inflater.unconsumed_tail
        if self.inflater.unused_data or (self.inflater.eof and tail):
            raise PngError("extra compressed bytes after the PNG zlib stream")
        if payload and not filtered and len(tail) == len(payload):
            raise PngError("PNG zlib stream made no progress")
        self.produced += len(filtered)
        if self.produced > self.expected:
            raise PngError("PNG zlib stream exceeds the expected scanline size")
        self._rows(filtered)
        return len(filtered)

    def finish(self):
        # At a block boundary zlib can have pending output with no input tail.
        while not self.inflater.eof and self._inflate(b""):
            pass
        if not self.inflater.eof or self.produced != self.expected or self.pending:
            raise PngError("incomplete PNG zlib stream or scanlines")


def _decode(reader, width, height, samples=None):
    if reader.take(len(_SIGNATURE)) != _SIGNATURE:
        raise PngError("invalid PNG signature")
    if reader.header() != (13, b"IHDR"):
        raise PngError("PNG must start with one 13-byte IHDR")
    w, h, depth, kind, compression, filters, interlace = struct.unpack(
        ">IIBBBBB", reader.small_chunk(b"IHDR", 13)
    )
    if (w, h) != (width, height):
        raise PngError("PNG dimensions do not match the requested frame")
    if depth != 8 or kind not in (2, 6) or any((compression, filters, interlace)):
        raise PngError("PNG must be noninterlaced RGB8 or opaque RGBA8")
    if samples is not None and kind != 2:
        raise PngError("paired CPU reference PNG must be RGB8")
    pixels = _Pixels(width, height, 3 if kind == 2 else 4, samples)
    saw_srgb = saw_idat = False
    for _ in range(_MAX_CHUNKS - 1):
        left, tag = reader.header()
        if tag == b"sRGB":
            if saw_srgb or saw_idat or left != 1:
                raise PngError("invalid or misplaced PNG sRGB chunk")
            pixels.srgb_intent = reader.small_chunk(tag, left)[0]
            if pixels.srgb_intent > 3:
                raise PngError("invalid or misplaced PNG sRGB chunk")
            saw_srgb = True
        elif tag == b"IDAT":
            saw_idat = True
            crc = zlib.crc32(tag)
            while left:
                part = reader.take(min(left, _BLOCK))
                left -= len(part)
                crc = zlib.crc32(part, crc)
                pixels.idat(part)
            reader.crc(crc)
        elif tag == b"IEND":
            if not saw_idat or left:
                raise PngError("invalid or misplaced PNG IEND")
            reader.small_chunk(tag, 0)
            if reader.left:
                raise PngError("bytes after PNG IEND")
            pixels.finish()
            return pixels
        else:
            # The engine writes no palette, transparency, animation or
            # general metadata chunks. Refuse them rather than ignore their
            # possible effects on the meaning of the recorded pixels.
            raise PngError("chunk outside the engine PNG output profile")
    raise PngError("PNG chunk count exceeds the capture limit")


def _stamp(meta):
    return meta.st_dev, meta.st_ino, meta.st_size, meta.st_mtime_ns, meta.st_ctime_ns


def inspect_png(path, width, height) -> dict:
    """Validate a captured frame and report exact PNG/sample hashes and RGB bounds.

    A uniform frame is valid but reports ``nonuniform=False``. The PNG has no
    depth plane, so ``depth_sha256`` is always None. No color conversion is
    performed before hashing the reconstructed samples.
    """
    if (type(width) is not int or type(height) is not int
            or not 1 <= width <= _MAX_SIDE or not 1 <= height <= _MAX_SIDE
            or width * height > _MAX_PIXELS):
        raise PngError("requested PNG dimensions exceed the capture limits")
    flags = getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        leaf = os.lstat(path)
        if not stat.S_ISREG(leaf.st_mode):
            raise PngError("capture PNG must be a regular file")
        with open(path, "rb", buffering=0,
                  opener=lambda name, mode: os.open(name, mode | flags)) as stream:
            meta = os.fstat(stream.fileno())
            if not stat.S_ISREG(meta.st_mode) or _stamp(leaf) != _stamp(meta):
                raise PngError("capture PNG changed while opening")
            if meta.st_size > MAX_FILE_BYTES:
                raise PngError("capture PNG exceeds the file size limit")
            reader = _Reader(stream, meta.st_size)
            pixels = _decode(reader, width, height)
            if (_stamp(meta) != _stamp(os.fstat(stream.fileno()))
                    or _stamp(meta) != _stamp(os.lstat(path))):
                raise PngError("capture PNG changed while reading")
    except OSError as exc:
        raise PngError(f"cannot read capture PNG: {exc.strerror or exc}") from exc
    return _info(reader, pixels, width, height, meta.st_size)


def _info(reader, pixels, width, height, size):
    return {
        "width": width,
        "height": height,
        "channels": pixels.channels,
        "png_bytes": size,
        "png_sha256": reader.digest.hexdigest(),
        "pixel_sha256": pixels.digest.hexdigest(),
        "rgb_min": pixels.rgb_min,
        "rgb_max": pixels.rgb_max,
        "nonuniform": pixels.rgb_min != pixels.rgb_max,
        "depth_sha256": None,
    }


def decoded_reference_rgb(blob, width, height):
    """Decode a hash-checked immutable native CPU reference PNG snapshot.

    Limit the retained rows to the same 262144-pixel RGB8 reference workload;
    ordinary inspect_png still streams its broader opaque RGB/RGBA profile.
    """
    if (type(blob) is not bytes or not 0 < len(blob) <= 2 * 1024 * 1024
            or type(width) is not int or type(height) is not int
            or not 32 <= width <= 1024 or not 32 <= height <= 1024 or width * height > 262144):
        raise PngError("paired CPU reference PNG exceeds its capture limits")
    reader = _Reader(io.BytesIO(blob), len(blob))
    samples = bytearray()
    pixels = _decode(reader, width, height, samples)
    return _info(reader, pixels, width, height, len(blob)), bytes(samples), pixels.srgb_intent
