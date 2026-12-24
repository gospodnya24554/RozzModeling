#!/usr/bin/env python3
"""Write local Windows build receipts or verify a received package offline."""
import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
import struct
import tempfile
import unicodedata
import zipfile
import zlib


SCHEMA = "rozz-windows-build-receipt-v1"
INSTALL_SCHEMA = "rozz-windows-install-binding-v1"
TARGETS = ("x86_64-pc-windows-msvc", "x86_64-pc-windows-gnullvm", "x86_64-pc-windows-gnu")
FIELDS = {"schema", "target", "executable_sha256", "source_tree_sha256"}
SOURCE_DIRS = (".github", "assets", "crates", "docs", "examples", "schemas", "sdk", "src", "tests", "tools")
SOURCE_PREFIX = "RozzModeling-source/"
PACKAGE_PREFIX = "RozzModeling/"
REQUIRED_SOURCE = ("Cargo.toml", "Cargo.lock", ".gitignore")
WINDOWS_DEVICE = re.compile(r"(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|COM[1-9¹²³]|LPT[1-9¹²³])")
SHA256 = re.compile(r"[0-9a-f]{64}")
CHUNK = 64 * 1024
MIB = 1024 * 1024
MAX_PACKAGE = 64 * MIB
MAX_SOURCE_ZIP = 16 * MIB
MAX_PACKAGE_CONTENT = 256 * MIB
MAX_SOURCE_CONTENT = 64 * MIB
MAX_MEMBERS = 4096
MAX_DIRECTORY_BYTES = 512 * 1024
MAX_RECEIPT = 4096
MAX_REFERENCE_FILE = 2 * MIB
# This offline checker does not import/run anything from a package or from
# the runner to read its manifest. The test pins these to its seven cases.
REFERENCE_SOURCES = (
    "examples/amberback.scene.json",
    "examples/daylight-bindery.scene.json",
    "examples/dense-forest.scene.json",
    "examples/human.scene.json",
    "examples/island.scene.json",
    "examples/open-sea-dawn.scene.json",
)
REFERENCE_TOOLS = (
    "tools/capture_cli_process.py",
    "tools/reference_scene_manifest.py",
    "tools/reference_scene_png.py",
    "tools/verify_reference_suite.py",
)
ZIP_END = struct.Struct("<4s4H2IH")
LOCAL_HEADER = struct.Struct("<4s2xHH4xIIIHH")


def _generated_source(parts):
    parts = tuple(part.casefold() for part in parts)
    return "__pycache__" in parts or (parts and parts[0] == "crates" and "target" in parts[1:])


def source_paths(root, *, verified=True):
    """The existing package inventory, not every file in the checkout."""
    markdown = (p for p in root.iterdir() if p.name.endswith(".md")) if verified else root.glob("*.md")
    docs = sorted(p for p in markdown if p.is_file())
    paths = docs + [root / x for x in REQUIRED_SOURCE]
    if (root / "LICENSE").is_file():
        paths.append(root / "LICENSE")
    for folder in SOURCE_DIRS:
        directory = root / folder
        if verified and directory.is_symlink():
            raise ValueError(f"linked source directory: {folder}")
        for p in directory.rglob("*"):
            if not _generated_source(p.relative_to(root).parts) and not p.is_symlink() and p.is_file():
                paths.append(p)
    return paths


def _windows_component(part):
    return (
        part not in ("", ".", "..")
        and not part.endswith((".", " "))
        and not any(ord(c) < 32 or c in '<>:"\\|?*' for c in part)
        and not WINDOWS_DEVICE.fullmatch(part.split(".", 1)[0].rstrip(" ").upper())
    )


def _spelling_key(name):
    return unicodedata.normalize("NFC", name).casefold()


def _manifest(root, paths):
    records = {}
    spellings = {}
    for path in paths:
        relative = path.relative_to(root)
        for end, part in enumerate(relative.parts, start=1):
            if not _windows_component(part):
                raise ValueError(f"invalid Windows source path: {relative.as_posix()}")
            prefix = Path(*relative.parts[:end])
            if (root / prefix).is_symlink():
                raise ValueError(f"linked source path: {prefix.as_posix()}")
            spelling = prefix.as_posix()
            key = _spelling_key(spelling)
            previous = spellings.setdefault(key, spelling)
            if previous != spelling:
                raise ValueError(f"colliding Windows source paths: {previous!r} and {spelling!r}")
        name = relative.as_posix()
        if name in records:
            raise ValueError(f"duplicate source path: {name}")
        records[name] = path
    return sorted(records.items())


def _hash_stream(data, capture=None):
    h = hashlib.sha256()
    for block in iter(lambda: data.read(CHUNK), b""):
        h.update(block)
        if capture is not None:
            capture.write(block)
    return h.digest()


def _hash_file(path, capture=None):
    with path.open("rb") as data:
        return _hash_stream(data, capture)


def _source_fingerprint(entries):
    h = hashlib.sha256(b"rozz-source-tree-v1\0")
    for name, digest in entries:
        encoded = name.encode("utf-8")
        h.update(len(encoded).to_bytes(4, "little"))
        h.update(encoded)
        h.update(digest)
    return h.hexdigest()


def source_sha256(root, paths=None, capture=None):
    def entries():
        for name, path in _manifest(root, source_paths(root) if paths is None else paths):
            if capture is None:
                digest = _hash_file(path)
            else:
                with capture.open(SOURCE_PREFIX + name, "w") as copy:
                    digest = _hash_file(path, copy)
            yield name, digest

    return _source_fingerprint(entries())


def _unique_object(pairs):
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("duplicate receipt field")
    return record


def _is_digest(value):
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def _read_receipt(path):
    with path.open("rb") as data:
        return _parse_receipt(data.read(MAX_RECEIPT + 1))


def _parse_receipt(blob):
    if len(blob) > MAX_RECEIPT:
        raise ValueError("receipt exceeds 4096 bytes")
    try:
        receipt = json.loads(blob.decode("utf-8"), object_pairs_hook=_unique_object)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as e:
        raise ValueError("receipt must be a UTF-8 JSON object") from e
    if not isinstance(receipt, dict) or receipt.keys() != FIELDS or receipt["schema"] != SCHEMA:
        raise ValueError("unexpected Windows build receipt schema")
    if receipt["target"] not in TARGETS:
        raise ValueError("unsupported Windows x64 target in receipt")
    if not all(_is_digest(receipt[k]) for k in ("executable_sha256", "source_tree_sha256")):
        raise ValueError("receipt digests must be lowercase SHA-256 hex")
    return receipt


class VerifiedSource:
    def __init__(self, receipt, payload, archive):
        self.receipt = receipt
        self.payload = payload
        self.archive = archive

    def direct_files(self, directory):
        prefix = SOURCE_PREFIX + directory + "/"
        return [name[len(SOURCE_PREFIX):] for name in self.archive.namelist()
                if name.startswith(prefix) and "/" not in name[len(prefix):]]

    def attach_source(self, release, name, attached_as):
        with self.archive.open(SOURCE_PREFIX + name) as source, release.open(attached_as, "w") as out:
            shutil.copyfileobj(source, out, CHUNK)

    def copy_payload(self, release, name):
        self.payload.seek(0)
        with release.open(name, "w") as out:
            shutil.copyfileobj(self.payload, out, CHUNK)


@contextmanager
def prepare_verified_source(root, paths, exe, receipt_path):
    if receipt_path is None:
        yield None
        return
    receipt = _read_receipt(receipt_path)
    if hashlib.sha256(exe).hexdigest() != receipt["executable_sha256"]:
        raise ValueError("executable SHA-256 mismatch")
    # Bound memory and reuse exactly these bytes, including top-level copies;
    # no source input is reopened to produce the verified release payload.
    with ExitStack() as stack:
        # Python 3.10 ZipFile.open needs seekable(); its SpooledTemporaryFile
        # does not expose it even after rolling over to disk. A private binary
        # TemporaryFile preserves the same byte stream without keeping it in RAM.
        payload = stack.enter_context(tempfile.TemporaryFile(mode="w+b"))
        with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED, compresslevel=7) as archive:
            observed = source_sha256(root, paths, archive)
        if observed != receipt["source_tree_sha256"]:
            raise ValueError("source tree SHA-256 mismatch")
        archive = stack.enter_context(zipfile.ZipFile(payload))
        yield VerifiedSource(receipt, payload, archive)


@contextmanager
def _open_canonical_zip(snapshot):
    # Both packager ZIPs are seekable, single-disk and have no end comment.
    # Bound the central-directory read before handing the buffer to zipfile.
    if snapshot.seek(0, io.SEEK_END) < ZIP_END.size:
        raise zipfile.BadZipFile("File is not a zip file")
    footer = snapshot.seek(-ZIP_END.size, io.SEEK_END)
    magic, disk, directory_disk, here, count, size, start, comment = ZIP_END.unpack(snapshot.read(ZIP_END.size))
    if (magic != b"PK\x05\x06" or disk or directory_disk or here != count
            or comment or start + size != footer):
        raise ValueError("unexpected ZIP directory layout")
    if count > MAX_MEMBERS:
        raise ValueError("too many ZIP members")
    if size > MAX_DIRECTORY_BYTES:
        raise ValueError("ZIP directory exceeds 512 KiB")
    with zipfile.ZipFile(snapshot) as archive:
        if len(archive.infolist()) != count:
            raise ValueError("inconsistent ZIP member count")
        yield archive, start


def _copy_bounded(data, snapshot, limit, what, digest=None):
    remaining = limit
    while block := data.read(min(CHUNK, remaining + 1)):
        remaining -= len(block)
        if remaining < 0:
            raise ValueError(f"{what} exceeds {limit // MIB} MiB")
        if digest is not None:
            digest.update(block)
        snapshot.write(block)
    snapshot.seek(0)


def _zip_members(archive, snapshot, directory_start, prefix, content_limit):
    files, spellings, directories = {}, {}, set()
    total_size = 0
    for info in archive.infolist():
        name = info.orig_filename
        parts = name.split("/")
        if (name != info.filename or not name.startswith(prefix) or len(name.encode("utf-8")) > 1024
                or len(parts) > 32 or not all(map(_windows_component, parts))):
            raise ValueError("invalid Windows ZIP path")
        if name in files:
            raise ValueError(f"duplicate ZIP member: {name!r}")
        for end in range(1, len(parts) + 1):
            spelling = "/".join(parts[:end])
            if spellings.setdefault(_spelling_key(spelling), spelling) != spelling:
                raise ValueError(f"colliding Windows ZIP paths: {spelling!r}")
            if end < len(parts):
                directories.add(spelling)
        mode = stat.S_IFMT(info.external_attr >> 16)
        if (mode not in (0, stat.S_IFREG) or info.external_attr & 0x410 or info.extra
                or info.flag_bits & ~0x800 or (not name.isascii() and not info.flag_bits & 0x800)
                or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
            raise ValueError(f"unexpected ZIP member metadata: {name!r}")
        total_size += info.file_size
        if total_size > content_limit:
            raise ValueError("expanded ZIP size exceeds limit")
        files[name] = info
    if files.keys() & directories:
        raise ValueError("ZIP member is both a file and directory")
    next_header = 0
    for name, info in sorted(files.items(), key=lambda pair: pair[1].header_offset):
        # Check every local header, not just those of the three payloads we
        # read. A second, unindexed local entry can otherwise hide an alias.
        if info.header_offset != next_header:
            raise ValueError("unindexed or overlapping local ZIP member")
        snapshot.seek(next_header)
        header = snapshot.read(LOCAL_HEADER.size)
        if len(header) != LOCAL_HEADER.size:
            raise zipfile.BadZipFile("Truncated ZIP local header")
        magic, flags, method, crc, compressed, size, name_size, extra_size = LOCAL_HEADER.unpack(header)
        if (magic != b"PK\x03\x04" or flags != info.flag_bits or method != info.compress_type or extra_size
                or (crc, compressed, size) != (info.CRC, info.compress_size, info.file_size)):
            raise ValueError(f"unexpected ZIP member metadata: {name!r}")
        with archive.open(info):  # zipfile compares the local and central names
            pass
        next_header += LOCAL_HEADER.size + name_size + compressed
    if next_header != directory_start:
        raise ValueError("unindexed or overlapping local ZIP member")
    return files


def _nested_source_fingerprint(archive, snapshot, directory_start, selected=None):
    members = _zip_members(archive, snapshot, directory_start, SOURCE_PREFIX, MAX_SOURCE_CONTENT)
    for name in REQUIRED_SOURCE:
        if SOURCE_PREFIX + name not in members:
            raise ValueError(f"missing source ZIP member: {name}")

    def entries():
        for full_name, info in sorted(members.items()):
            name = full_name[len(SOURCE_PREFIX):]
            parts = name.split("/")
            if not (
                (len(parts) == 1 and (name in REQUIRED_SOURCE or name == "LICENSE" or name.endswith(".md")))
                or (len(parts) > 1 and parts[0] in SOURCE_DIRS and not _generated_source(parts))
            ):
                raise ValueError(f"noncanonical source ZIP member: {name!r}")
            with archive.open(info) as data:
                digest = _hash_stream(data)
            if selected is not None and name in selected:
                if not 0 < info.file_size <= MAX_REFERENCE_FILE:
                    raise ValueError(f"source reference file has an invalid size: {name}")
                selected[name] = {"bytes": info.file_size, "sha256": digest.hex()}
            yield name, digest

    return _source_fingerprint(entries())


def _checked_stat(path, directory, seen=None):
    try:
        info = path.lstat()
    except FileNotFoundError as e:
        raise ValueError(f"missing checked path: {path}") from e
    reparse = getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    if reparse or not kind(info.st_mode):
        raise ValueError(f"expected a regular {'directory' if directory else 'file'} without links or reparse points: {path}")
    if seen is not None:
        stamp = _stat_stamp(info)
        if seen.setdefault(path, (directory, stamp)) != (directory, stamp):
            raise ValueError(f"checked path changed during verification: {path}")
    return info


def _stat_stamp(info):
    return info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _same_open_file(path_info, fd_info):
    if not stat.S_ISREG(fd_info.st_mode) or fd_info.st_size != path_info.st_size:
        return False
    # In particular on Windows, a descriptor need not report the same
    # permission bits, timestamp granularity, or available file IDs as a
    # path lookup. Compare IDs when supplied by both. The full path and FD
    # stamps are each checked via their own API, and bytes by SHA-256.
    if path_info.st_ino and fd_info.st_ino:
        return path_info.st_ino == fd_info.st_ino and (
            not path_info.st_dev or not fd_info.st_dev or path_info.st_dev == fd_info.st_dev
        )
    return True


def _checked_root(path, seen):
    path = Path(path).expanduser().absolute()
    before = _stat_stamp(_checked_stat(path, True))
    root = path.resolve(strict=True)
    if _stat_stamp(_checked_stat(root, True, seen)) != before:
        raise ValueError(f"checked root changed during verification: {path}")
    seen[path] = (True, before)
    return root


def _check_local_file(root, name, expected, seen, role):
    parts = name.split("/")
    path = root
    for part in parts[:-1]:
        path /= part
        _checked_stat(path, True, seen)
    path /= parts[-1]
    info = _checked_stat(path, False, seen)
    if info.st_size != expected["bytes"]:
        raise ValueError(f"{role} file size mismatch: {name}")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    digest, size = hashlib.sha256(), 0
    with os.fdopen(os.open(path, flags), "rb") as data:
        fd_info = os.fstat(data.fileno())
        if not _same_open_file(info, fd_info):
            raise ValueError(f"checked file changed before reading: {path}")
        while block := data.read(min(CHUNK, expected["bytes"] - size + 1)):
            size += len(block)
            if size > expected["bytes"]:
                raise ValueError(f"{role} file size mismatch: {name}")
            digest.update(block)
        if _stat_stamp(os.fstat(data.fileno())) != _stat_stamp(fd_info):
            raise ValueError(f"checked file changed during reading: {path}")
    _checked_stat(path, False, seen)
    if size != expected["bytes"] or digest.hexdigest() != expected["sha256"]:
        raise ValueError(f"{role} file SHA-256 mismatch: {name}")


def _check_install(archive, members, exe_info, receipt_raw, receipt, source, install, runner_root):
    for name in source:
        if source[name] is None:
            raise ValueError(f"missing source reference file: {name}")
    # The outer portable projects must themselves match the hashed source.
    # A trusted package hash only binds the outer bytes; it does not assert
    # that the packager's duplicated projects are internally consistent.
    for name in REFERENCE_SOURCES:
        info = members.get(PACKAGE_PREFIX + name)
        expected = source[name]
        if info is None:
            raise ValueError(f"missing packaged reference scene: {name}")
        if info.file_size != expected["bytes"]:
            raise ValueError(f"packaged reference scene size differs from Source.zip: {name}")
        with archive.open(info) as data:
            if _hash_stream(data).hex() != expected["sha256"]:
                raise ValueError(f"packaged reference scene differs from Source.zip: {name}")

    files = {
        "RozzModeling.exe": {"bytes": exe_info.file_size, "sha256": receipt["executable_sha256"]},
        "BuildReceipt.json": {"bytes": len(receipt_raw), "sha256": hashlib.sha256(receipt_raw).hexdigest()},
        **{name: source[name] for name in REFERENCE_SOURCES},
    }
    if exe_info.file_size == 0:
        raise ValueError("packaged executable is empty")
    seen = {}
    install = _checked_root(install, seen)
    runner_root = _checked_root(runner_root, seen)
    for name, info in files.items():
        _check_local_file(install, name, info, seen, "installed")
    for name in source:
        _check_local_file(runner_root, name, source[name], seen, "trusted runner")
    for path, (directory, _) in seen.items():
        _checked_stat(path, directory, seen)
    return {
        "schema": INSTALL_SCHEMA,
        "scope": "offline_file_binding",
        "installed_dir": str(install),
        "installed_files": files,
        "reference_runner": {"root": str(runner_root), "files": source},
        "runtime_checked": False,
    }


def verify_package(path, expected_zip_sha256):
    return _verify_package(path, expected_zip_sha256)


def verify_install(path, expected_zip_sha256, install, runner_root):
    if install is None or runner_root is None:
        raise ValueError("verify-install requires extracted and trusted runner directories")
    return _verify_package(path, expected_zip_sha256, install=install, runner_root=runner_root)


def _verify_package(path, expected_zip_sha256, *, install=None, runner_root=None):
    if not _is_digest(expected_zip_sha256):
        raise ValueError("expected package SHA-256 must be lowercase SHA-256 hex")
    if not path.is_file():
        raise ValueError("package must be a regular file")
    digest = hashlib.sha256()
    binding = {}
    with io.BytesIO() as snapshot:
        with path.open("rb") as data:
            observed = os.fstat(data.fileno())
            if not stat.S_ISREG(observed.st_mode):
                raise ValueError("package must be a regular file")
            if observed.st_size > MAX_PACKAGE:
                raise ValueError("package ZIP exceeds 64 MiB")
            _copy_bounded(data, snapshot, MAX_PACKAGE, "package ZIP", digest)
        if digest.hexdigest() != expected_zip_sha256:
            raise ValueError("package SHA-256 mismatch")
        # Parse exactly the bounded bytes just hashed, not a second open of
        # the input path. Neither these bytes nor any ZIP member go to disk.
        with _open_canonical_zip(snapshot) as (archive, directory_start):
            members = _zip_members(archive, snapshot, directory_start, PACKAGE_PREFIX, MAX_PACKAGE_CONTENT)
            for required in ("BuildReceipt.json", "RozzModeling.exe", "Source.zip"):
                if PACKAGE_PREFIX + required not in members:
                    raise ValueError(f"missing {PACKAGE_PREFIX + required}")
            with archive.open(members[PACKAGE_PREFIX + "BuildReceipt.json"]) as data:
                receipt_raw = data.read(MAX_RECEIPT + 1)
                receipt = _parse_receipt(receipt_raw)
            exe = members[PACKAGE_PREFIX + "RozzModeling.exe"]
            if exe.file_size > MAX_PACKAGE:
                raise ValueError("executable exceeds 64 MiB")
            with archive.open(exe) as data:
                if _hash_stream(data).hex() != receipt["executable_sha256"]:
                    raise ValueError("executable SHA-256 mismatch")
            with io.BytesIO() as nested:
                with archive.open(members[PACKAGE_PREFIX + "Source.zip"]) as data:
                    _copy_bounded(data, nested, MAX_SOURCE_ZIP, "embedded source ZIP")
                with _open_canonical_zip(nested) as (source, directory_start):
                    selected = dict.fromkeys((*REFERENCE_SOURCES, *REFERENCE_TOOLS)) if install is not None else None
                    if _nested_source_fingerprint(source, nested, directory_start, selected) != receipt["source_tree_sha256"]:
                        raise ValueError("source tree SHA-256 mismatch")
                    if install is not None:
                        binding = _check_install(
                            archive, members, exe, receipt_raw, receipt, selected, install, runner_root,
                        )
    return {"package_sha256": expected_zip_sha256, "receipt": receipt, **binding}


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("source-sha256", help="print the portable package-source fingerprint")
    create = sub.add_parser("create", help="bind tested executable bytes to a pinned source tree")
    create.add_argument("--exe", type=Path, required=True)
    create.add_argument("--target", choices=TARGETS, required=True)
    create.add_argument("--expected-source-tree-sha256", required=True)
    verify = sub.add_parser("verify-package", help="preflight a received ZIP without extracting or launching it")
    verify.add_argument("package", type=Path)
    verify.add_argument("--expected-zip-sha256", required=True, help="SHA-256 obtained from a trusted delivery")
    installed = sub.add_parser("verify-install", help="bind extracted EXE and reference files without launching them")
    installed.add_argument("package", type=Path)
    installed.add_argument("--expected-zip-sha256", required=True, help="SHA-256 obtained from a trusted delivery")
    installed.add_argument("--installed-dir", type=Path, required=True, help="extracted package's RozzModeling directory")
    opts = parser.parse_args()
    try:
        if opts.command == "verify-package":
            print(json.dumps(verify_package(opts.package, opts.expected_zip_sha256), sort_keys=True))
            return
        if opts.command == "verify-install":
            print(json.dumps(verify_install(opts.package, opts.expected_zip_sha256, opts.installed_dir, root), sort_keys=True))
            return
        tree = source_sha256(root)
        if opts.command == "source-sha256":
            print(tree)
        else:
            if not _is_digest(opts.expected_source_tree_sha256) or tree != opts.expected_source_tree_sha256:
                raise ValueError("source tree SHA-256 mismatch")
            print(json.dumps({
                "schema": SCHEMA,
                "target": opts.target,
                "executable_sha256": _hash_file(opts.exe).hex(),
                "source_tree_sha256": tree,
            }, sort_keys=True))
    except (OSError, ValueError, OverflowError, zipfile.BadZipFile, zlib.error) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
