"""Reissue a source tree without stale manifests or patch backups."""
import hashlib
from pathlib import Path
import stat
import sys
import zipfile
from verify_source_members import verify_names

def build(source, destination):
    manifest = "SHA256SUMS-R139-CLEAN"
    members = {}
    for p in source.rglob("*"):
        n = p.relative_to(source).as_posix()
        if p.is_symlink():
            raise ValueError(f"symlink: {n}")
        if p.is_file() and n not in {"SHA256SUMS-R139", manifest}:
            members[n] = (p.read_bytes(), stat.S_IMODE(p.stat().st_mode))
    verify_names(members)
    checksum = lambda data: hashlib.sha256(data).hexdigest()
    members[manifest] = (
        "".join(f"{checksum(b)}  {n}\n" for n,(b,_) in sorted(members.items())).encode(), 0o644
    )
    root = "RozzModeling-recovery-139-clean/"
    with zipfile.ZipFile(destination, "x", zipfile.ZIP_DEFLATED) as z:
        for n,(data,mode) in sorted(members.items()):
            i = zipfile.ZipInfo(root+n, (2026,12,20,0,0,0))
            i.create_system = 3
            i.external_attr = (stat.S_IFREG | mode) << 16
            z.writestr(i,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    with zipfile.ZipFile(destination) as z:
        assert all(n.startswith(root) for n in z.namelist())
        verify_names(n[len(root):] for n in z.namelist())
        assert z.testzip() is None and len(z.namelist()) == len(members)
        assert all(z.read(root+n) == b for n,(b,_) in members.items())
    print(len(members), checksum(destination.read_bytes()))

if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
