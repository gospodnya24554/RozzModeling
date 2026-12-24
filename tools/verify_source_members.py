"""Release member policy: integrity alone does not make an archive clean."""
from pathlib import PurePosixPath

DENIED = {".git", "target", "__pycache__", ".pytest_cache", "node_modules", ".ds_store"}
BACKUP = (".orig", ".rej", ".bak", ".swp", ".swo", ".tmp", ".pyc", "~")

def verify_names(names):
    seen = set()
    for name in names:
        path = PurePosixPath(name)
        key = name.casefold()
        if (not name or path.is_absolute() or "\\" in name
                or any(c in name for c in ("\x00", "\r", "\n", ":"))
                or any(p in {"", ".", ".."} for p in name.split("/"))
                or key in seen
                or any(p.casefold() in DENIED or p.casefold().endswith(BACKUP)
                       for p in path.parts)):
            raise ValueError(f"unacceptable source member: {name!r}")
        seen.add(key)
