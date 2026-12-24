import hashlib
import unittest
from verify_source_members import verify_names

class SourceMemberPolicy(unittest.TestCase):
    def test_hash_does_not_make_backup_admissible(self):
        members = {"src/main.rs": b"fn main() {}", "src/main.rs.orig": b"old"}
        manifest = {n: hashlib.sha256(b).hexdigest() for n, b in members.items()}
        self.assertTrue(all(hashlib.sha256(members[n]).hexdigest() == h for n,h in manifest.items()))
        with self.assertRaisesRegex(ValueError, "main.rs.orig"):
            verify_names(manifest)

    def test_canonical_sources_only(self):
        verify_names([".github/workflows/ci.yml", "src/main.rs", "docs/editor.md"])
        for bad in (["src/main.rs", "SRC/MAIN.RS"], ["src/../main.rs"], ["src/a.rej"], ["target/foo"]):
            with self.assertRaises(ValueError):
                verify_names(bad)
