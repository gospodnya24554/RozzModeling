"""Offline provenance contract tests. They never make a Windows release."""
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import warnings
import zipfile


TOOLS = Path(__file__).resolve().parent
FIXTURE = {
    ".gitignore": b"/target\n",
    "Cargo.lock": b"lock\n",
    "Cargo.toml": b"manifest\n",
    "README.md": b"portable docs\n",
    "examples/Scene With Space.json": b"{}\n",
    "src/main.rs": b"fn main() {}\n",
}
NOT_AN_EXE = b"unit-only bytes, not a Windows executable"


def independent_digest(members):
    fields = [b"rozz-source-tree-v1\0"]
    for name in sorted(members):
        encoded = name.encode("utf-8")
        fields.extend((struct.pack("<I", len(encoded)), encoded, hashlib.sha256(members[name]).digest()))
    return hashlib.sha256(b"".join(fields)).hexdigest()


def valid_receipt(exe=NOT_AN_EXE, source=None):
    return {
        "schema": "rozz-windows-build-receipt-v1",
        "target": "x86_64-pc-windows-msvc",
        "executable_sha256": hashlib.sha256(exe).hexdigest(),
        "source_tree_sha256": independent_digest(FIXTURE) if source is None else source,
    }


def invoke(tool, *args):
    return subprocess.run(
        [sys.executable, "-B", str(TOOLS / tool), *map(str, args)],
        capture_output=True, text=True, encoding="utf-8", timeout=15, check=False,
    )


class PublicPackager(unittest.TestCase):
    def test_old_arguments_still_reach_old_name_validation(self):
        with tempfile.TemporaryDirectory(prefix="rozz pack spaces ") as tmp:
            exe, metadata = self.inputs(Path(tmp))
            result = invoke("package_windows.py", exe, metadata, Path(tmp) / "wrong.zip",
                            "--measurements", tmp, "--optics-preview", exe)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("ZIP name must match the Cargo version", result.stderr)
            self.assertFalse((Path(tmp) / "wrong.zip.part").exists())

    def test_cargo_metadata_decoding_does_not_depend_on_console_locale(self):
        with tempfile.TemporaryDirectory(prefix="rozz pack spaces ") as tmp:
            exe, metadata = self.inputs(Path(tmp))
            obj = json.loads(metadata.read_bytes())
            obj["packages"][0]["manifest_path"] = "C:/Исходники с пробелами/Cargo.toml"
            metadata.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-B", str(TOOLS / "package_windows.py"), str(exe),
                 str(metadata), str(Path(tmp) / "wrong.zip")],
                capture_output=True, text=True, encoding="utf-8", timeout=15,
                env=dict(os.environ, LC_ALL="C", PYTHONUTF8="0"),
            )
            self.assertIn("ZIP name must match the Cargo version", result.stderr)

    def test_legacy_module_help_is_still_callable(self):
        result = subprocess.run(
            [sys.executable, "-B", "-m", "tools.package_windows", "--help"],
            cwd=TOOLS.parent, capture_output=True, text=True, encoding="utf-8", timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("exe metadata out", " ".join(result.stdout.split()))

    def test_receipt_rejects_stale_executable_before_output(self):
        with tempfile.TemporaryDirectory(prefix="rozz pack spaces ") as tmp:
            root = Path(tmp)
            exe, metadata = self.inputs(root)
            receipt = root / "build receipt.json"
            receipt.write_text(json.dumps(valid_receipt()), encoding="utf-8")
            output = root / "RozzModeling-1.1.0-Windows-x64.zip"
            output.write_bytes(b"pre-existing sentinel; not a release")
            result = invoke("package_windows.py", exe, metadata, output,
                            "--verified-build-receipt", receipt)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("executable SHA-256 mismatch", result.stderr)
            self.assertEqual(output.read_bytes(), b"pre-existing sentinel; not a release")
            self.assertFalse(output.with_suffix(".zip.part").exists())

    def test_receipt_rejects_mismatched_source_before_output(self):
        with tempfile.TemporaryDirectory(prefix="rozz pack spaces ") as tmp:
            root = Path(tmp)
            exe, metadata = self.inputs(root)
            receipt = root / "build receipt.json"
            receipt.write_text(json.dumps(valid_receipt(exe.read_bytes(), "0" * 64)), encoding="utf-8")
            output = root / "RozzModeling-1.1.0-Windows-x64.zip"
            result = invoke("package_windows.py", exe, metadata, output,
                            "--verified-build-receipt", receipt)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("source tree SHA-256 mismatch", result.stderr)
            self.assertFalse(output.exists())
            self.assertFalse(output.with_suffix(".zip.part").exists())

    @staticmethod
    def inputs(root):
        # Header sentinel reaches the existing architecture check only. It is
        # never executed, and every CLI call refuses before release creation.
        exe = root / "test header data.bin"
        header = bytearray(70)
        header[:2] = b"MZ"
        header[60:64] = struct.pack("<I", 64)
        header[64:70] = b"PE\0\0\x64\x86"
        exe.write_bytes(header)
        metadata = root / "cargo metadata.json"
        metadata.write_text(json.dumps({
            "packages": [{"id": "root", "version": "1.1.0"}],
            "resolve": {"root": "root", "nodes": [{"id": "root", "deps": []}]},
        }), encoding="utf-8")
        return exe, metadata


class SourceReceipt(unittest.TestCase):
    def setUp(self):
        if __package__:
            from . import windows_release_receipt
        else:
            import windows_release_receipt
        self.api = windows_release_receipt
        tmp = tempfile.TemporaryDirectory(prefix="rozz source proof ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "Source With Spaces"
        receipt_dir = Path(tmp.name) / "Build Proof"
        receipt_dir.mkdir()
        self.receipt = receipt_dir / "receipt.json"
        for name, content in FIXTURE.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)

    def test_tree_is_path_independent_and_excludes_non_release_outputs(self):
        for name in ("target/release/build.txt", "tools/__pycache__/not-source.pyc",
                     "private.json", "Not shipped.MD"):
            file = self.root / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b"not a source input")
        expected = independent_digest(FIXTURE)
        self.assertEqual(self.api.source_sha256(self.root), expected)
        file = self.root / "src/main.rs"
        file.write_bytes(FIXTURE["src/main.rs"] + b"\n")
        self.assertNotEqual(self.api.source_sha256(self.root), expected)

    def test_active_workspace_sources_are_bound_and_nested_but_not_crate_build_cache(self):
        members = dict(FIXTURE)
        members["Cargo.toml"] += b'\n[workspace]\nmembers = ["crates/rozz-fixture"]\n'
        members["crates/rozz-fixture/Cargo.toml"] = b"[package]\n"
        members["crates/rozz-fixture/src/lib.rs"] = b"pub fn shade() -> f32 { 0.25 }\n"
        for name, value in members.items():
            entry = self.root / name
            entry.parent.mkdir(parents=True, exist_ok=True)
            entry.write_bytes(value)
        cache = self.root / "crates/rozz-fixture/target/artifact.d"
        cache.parent.mkdir()
        cache.write_bytes(b"do not bind generated outputs")
        expected = independent_digest(members)
        self.assertEqual(self.api.source_sha256(self.root), expected)
        self.receipt.write_text(json.dumps(valid_receipt(source=expected)), encoding="utf-8")
        with self.api.prepare_verified_source(self.root, self.api.source_paths(self.root),
                                              NOT_AN_EXE, self.receipt) as sealed:
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as outer:
                sealed.copy_payload(outer, "source-only.zip")
            with zipfile.ZipFile(io.BytesIO(buf.getvalue())) as outer:
                with zipfile.ZipFile(io.BytesIO(outer.read("source-only.zip"))) as nested:
                    self.assertEqual({n.split("/", 1)[1]: nested.read(n)
                                      for n in nested.namelist()}, members)
        source = self.root / "crates/rozz-fixture/src/lib.rs"
        source.write_bytes(source.read_bytes() + b"// changed\n")
        self.assertNotEqual(self.api.source_sha256(self.root), expected)

    def test_cache_exclusion_is_relative_to_source_root(self):
        moved = self.root.parent / "__pycache__" / "Another Checkout"
        moved.parent.mkdir()
        self.root.rename(moved)
        self.assertEqual(self.api.source_sha256(moved), independent_digest(FIXTURE))

    def test_sealed_source_and_duplicate_member_reuse_hashed_bytes(self):
        self.receipt.write_text(json.dumps(valid_receipt()), encoding="utf-8")
        source = self.root / "README.md"
        with self.api.prepare_verified_source(self.root, self.api.source_paths(self.root),
                                              NOT_AN_EXE, self.receipt) as sealed:
            source.write_bytes(b"edited after the verified snapshot")
            in_memory = io.BytesIO()
            with zipfile.ZipFile(in_memory, "w") as outer:
                sealed.attach_source(outer, "README.md", "README-copy.md")
                sealed.copy_payload(outer, "source-only.zip")
            with zipfile.ZipFile(in_memory) as outer:
                self.assertEqual(outer.read("README-copy.md"), FIXTURE["README.md"])
                with zipfile.ZipFile(io.BytesIO(outer.read("source-only.zip"))) as nested:
                    self.assertIsNone(nested.testzip())
                    observed = {n.split("/", 1)[1]: nested.read(n) for n in nested.namelist()}
                    self.assertEqual(observed, FIXTURE)
                    self.assertEqual(independent_digest(observed), valid_receipt()["source_tree_sha256"])

    def test_ambiguous_case_prefix_is_rejected_before_mapping_on_windows(self):
        first = self.root / "src" / "Repeated"
        first.mkdir()
        (first / "one.rs").write_bytes(b"a")
        second = self.root / "src" / "repeated"
        if second.exists():
            self.skipTest("filesystem cannot create two case variants")
        second.mkdir()
        (second / "two.rs").write_bytes(b"b")
        with self.assertRaisesRegex(ValueError, "colliding Windows source paths"):
            self.api.source_sha256(self.root)

    def test_non_windows_path_component_is_refused(self):
        if os.name == "nt":
            self.skipTest("filesystem rejects this spelling already")
        (self.root / "src" / r"wrong\spelling.rs").write_bytes(b"test")
        with self.assertRaisesRegex(ValueError, "invalid Windows source path"):
            self.api.source_sha256(self.root)

    def test_linked_root_file_is_not_hashed_and_nested_symlink_is_excluded(self):
        local = self.root / "src" / "ignored.rs"
        try:
            local.symlink_to("main.rs")
        except (OSError, NotImplementedError):
            self.skipTest("filesystem cannot create symlinks")
        self.assertEqual(self.api.source_sha256(self.root), independent_digest(FIXTURE))
        (self.root / "Alias.md").symlink_to("README.md")
        with self.assertRaisesRegex(ValueError, "linked source"):
            self.api.source_sha256(self.root)

    def test_receipt_rejects_unsupported_target_and_ambiguous_json(self):
        record = valid_receipt()
        record["target"] = "aarch64-pc-windows-msvc"
        for bad in (json.dumps(record),
                    json.dumps(valid_receipt())[:-1] + ', "target": "x86_64-pc-windows-msvc"}',
                    " " * 4097):
            with self.subTest(fixture=bad[:80]):
                self.receipt.write_text(bad, encoding="utf-8")
                with self.assertRaises(ValueError):
                    with self.api.prepare_verified_source(self.root, self.api.source_paths(self.root),
                                                          NOT_AN_EXE, self.receipt):
                        self.fail("invalid receipt let through")

    def test_generator_reports_both_independently_pinned_hashes(self):
        # Run the real helper in the tiny independent tree. Neither of these
        # local data streams is a Windows application.
        tool = self.root / "tools" / "windows_release_receipt.py"
        tool.parent.mkdir()
        tool.write_bytes((TOOLS / tool.name).read_bytes())
        exe = self.receipt.parent / "fixture only.bin"
        exe.write_bytes(NOT_AN_EXE)
        expected = independent_digest(dict(FIXTURE, **{"tools/windows_release_receipt.py": tool.read_bytes()}))
        result = invoke(tool, "create", "--exe", exe, "--target", "x86_64-pc-windows-msvc",
                        "--expected-source-tree-sha256", expected)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), valid_receipt(source=expected))

    def test_generator_flags_prevent_receipt_for_an_unpinned_tree(self):
        exe = self.receipt.parent / "test-only data.bin"
        exe.write_bytes(NOT_AN_EXE)
        result = invoke("windows_release_receipt.py", "create", "--exe", exe,
                        "--target", "x86_64-pc-windows-msvc",
                        "--expected-source-tree-sha256", "0" * 64)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("source tree SHA-256 mismatch", result.stderr)
        self.assertEqual(result.stdout, "")


OUTER_ROOT = "RozzModeling/"
INNER_ROOT = "RozzModeling-source/"


def packaged(members):
    buffer = io.BytesIO()
    with warnings.catch_warnings(), zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        warnings.filterwarnings("ignore", message="Duplicate name:")
        for name, payload in members:
            archive.writestr(name, payload)
    return buffer.getvalue()


class RecipientPreflight(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="rozz recipient ")
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.release = self.directory / "Релиз с пробелами.zip"
        self.inner = [(INNER_ROOT + name, data) for name, data in FIXTURE.items()]
        self.outer = [
            (OUTER_ROOT + "RozzModeling.exe", NOT_AN_EXE),
            (OUTER_ROOT + "BuildReceipt.json", json.dumps(valid_receipt()).encode()),
            (OUTER_ROOT + "Source.zip", packaged(self.inner)),
            (OUTER_ROOT + "Старт.cmd", b"not executed\r\n"),
        ]

    def verify(self, payload, expected=None):
        self.release.write_bytes(payload)
        expected = hashlib.sha256(payload).hexdigest() if expected is None else expected
        result = invoke("windows_release_receipt.py", "verify-package", self.release,
                        "--expected-zip-sha256", expected)
        self.assertEqual(list(self.directory.iterdir()), [self.release], "preflight wrote files")
        self.assertEqual(self.release.read_bytes(), payload)
        return result

    def refuses(self, payload, diagnostic, expected=None):
        result = self.verify(payload, expected)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertIn(diagnostic, result.stderr)

    def with_member(self, name, payload):
        return packaged([(n, payload if n == OUTER_ROOT + name else body) for n, body in self.outer])

    def test_valid_package_reports_bound_bytes_without_extraction_or_launch(self):
        payload = packaged(self.outer)
        result = self.verify(payload)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), {
            "package_sha256": hashlib.sha256(payload).hexdigest(), "receipt": valid_receipt(),
        })

    def test_wrong_or_malformed_expected_digest_refuses_before_zip_parser(self):
        self.refuses(b"not a ZIP", "package SHA-256 mismatch", "e" * 64)
        self.refuses(b"not a ZIP", "expected package SHA-256 must be lowercase", "not a digest")
        self.refuses(b"not a ZIP", "File is not a zip file")

    def test_no_build_receipt_does_not_pass_even_when_outer_hash_matches(self):
        no_receipt = [(n, p) for n, p in self.outer if n != OUTER_ROOT + "BuildReceipt.json"]
        self.refuses(packaged(no_receipt), "missing RozzModeling/BuildReceipt.json")

    def test_rehashed_outer_zip_does_not_hide_changed_exe_or_source(self):
        self.refuses(self.with_member("RozzModeling.exe", NOT_AN_EXE + b"!"), "executable SHA-256 mismatch")
        different = [(n, body + b"!" if n == INNER_ROOT + "src/main.rs" else body) for n, body in self.inner]
        self.refuses(self.with_member("Source.zip", packaged(different)), "source tree SHA-256 mismatch")

    def test_rehashed_receipts_with_ambiguous_fields_or_stale_target_refuse(self):
        initial = json.dumps(valid_receipt()).encode()
        repeated = initial[:-1] + b', "target": "x86_64-pc-windows-msvc"}'
        wrong_target = json.dumps(dict(valid_receipt(), target="aarch64-pc-windows-msvc")).encode()
        for fixture, error in ((repeated, "duplicate receipt field"),
                               (wrong_target, "unsupported Windows x64 target"),
                               (b" " * 4097, "receipt exceeds 4096 bytes")):
            with self.subTest(error=error):
                self.refuses(self.with_member("BuildReceipt.json", fixture), error)

    def test_rehashed_outer_unsafe_or_ambiguous_paths_refuse(self):
        for name, diagnostic in (
            ("BuildReceipt.json", "duplicate ZIP member"),
            ("buildreceipt.JSON", "colliding Windows ZIP paths"),
            ("RozzModeling.exe/sidecar", "ZIP member is both a file and directory"),
            ("../up.cmd", "invalid Windows ZIP path"),
            ("..\\up.cmd", "invalid Windows ZIP path"),
            ("con.txt", "invalid Windows ZIP path"),
            ("stream:alias", "invalid Windows ZIP path"),
        ):
            with self.subTest(name=name):
                self.refuses(packaged(self.outer + [(OUTER_ROOT + name, b"aux")]), diagnostic)

    def test_rehashed_nested_unsafe_or_ambiguous_paths_refuse(self):
        cases = (
            (self.inner + [(INNER_ROOT + "src/MAIN.RS", b"duplicate case")], "colliding Windows ZIP paths"),
            (self.inner + [(INNER_ROOT + "src/Name/one.rs", b"one"),
                           (INNER_ROOT + "src/name/two.rs", b"two")], "colliding Windows ZIP paths"),
            (self.inner + [(INNER_ROOT + "src/Café/one.rs", b"one"),
                           (INNER_ROOT + "src/Cafe\N{COMBINING ACUTE ACCENT}/two.rs", b"two")],
             "colliding Windows ZIP paths"),
            (self.inner + [(INNER_ROOT + "src/README.md.", b"dot")], "invalid Windows ZIP path"),
            (self.inner + [(INNER_ROOT + "target/not-source.rs", b"extra")], "noncanonical source ZIP member"),
            (self.inner + [(INNER_ROOT + "crates/rozz-fixture/target/artifact.d", b"extra")],
             "noncanonical source ZIP member"),
            ([(n, p) for n, p in self.inner if n != INNER_ROOT + "Cargo.lock"], "missing source ZIP member: Cargo.lock"),
        )
        for members, message in cases:
            with self.subTest(message=message):
                self.refuses(self.with_member("Source.zip", packaged(members)), message)

    def test_local_header_cannot_disagree_with_central_name(self):
        normal = packaged(self.outer)
        first = normal.index(b"RozzModeling/RozzModeling.exe")
        self.assertLess(first, normal.index(b"PK\x01\x02"))
        different = normal[:first] + b"X" + normal[first + 1:]
        self.refuses(different, "and header")

    def test_rehashed_outer_nul_or_unicode_alias_metadata_refuses(self):
        normal = packaged(self.outer + [(OUTER_ROOT + "canaryX.cmd", b"not run")])
        self.assertEqual(normal.count(b"canaryX.cmd"), 2)
        self.refuses(normal.replace(b"canaryX.cmd", b"canary\x00.cmd"), "invalid Windows ZIP path")
        name = zipfile.ZipInfo(OUTER_ROOT + "lookslike.cmd")
        # Alternate Unicode path metadata is not emitted by our packager.
        name.extra = b"up" + struct.pack("<H", 5) + b"\x01\x00\x00\x00\x00"
        self.refuses(packaged(self.outer + [(name, b"no alternate name")]), "unexpected ZIP member metadata")

    def test_unindexed_local_duplicate_cannot_prepend_the_verified_members(self):
        replacement = packaged([(OUTER_ROOT + "RozzModeling.exe", b"not in central directory")])
        orphan_local_entry = replacement[:replacement.index(b"PK\x01\x02")]
        self.refuses(orphan_local_entry + packaged(self.outer), "unexpected ZIP directory layout")

    def test_declared_member_count_and_size_are_bounded(self):
        numerous = self.outer + [(OUTER_ROOT + f"archive/part{i}.txt", b"") for i in range(4093)]
        self.refuses(packaged(numerous), "too many ZIP members")
        outer = bytearray(packaged(self.outer))
        first_central = outer.index(b"PK\x01\x02")
        struct.pack_into("<I", outer, first_central + 24, 256 * 1024 * 1024 + 1)
        self.refuses(bytes(outer), "expanded ZIP size exceeds limit")


if __name__ == "__main__":
    unittest.main()
