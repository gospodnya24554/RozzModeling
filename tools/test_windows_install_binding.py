"""Offline Windows installed file binding tests; no executable is launched."""
import hashlib
import json
from pathlib import Path
import stat
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import windows_release_receipt as api
    from .reference_scene_manifest import REFERENCE_SCENES
    from .test_windows_release_receipt import FIXTURE, INNER_ROOT, NOT_AN_EXE, OUTER_ROOT, TOOLS, independent_digest, invoke, packaged, valid_receipt
else:
    import windows_release_receipt as api
    from reference_scene_manifest import REFERENCE_SCENES
    from test_windows_release_receipt import FIXTURE, INNER_ROOT, NOT_AN_EXE, OUTER_ROOT, TOOLS, independent_digest, invoke, packaged, valid_receipt


ISLAND = "examples/island.scene.json"


def digest(data):
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


class InstalledBinding(unittest.TestCase):
    def setUp(self):
        room = tempfile.TemporaryDirectory(prefix="rozz install proof ")
        self.addCleanup(room.cleanup)
        root = Path(room.name)
        self.package = root / "Тестовый архив без запуска.zip"
        self.install = root / "Распакованная папка с пробелами"
        self.runner = root / "Доверенные исходники с пробелами"
        self.install.mkdir()
        self.runner.mkdir()
        scenes = {name: json.dumps({"fixture":name}).encode() for name in api.REFERENCE_SOURCES}
        tools = {name: (TOOLS.parent / name).read_bytes() for name in api.REFERENCE_TOOLS}
        self.source = {**FIXTURE, **scenes, **tools}
        self.receipt = valid_receipt(source=independent_digest(self.source))
        self.runtime = {"RozzModeling.exe": NOT_AN_EXE,
                        "BuildReceipt.json": json.dumps(self.receipt).encode(), **scenes}
        self.write_files(self.install, self.runtime)
        self.write_files(self.runner, {**scenes, **tools, "tools/windows_release_receipt.py":
                                       (TOOLS / "windows_release_receipt.py").read_bytes()})
        self.pin = self.write_package()

    @staticmethod
    def write_files(root, files):
        for name, body in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)

    def write_package(self, *, change_outer=None, drop_outer=()):
        inner = packaged([(INNER_ROOT + n, body) for n, body in self.source.items()])
        outer = {**self.runtime, "Source.zip": inner, **(change_outer or {})}
        raw = packaged([(OUTER_ROOT + n, v) for n, v in outer.items() if n not in drop_outer])
        self.package.write_bytes(raw)
        return digest(raw)["sha256"]

    def verify(self, *, pin=None, install=None):
        return api.verify_install(self.package, self.pin if pin is None else pin,
                                  self.install if install is None else install, self.runner)

    def test_inventory_matches_actual_manifest(self):
        self.assertEqual(len(REFERENCE_SCENES), 7)
        self.assertEqual(api.REFERENCE_SOURCES, tuple(sorted({c.scene_source for c in REFERENCE_SCENES})))

    def test_cli_binds_exact_files_and_runner_without_running_an_application(self):
        tool = self.runner / "tools/windows_release_receipt.py"
        proc = invoke(tool, "verify-install", self.package, "--expected-zip-sha256", self.pin, "--installed-dir", self.install)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        answer = json.loads(proc.stdout)
        self.assertEqual(answer, self.verify())
        self.assertEqual(answer["schema"], "rozz-windows-install-binding-v1")
        self.assertEqual(answer["scope"], "offline_file_binding")
        self.assertIs(answer["runtime_checked"], False)
        self.assertEqual(answer["receipt"], self.receipt)
        self.assertEqual(answer["installed_files"], {n:digest(p) for n,p in self.runtime.items()})
        self.assertEqual(answer["reference_runner"]["files"], {n:digest(self.source[n])
                         for n in (*api.REFERENCE_SOURCES, *api.REFERENCE_TOOLS)})
        self.assertEqual(answer["reference_runner"]["root"], str(self.runner.resolve()))
        self.assertEqual(api.verify_package(self.package,self.pin), {"package_sha256":self.pin,"receipt":self.receipt})

    def test_same_size_stale_install_executable_scene_and_receipt_rejected(self):
        for name in ("RozzModeling.exe", ISLAND, "BuildReceipt.json"):
            with self.subTest(name=name):
                path = self.install / name
                raw = path.read_bytes()
                path.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
                try:
                    self.assertEqual(api.verify_package(self.package,self.pin)["receipt"],self.receipt)
                    with self.assertRaisesRegex(ValueError, "installed file SHA-256 mismatch"):
                        self.verify()
                finally:
                    path.write_bytes(raw)

    def test_missing_and_size_changed_files_do_not_produce_a_cli_receipt(self):
        exe = self.install / "RozzModeling.exe"
        tool = self.runner / "tools/windows_release_receipt.py"
        exe.write_bytes(b"short")
        for reason in ("installed file size mismatch", "missing checked path"):
            result = invoke(tool, "verify-install", self.package, "--expected-zip-sha256", self.pin,
                            "--installed-dir", self.install)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(result.stdout, "")
            self.assertIn(reason, result.stderr)
            exe.unlink(missing_ok=True)

    def test_even_correctly_pinned_outer_duplicate_must_match_nested_source(self):
        raw = self.runtime[ISLAND]
        cases = (
            ({"change_outer": {ISLAND: bytes([raw[0] ^ 1]) + raw[1:]}},
             "packaged reference scene differs from Source.zip"),
            ({"drop_outer": (ISLAND,)}, "missing packaged reference scene"),
        )
        for options, message in cases:
            with self.subTest(message=message):
                pin = self.write_package(**options)
                self.assertEqual(api.verify_package(self.package, pin)["receipt"], self.receipt)
                with self.assertRaisesRegex(ValueError, message):
                    self.verify(pin=pin)

    def test_wrong_trusted_zip_sha256_fails_before_install_lookup(self):
        with self.assertRaisesRegex(ValueError, "package SHA-256 mismatch"):
            self.verify(pin="0"*64, install=self.install / "nonexistent")

    def test_trusted_runner_scene_or_camera_manifest_drift_is_refused(self):
        for name in (ISLAND, "tools/reference_scene_manifest.py"):
            with self.subTest(name=name):
                path = self.runner / name
                original = self.source[name]
                path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
                with self.assertRaisesRegex(ValueError, "trusted runner file SHA-256 mismatch"):
                    self.verify()
                path.write_bytes(original)

    def test_linked_root_linked_examples_directory_and_linked_leaf_are_refused(self):
        # Even perfectly matching target bytes do not make a linked path
        # an ordinary extracted file. Reparse-point metadata is tested below.
        alias = self.install.parent / "synced alias"
        try:
            alias.symlink_to(self.install, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("symlink creation unavailable")
        with self.assertRaisesRegex(ValueError, "without links or reparse points"):
            self.verify(install=alias)
        examples = self.install / "examples"
        moved = self.install / "real examples"
        examples.rename(moved)
        examples.symlink_to(moved, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "without links or reparse points"):
            self.verify()
        examples.unlink()
        moved.rename(examples)
        leaf = self.install / ISLAND
        target = self.install / "original.scene.json"
        leaf.rename(target)
        leaf.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "without links or reparse points"):
            self.verify()

    def test_open_identity_accepts_portable_mode_or_missing_id_but_rejects_known_mismatch(self):
        def info(*, mode=stat.S_IFREG | 0o666, inode=31, device=99, size=70, mtime=2):
            return SimpleNamespace(st_mode=mode, st_ino=inode, st_dev=device, st_size=size, st_mtime_ns=mtime)
        path = info(mode=stat.S_IFREG | 0o777, mtime=199)
        self.assertTrue(api._same_open_file(path, info()))
        self.assertTrue(api._same_open_file(path, info(inode=0, device=0)))
        self.assertFalse(api._same_open_file(path, info(inode=32)))
        self.assertFalse(api._same_open_file(path, info(device=100)))
        self.assertFalse(api._same_open_file(path, info(size=71)))
        self.assertFalse(api._same_open_file(path, info(mode=stat.S_IFDIR)))

    def test_reparse_attribute_is_refused_even_when_mode_claims_ordinary_directory_or_file(self):
        for mode, directory in ((stat.S_IFDIR, True), (stat.S_IFREG, False)):
            # Host independent: model a Windows lstat result whose mode is
            # ordinary but whose FILE_ATTRIBUTE_REPARSE_POINT bit is set.
            with patch.object(Path, "lstat", return_value=SimpleNamespace(
                st_mode=mode, st_file_attributes=getattr(stat,"FILE_ATTRIBUTE_REPARSE_POINT",0x400),
            )):
                with self.assertRaisesRegex(ValueError,"without links or reparse points"):
                    api._checked_stat(self.install,directory)


if __name__ == "__main__":
    unittest.main()
