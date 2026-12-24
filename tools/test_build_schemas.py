"""Contract tests for the shared, generated JSON schemas."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
NAMES = ("scene.schema.json", "commands.schema.json", "editor-batch.schema.json")


def run(root, *args):
    return subprocess.run(
        [sys.executable, "-B", str(root / "tools" / "build_schemas.py"), *args],
        cwd=root,
        text=True,
        capture_output=True,
        timeout=20,
        check=False,
    )


class SchemaBuild(unittest.TestCase):
    def fresh(self, directory):
        root = Path(directory)
        (root / "tools").mkdir()
        (root / "schemas").mkdir()
        for filename in ("build_schemas.py", "schema_source.json"):
            shutil.copyfile(ROOT / "tools" / filename, root / "tools" / filename)
        for filename in NAMES:
            shutil.copyfile(ROOT / "schemas" / filename, root / "schemas" / filename)
        return root

    def test_checked_in_schemas_are_exact_and_share_their_definitions(self):
        for source in (ROOT / "schemas").glob("*.schema.json"):
            json.loads(source.read_text(encoding="utf-8"))
        self.assertEqual(run(ROOT, "--check").returncode, 0)
        scene, commands, live = [json.loads((ROOT / "schemas" / name).read_bytes()) for name in NAMES]
        self.assertEqual(scene["$defs"], live["$defs"])
        self.assertEqual(scene["$defs"], commands["$defs"])
        kinds = lambda variants: {x["properties"]["kind"]["const"] for x in variants}
        self.assertIn("loop_subdivide", kinds(scene["$defs"]["modifier"]["oneOf"]))
        self.assertIn("local_bend", kinds(scene["$defs"]["modifier"]["oneOf"]))
        self.assertIn("stock_athletic_top", scene["properties"])

    def test_check_refuses_drift_without_writing_then_regeneration_is_idempotent(self):
        with tempfile.TemporaryDirectory(prefix="rozz-schemas-") as work:
            root = self.fresh(work)
            changed = root / "schemas" / NAMES[1]
            published = changed.read_bytes()
            changed.write_bytes(published + b"\n")
            refused = run(root, "--check")
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn(NAMES[1], refused.stderr)
            self.assertNotIn(NAMES[0], refused.stderr)
            self.assertEqual(changed.read_bytes(), published + b"\n")
            self.assertEqual(run(root).returncode, 0)
            self.assertEqual(changed.read_bytes(), published)
            self.assertEqual(run(root, "--check").returncode, 0)

    def test_broken_authoring_reference_leaves_generated_files_untouched(self):
        with tempfile.TemporaryDirectory(prefix="rozz-schemas-") as work:
            root = self.fresh(work)
            before = [(root / "schemas" / name).read_bytes() for name in NAMES]
            source = root / "tools" / "schema_source.json"
            value = json.loads(source.read_bytes())
            value["definitions"]["bad_fixture"] = {"$ref": "#/$defs/does_not_exist"}
            source.write_text(json.dumps(value), encoding="utf-8")
            refused = run(root)
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("unknown shared definition", refused.stderr)
            self.assertEqual(before, [(root / "schemas" / name).read_bytes() for name in NAMES])


if __name__ == "__main__":
    unittest.main()
