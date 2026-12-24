"""Contract for bounded transport-neutral live commands and local checkpoint grants."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from sdk import editor_bridge as live
from sdk import Engine

ROOT = Path(__file__).resolve().parents[1]
OPS = {"create_object", "modify_object", "delete_object", "set_camera", "set_light",
       "save_project", "load_project", "sculpt_mesh", "simplify_mesh", "unwrap_mesh"}


class LiveBatchContract(unittest.TestCase):
    def test_wire_agrees_for_mcp_and_rest(self):
        client = object.__new__(live.LiveEditorClient)
        client._supports_commands = True
        state = {"revision": "8", "dirty": True, "editable": True, "objects": []}
        commands = [{"op": "delete_object", "id": "wax"}, {"op": "save_project"}]
        args = {"revision": "7", "commands": commands}
        self.assertEqual(json.loads(client.websocket_command_message("7", commands)), args)
        with patch.object(client, "_mcp", return_value={"state": state}) as mcp:
            self.assertEqual(client.commands("7", commands), state)
            mcp.assert_called_once_with("editor_commands", args)
        with patch.object(client, "_rest", return_value=state) as rest:
            self.assertEqual(client.rest_commands("7", commands), state)
            rest.assert_called_once_with("POST", "/commands", args)
        with patch.object(client, "_rest") as rest:
            for bad in [[], [{"op": "save_project", "path": "bad"}],
                        [{"op": "script"}], [{"op": "save_project"}, {"op": "delete_object"}],
                        [{"op": "delete_object"}]*33, [{"op": "delete_object", "id":"a"*20000}]]:
                with self.assertRaises(ValueError):
                    client.rest_commands("7", bad)
            rest.assert_not_called()

    def test_checkpoint_args_are_a_local_grant_not_a_remote_path(self):
        for name in ("", ".", "../doc.json", "sub/name.json", r"sub\name.json",
                     "C:test.json", "NUL.json", "unsafe.txt"):
            with self.assertRaises(ValueError):
                live._checkpoint_name(name)
        self.assertEqual(live._checkpoint_name("My-work.1.json"), "My-work.1.json")

    def test_generated_live_wire_schema(self):
        schema = json.loads((ROOT / "schemas" / "editor-batch.schema.json").read_bytes())
        self.assertEqual(schema["properties"]["commands"]["maxItems"], 32)
        branches = schema["properties"]["commands"]["items"]["oneOf"]
        self.assertEqual({branch["properties"]["op"]["const"] for branch in branches}, OPS)
