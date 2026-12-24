"""Private subprocess witness for local live editor stdio and detach semantics."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sdk import Engine
from sdk.editor_bridge import LiveEditorError, _direct_windows_path

STUB = r'''
import json, os, sys, time
from pathlib import Path

scene = Path(sys.argv[3])
root = scene.parent
mode = json.loads(scene.read_bytes())["case"]
(root / "spawned").write_text(str(os.getpid()))
assert "OPENAI_API_KEY" not in os.environ and "HTTP_PROXY" not in os.environ
state = {"revision":"1","dirty":False,"editable":True,"objects":[{"id":"hero","roughness":.25}]}
def put(req, value):
    print(json.dumps({"jsonrpc":"2.0","id":req["id"],"result":value}),flush=True)
def tool(req, data, error=False):
    put(req,{"isError":error,"structuredContent":data,"content":[{"type":"text","text":json.dumps(data)}]})
def log(req):
    with (root / "log").open("a",encoding="utf-8") as file:
        file.write(json.dumps(req)+"\n")
for line in sys.stdin.buffer:
    req = json.loads(line); log(req)
    method = req["method"]
    if method == "initialize":
        if mode == "silent":
            sys.stdin.buffer.read()
            break
        put(req,{"protocolVersion":"2025-11-25","capabilities":{"tools":{}},
                 "serverInfo":{"name":"rozzmodeling","version":"1.1.0"},"instructions":"Local live edits."})
    elif method == "tools/list":
        put(req,{"tools":[{"name":"editor_state"},{"name":"editor_set_roughness"}]})
    elif method == "tools/call":
        args=req["params"]["arguments"]
        if req["params"]["name"] == "editor_state":
            key = os.environ.get("ROZZ_EDITOR_BRIDGE_TOKEN")
            if key is not None:
                assert len(key)==64 and set(key)<=set("0123456789abcdef")
            tool(req,{"state":state,"port":43210 if key else None})
        elif args["revision"]!=state["revision"]:
            tool(req,{"error":{"code":"editor_stale_revision"}},True)
        else:
            assert set(args)=={"revision","object_id","roughness"} and args["object_id"]=="hero"
            state={"revision":str(int(state["revision"])+1),"dirty":True,"editable":True,
                   "objects":[{"id":"hero","roughness":args["roughness"]}]}
            tool(req,{"state":state})
(root / "eof").touch()
end=time.monotonic()+7
while not (root/"exit-allowed").exists() and time.monotonic()<end:
    time.sleep(.015)
'''


class SdkLiveEditor(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="rozz-live-sdk ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.fixture = self.root / "stub.py"
        self.fixture.write_text(STUB, encoding="utf-8")
        self.scene = self.root / "stub scene.json"
        self.exe = Path(sys.executable).resolve()
        self.children = []
        self._popen = subprocess.Popen
        secrets = patch.dict(os.environ, {"OPENAI_API_KEY": "test-provider-variable", "HTTP_PROXY": "test-proxy"})
        secrets.start()
        self.addCleanup(secrets.stop)
        self.addCleanup(self.end_stubs)

    def launch_stub(self, argv, **kw):
        base = [str(self.exe), "window", "--scene", str(self.scene), "--editor-bridge"]
        self.assertIn(list(argv), (base, [*base, "--editor-loopback"]))
        self.assertEqual(kw["stderr"], subprocess.DEVNULL)
        self.assertIs(kw["shell"], False)
        self.assertEqual(kw["bufsize"], 0)
        self.assertNotIn("OPENAI_API_KEY", kw["env"])
        self.assertEqual("ROZZ_EDITOR_BRIDGE_TOKEN" in kw["env"], argv[-1] == "--editor-loopback")
        child = self._popen([str(self.exe), str(self.fixture), *argv[1:]], **kw)
        self.children.append(child)
        return child

    def begin(self, case="normal", *, timeout=1.5, loopback=False):
        self.scene.write_text(json.dumps({"case": case}), encoding="utf-8")
        with patch.object(subprocess, "Popen", side_effect=self.launch_stub):
            result = Engine(self.exe).live_editor_bridge(self.scene, timeout=timeout, loopback=loopback)
        self.addCleanup(result.close)
        return result

    def end_stubs(self):
        (self.root / "exit-allowed").touch()
        for child in self.children:
            try: child.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=2)
            if child.stdout is not None:
                child.stdout.close()

    def wait_eof(self):
        until = time.monotonic() + 1.8
        while not (self.root / "eof").exists() and time.monotonic() < until:
            time.sleep(.005)
        self.assertTrue((self.root / "eof").exists())
        self.assertIsNone(self.children[-1].poll())

    def test_exact_local_edit_without_implicitly_enabling_socket(self):
        sdk = self.begin()
        old = sdk.state()
        self.assertEqual(old["revision"], "1")
        new = sdk.set_roughness(old["revision"], "hero", .625)
        self.assertEqual((new["revision"],new["objects"][0]["roughness"]), ("2", .625))
        with self.assertRaises(LiveEditorError) as caught:
            sdk.set_roughness(old["revision"],"hero",.42)
        self.assertEqual(caught.exception.code,"editor_stale_revision")
        with self.assertRaises(LiveEditorError):
            sdk.event_connection()
        sdk.close()
        self.wait_eof()
        if os.name == "posix":
            self.assertEqual(os.getsid(sdk.pid), sdk.pid)
            self.assertNotEqual(os.getpgid(sdk.pid), os.getpgrp())

    def test_loopback_auth_is_fresh_and_not_on_the_wire_or_argv(self):
        sdk = self.begin(loopback=True)
        url,headers=sdk.event_connection()
        self.assertEqual(url,"ws://127.0.0.1:43210/events")
        token=headers["Authorization"].removeprefix("Bearer ")
        self.assertEqual(len(token),64)
        self.assertNotIn(token,(self.root/"log").read_text())
        sdk.close()
        self.wait_eof()

    def test_timeout_detaches_and_leaves_the_stub_window_alive(self):
        with self.assertRaises(LiveEditorError) as caught:
            self.begin("silent",timeout=.25)
        self.assertEqual(caught.exception.code,"editor_timeout")
        self.wait_eof()

    def test_rejects_nonlocal_windows_names_before_resolution(self):
        for name in (r"\\example.invalid\share\scene.json", r"\\.\pipe\one",
                     r"\\?\C:\scene.json", r"C:scene.json", r"\scene.json",
                     r"C:\NUL.json", r"C:\scene.json:stream", r"C:\..\scene.json"):
            with self.subTest(name=name):
                self.assertFalse(_direct_windows_path(name))
        self.assertTrue(_direct_windows_path(r"C:\My scenes\scene.json"))

    def test_failed_nonblocking_setup_never_launches(self):
        self.scene.write_text('{"case":"normal"}')
        with patch("sdk.editor_bridge._pipe_writer", side_effect=OSError("test pipe mode refused")),              patch.object(subprocess,"Popen",side_effect=self.launch_stub):
            with self.assertRaises(LiveEditorError) as got:
                Engine(self.exe).live_editor_bridge(self.scene)
        self.assertEqual(got.exception.code,"editor_launch")
        self.assertEqual(self.children, [])

    def test_interrupt_after_popen_has_no_raw_writer_gap(self):
        self.scene.write_text('{"case":"normal"}')
        def interrupted(argv, **kwargs):
            self.launch_stub(argv, **kwargs)
            raise KeyboardInterrupt
        with patch.object(subprocess,"Popen",side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                Engine(self.exe).live_editor_bridge(self.scene)
        self.wait_eof()


if __name__ == "__main__":
    unittest.main()
