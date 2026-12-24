"""Portable real-pipe SDK deadline and teardown regression fixtures."""
from __future__ import annotations

import _thread
import json
import os
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sdk import McpClient, McpError
from tools._sdk_test_process import activate


# Issued SDK incorrectly succeeds on the delayed positives, rather than hanging
# the regression runner: the fixture eventually completes all written frames.
CHILD = r'''
import json, os, signal, subprocess, sys, time
from pathlib import Path

mode = sys.argv[sys.argv.index("--preset") + 1]
if mode == "ignore-term" and os.name == "posix":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
if mode == "blocked-start":
    time.sleep(2.0)

def put(value):
    sys.stdout.buffer.write(json.dumps(value, separators=(",", ":")).encode() + b"\n")
    sys.stdout.buffer.flush()

def reply(request, value):
    put({"jsonrpc": "2.0", "id": request["id"], "result": value})

for line in sys.stdin.buffer:
    request = json.loads(line)
    method = request["method"]
    if method == "initialize":
        if mode == "silent-start":
            time.sleep(1.6)
        reply(request, {"protocolVersion": "2025-11-25"})
        continue
    if method == "notifications/initialized":
        if mode in ("blocked-write", "shared-deadline"):
            # After acknowledging initialize and consuming the notification, do
            # not read the pending payload until well after the SDK deadline.
            Path(__file__).with_name("read-paused").write_text("no stdin reads until after deadline")
            time.sleep(2.0 if mode == "blocked-write" else 0.22)
        continue
    if mode == "partial-lf":
        raw = json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": {}}).encode()
        sys.stdout.buffer.write(raw[:len(raw)//2]); sys.stdout.buffer.flush()
        time.sleep(1.6)
        sys.stdout.buffer.write(raw[len(raw)//2:] + b"\n"); sys.stdout.buffer.flush()
        continue
    if mode == "other-id":
        for k in range(12):
            reply({"id": 800 + k}, {})
            time.sleep(0.06)
        reply(request, {})
        continue
    if mode == "friendly-noise":
        put({"jsonrpc": "2.0", "method": "notifications/log"})
        reply({"id": 881}, {})
        reply(request, {"right_reply": True})
        continue
    if mode == "large-response":
        # Distinct output bound: the Rust 384 KiB cap applies to client input.
        reply(request, {"preview": "z" * (2 * 1024 * 1024 + 97)})
        continue
    if mode == "rpc-error" and method == "tools/list":
        put({"jsonrpc": "2.0", "id": request["id"], "error": {
            "code": -32602, "message": "unchanged precise RPC error", "data": {"field": "x"}}})
        continue
    if mode == "stderr-flood":
        sys.stderr.buffer.write(b"noise" * (100 * 1024)); sys.stderr.buffer.flush()
        reply(request, {"live": True})
        continue
    if mode in ("closed-stdout", "unterminated-eof"):
        sys.stderr.buffer.write(b"first-only-prefix\n" + b"z" * (256 * 1024) + b"LAST-STDERR-DETAIL\n")
        sys.stderr.buffer.flush()
        if mode == "unterminated-eof":
            # An otherwise valid JSON object is not a complete NDJSON message
            # without its LF delimiter.
            sys.stdout.buffer.write(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": {}}).encode())
            sys.stdout.buffer.flush()
        os.close(sys.stdout.fileno())
        time.sleep(2.0)  # stderr still open; near-EOF diagnostics cannot wait for it
        break
    if mode == "ignore-term":
        time.sleep(2.0)
    if mode == "shared-deadline":
        time.sleep(0.22)
    if mode == "pending-call":
        Path(__file__).with_name("waiting-for-reply").touch()
        time.sleep(2.0)
    if mode == "descendant-holds-pipes":
        # A finite local child inherits stdout/stderr. SDK ownership remains
        # the directly launched MCP server, not all of its descendants.
        started = Path(__file__).with_name("descendant-started")
        finished = Path(__file__).with_name("descendant-finished")
        descendant = subprocess.Popen([sys.executable, "-c",
            "from pathlib import Path; import sys,time; Path(sys.argv[1]).touch(); "
            "time.sleep(1.25); Path(sys.argv[2]).touch()", str(started), str(finished)],
            stdin=subprocess.DEVNULL)
        time.sleep(2.0)
    reply(request, {})

if mode == "close-escalates":
    time.sleep(2.0)
'''


class McpStdioDeadlineTests(unittest.TestCase):
    def setUp(self):
        room = tempfile.TemporaryDirectory(prefix="rozz mcp deadline ")
        self.addCleanup(room.cleanup)
        self.fixture = Path(room.name) / "fixture.py"
        self.fixture.write_text(CHILD, encoding="utf-8")
        activate(self, self.fixture)
        self.launched: list[subprocess.Popen[bytes]] = []
        self.clients: list[McpClient] = []
        self.launch = subprocess.Popen

        def observe(*args, **kwargs):
            proc = self.launch(*args, **kwargs)
            self.launched.append(proc)
            return proc

        process_patch = patch.object(subprocess, "Popen", new=observe)
        process_patch.start()
        self.addCleanup(process_patch.stop)

    def tearDown(self):
        for client in self.clients:
            client.close()
        for proc in self.launched:
            self.last_resort_reap(proc)

    @staticmethod
    def last_resort_reap(proc):
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None and not stream.closed:
                stream.close()

    def client(self, mode, *, budget=2.8):
        out = McpClient(self.fixture, preset=mode, timeout=budget)
        self.clients.append(out)
        return out

    def assert_reaped(self, proc):
        self.assertIsNotNone(proc.poll(), "timed-out direct MCP process still runs")
        self.assertTrue(all(x is None or x.closed for x in (proc.stdin, proc.stdout, proc.stderr)))
        self.assertFalse(any(t.name in ("rozz-mcp-stdio", "rozz-mcp-stderr") for t in threading.enumerate()))

    def wait_for_marker(self, name, grace=1.0):
        marker = self.fixture.with_name(name)
        announced_by = time.monotonic() + grace
        while not marker.exists() and time.monotonic() < announced_by:
            time.sleep(.005)
        self.assertTrue(marker.exists(), f"fixture never reached barrier {name}")

    def assert_deadline(self, client, call, *, limit=1.35):
        t = time.monotonic()
        with self.assertRaisesRegex(McpError, r"timed out"):
            call()
        passed = time.monotonic() - t
        self.assertGreaterEqual(passed, client.timeout * 0.8)
        self.assertLess(passed, limit)
        self.assert_reaped(self.launched[-1])

    def test_silent_initialization_reaps_and_preserves_no_session(self):
        client = self.client("silent-start", budget=.30)
        self.assert_deadline(client, client.start)
        with self.assertRaisesRegex(McpError, "not running"):
            client.ping()

    def test_initialization_send_is_deadlined_too(self):
        client = self.client("blocked-start", budget=.27)
        client.client_name = "x" * (360 * 1024)
        self.assert_deadline(client, client.start)
        self.assertIsNone(client.server_info)

    def test_incomplete_lf_has_one_absolute_deadline_and_can_restart(self):
        client = self.client("partial-lf")
        client.start()
        self.assertEqual(self.launched[-1].args[:2], [sys.executable, str(self.fixture.resolve())])
        client.timeout = .27
        self.assert_deadline(client, client.ping)
        self.assertEqual(len(self.launched), 1, "never retry a timed-out request or spawn a new child implicitly")
        self.assertRaisesRegex(McpError, "not running", client.ping)
        client.preset, client.timeout = "friendly-noise", 2.8
        client.start()
        self.assertEqual(client.ping(), {"right_reply": True})
        self.assertEqual(len(self.launched), 2)

    def test_unrelated_ids_cannot_restart_deadline(self):
        client = self.client("other-id")
        client.start()
        client.timeout = .27
        self.assert_deadline(client, client.ping)

    def test_pending_write_uses_same_deadline(self):
        client = self.client("blocked-write")
        client.start()
        self.wait_for_marker("read-paused")
        client.timeout = .24
        # 360 KiB is below the native 384 KiB request limit. When Linux
        # exposes the real pipe capacity, prove it's far below this frame.
        size = 360 * 1024
        if sys.platform.startswith("linux"):
            import fcntl
            fd = self.launched[-1].stdin.fileno()
            self.assertLess(fcntl.fcntl(fd, fcntl.F_GETPIPE_SZ) + 32 * 1024, size)
        self.assert_deadline(client, lambda: client.call_tool("fake", {"x": "x" * size}))

    def test_time_spent_writing_leaves_only_the_remaining_time_to_answer(self):
        client = self.client("shared-deadline")
        client.start()
        self.wait_for_marker("read-paused")
        client.timeout = .34
        self.assert_deadline(client, lambda: client.call_tool("fake", {"x": "x" * (360 * 1024)}))

    def test_stderr_drain_does_not_block_a_healthy_reply(self):
        client = self.client("stderr-flood")
        client.start()
        self.assertEqual(client.ping(), {"live": True})
        self.assertEqual(client.ping(), {"live": True})

    def test_unexpected_eof_keeps_bounded_diagnostic_without_waiting_for_stderr_eof(self):
        for mode, keyword in (("closed-stdout", "closed stdout unexpectedly"),
                              ("unterminated-eof", "unterminated")):
            with self.subTest(mode=mode):
                with self.client(mode) as client:
                    t = time.monotonic()
                    with self.assertRaisesRegex(McpError, keyword) as error:
                        client.ping()
                    self.assertLess(time.monotonic() - t, 1.35)
                    self.assertIn("LAST-STDERR-DETAIL", str(error.exception))
                    self.assertNotIn("first-only-prefix", str(error.exception))
                    self.assertLess(len(str(error.exception)), 65536 + 192)
                    self.assert_reaped(self.launched[-1])

    def test_direct_child_with_ignored_term_is_killed_where_supported(self):
        client = self.client("ignore-term")
        client.start()
        client.timeout = .30
        self.assert_deadline(client, client.ping)
        if os.name == "posix":
            self.assertEqual(self.launched[-1].returncode, -signal.SIGKILL)

    def test_unowned_descendant_may_temporarily_hold_pipes_but_not_block_the_caller(self):
        client = self.client("descendant-holds-pipes")
        client.start()
        client.timeout = .34
        proc = self.launched[0]
        t = time.monotonic()
        with self.assertRaisesRegex(McpError, "timed out"):
            client.ping()
        self.assertLess(time.monotonic() - t, 1.05)
        self.assertIsNotNone(proc.poll())
        self.wait_for_marker("descendant-started")
        self.assertFalse(self.fixture.with_name("descendant-finished").exists())
        # The daemon workers exit as soon as the unowned fixture closes its
        # inherited pipes. The SDK did not wait for or kill that process.
        self.wait_for_marker("descendant-finished", grace=2.0)
        joined_by = time.monotonic() + .75
        while time.monotonic() < joined_by and (
            not all(p.closed for p in (proc.stdin, proc.stdout, proc.stderr))
            or any(t.name in ("rozz-mcp-stdio", "rozz-mcp-stderr") for t in threading.enumerate())
        ):
            time.sleep(.005)
        self.assert_reaped(proc)

    def test_healthy_eof_close_and_bounded_close_escalation_are_idempotent(self):
        for mode in ("close-normal", "close-escalates"):
            with self.subTest(mode=mode):
                client = self.client(mode)
                client.start()
                t = time.monotonic()
                client.close()
                client.close()
                self.assertLess(time.monotonic() - t, 1.35)
                proc = self.launched[-1]
                self.assert_reaped(proc)
                if mode == "close-normal":
                    self.assertEqual(proc.returncode, 0)
                else:
                    self.assertNotEqual(proc.returncode, 0)

    def test_ctrl_c_during_a_reply_wait_aborts_and_reaps_owned_child(self):
        client = self.client("pending-call")
        client.start()
        marker = self.fixture.with_name("waiting-for-reply")

        def interrupt():
            end = time.monotonic() + 1.0
            while time.monotonic() < end:
                if marker.exists():
                    # Exercise Ctrl-C semantics only in this test interpreter.
                    _thread.interrupt_main()
                    return
                time.sleep(.005)

        helper = threading.Thread(target=interrupt, daemon=True)
        helper.start()
        t = time.monotonic()
        with self.assertRaises(KeyboardInterrupt):
            client.ping()
        self.assertLess(time.monotonic() - t, 1.35)
        helper.join(timeout=.5)
        self.assertFalse(helper.is_alive())
        self.assertTrue(marker.exists())
        self.assert_reaped(self.launched[-1])

    @staticmethod
    def ping_in_background(client, failures):
        def request():
            try:
                client.ping()
            except BaseException as exc:
                failures.append(exc)
        worker = threading.Thread(target=request, daemon=True)
        worker.start()
        return worker

    def test_concurrent_close_wakes_the_already_pending_request(self):
        client = self.client("pending-call", budget=5.)
        client.start()
        failures = []
        worker = self.ping_in_background(client, failures)
        self.wait_for_marker("waiting-for-reply")
        t = time.monotonic()
        client.close()
        worker.join(timeout=.5)
        self.assertLess(time.monotonic() - t, 1.35)
        self.assertFalse(worker.is_alive())
        self.assertEqual(len(failures), 1)
        self.assertIsInstance(failures[0], McpError)
        self.assertNotIn("timed out", str(failures[0]))
        self.assert_reaped(self.launched[-1])

    def test_concurrent_close_before_enqueue_is_typed_and_does_not_wait(self):
        client = self.client("friendly-noise", budget=5.)
        client.start()
        entered = threading.Event()
        resume = threading.Event()
        dumps = json.dumps

        def serialize(payload, *args, **kwargs):
            if payload.get("method") == "ping":
                entered.set()
                if not resume.wait(timeout=2.0):
                    raise AssertionError("serialization barrier timed out")
            return dumps(payload, *args, **kwargs)

        failures = []
        with patch("sdk.mcp_client.json.dumps", new=serialize):
            worker = self.ping_in_background(client, failures)
            try:
                self.assertTrue(entered.wait(timeout=1.0))
                client.close()
            finally:
                resume.set()
            worker.join(timeout=.55)
        self.assertFalse(worker.is_alive(), "closed connection left request pending")
        self.assertEqual(len(failures), 1)
        self.assertIsInstance(failures[0], McpError)
        self.assertNotIn("timed out", str(failures[0]))
        self.assert_reaped(self.launched[-1])

    def test_timely_big_response_and_existing_rpc_errors(self):
        with self.client("large-response") as client:
            self.assertEqual(client.ping(), {"preview": "z" * (2 * 1024 * 1024 + 97)})
        with self.client("rpc-error") as client:
            with self.assertRaisesRegex(McpError, "unchanged precise RPC error") as error:
                client.list_tools()
            self.assertEqual(error.exception.code, -32602)
            self.assertEqual(error.exception.detail, {"field": "x"})
            self.assertEqual(client.ping(), {})

    def test_invalid_budget_refused_before_process_launch(self):
        for value in (0., -1., float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "timeout"):
                    McpClient(self.fixture, preset="friendly-noise", timeout=value)
        self.assertEqual(self.launched, [])


@unittest.skipUnless(os.environ.get("ROZZ_TEST_ENGINE"), "set ROZZ_TEST_ENGINE to the built executable")
class McpNativeBigPreviewTests(unittest.TestCase):
    def test_maximum_dimensions_and_double_preview_use_the_same_protocol(self):
        for protocol in (McpClient.DEFAULT_PROTOCOL_VERSION, McpClient.MODERN_PROTOCOL_VERSION):
            with self.subTest(protocol=protocol), McpClient(
                os.environ["ROZZ_TEST_ENGINE"], preset="studio", protocol_version=protocol, timeout=5.0
            ) as client:
                scene = client.scene_open()
                before = client.scene_inspect(scene["scene_id"], full=True)
                batch = {"version": 1, "commands": [
                    {"op": "modify_object", "id": "chalk", "position": [.2, 1., .1]},
                ]}
                preview = client.scene_preview(scene["scene_id"], width=512, height=512)
                self.assertEqual(len(preview["images"]), 1)
                self.assertEqual(struct.unpack_from(">II", preview["images"][0], 16), (512, 512))
                # The original server has a narrower bounds profile for drafts,
                # which can return both a before and an after image.
                with self.assertRaisesRegex(McpError, r"integer from 32 to 192") as refusal:
                    client.scene_preview_draft(
                        scene["scene_id"], scene["revision"], batch, width=512, height=512,
                    )
                self.assertEqual(refusal.exception.detail["code"], "invalid_arguments")
                draft = client.scene_preview_draft(
                    scene["scene_id"], scene["revision"], batch,
                    width=192, height=128, yaw_degrees=[0., 45.],
                )
                self.assertEqual(len(draft["images"]), 2)
                for png in draft["images"]:
                    self.assertEqual(png[:16], b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
                    self.assertEqual(struct.unpack_from(">II", png, 16), (192, 128))
                self.assertEqual(client.scene_inspect(scene["scene_id"], full=True), before)


if __name__ == "__main__":
    unittest.main()
