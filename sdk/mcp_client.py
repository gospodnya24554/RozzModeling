"""Stdlib MCP stdio client for RozzModeling's bounded in-process JSON-RPC server."""
from __future__ import annotations

import base64
import json
import math
import os
import queue
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

PathLikeStr = str | os.PathLike[str]


class McpError(RuntimeError):
    """Raised on JSON-RPC protocol errors or tool execution errors."""

    def __init__(self, message: str, *, code: int | None = None, detail: Any = None):
        self.code = code
        self.detail = detail
        super().__init__(message)


def _checked_timeout(timeout: float) -> float:
    try:
        seconds = float(timeout)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("MCP timeout must be a positive finite number of seconds") from exc
    if not math.isfinite(seconds) or seconds <= 0.0:
        raise ValueError("MCP timeout must be a positive finite number of seconds")
    return seconds


class _PipeError(Exception):
    """Unusable transport, as opposed to a server RPC error."""

    def __init__(self, message: str, *, include_stderr: bool = False):
        self.include_stderr = include_stderr
        super().__init__(message)


@dataclass
class _Exchange:
    line: bytes
    request_id: int | None
    reply: queue.Queue[tuple[float, Any, Exception | None]] = field(
        default_factory=lambda: queue.Queue(maxsize=1)
    )


class _Stdio:
    """Portable blocking pipe workers; the caller owns the clock and the child."""

    _STDERR_TAIL = 16 * 1024
    _EOF_GRACE = .25
    _TERM_GRACE = .15
    _KILL_GRACE = .50
    _PIPE_GRACE = .25

    def __init__(self, proc: subprocess.Popen[bytes]):
        self.proc = proc
        self.jobs: queue.Queue[_Exchange | None] = queue.Queue(maxsize=1)
        self.stopping = threading.Event()
        self.pending_lock = threading.Lock()
        self.pending: _Exchange | None = None
        self.stderr_lock = threading.Lock()
        self.stderr_tail = bytearray()
        self.wire = threading.Thread(target=self._serve, name="rozz-mcp-stdio", daemon=True)
        self.diagnostics = threading.Thread(target=self._drain_stderr, name="rozz-mcp-stderr", daemon=True)

    def start(self) -> None:
        self.diagnostics.start()
        self.wire.start()

    def submit(self, job: _Exchange) -> None:
        with self.pending_lock:
            if self.stopping.is_set():
                raise McpError("MCP process is not running")
            if self.pending is not None:
                raise McpError("MCP client already has a pending stdio exchange")
            try:
                self.jobs.put_nowait(job)
            except queue.Full as exc:
                raise McpError("MCP client already has a pending stdio exchange") from exc
            self.pending = job

    def _deliver(self, job: _Exchange, resp: Any, error: Exception | None) -> None:
        with self.pending_lock:
            if self.pending is job:
                self.pending = None
                job.reply.put_nowait((time.monotonic(), resp, error))

    def _serve(self) -> None:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        # Exclusive ownership: the calling thread never tries to close a
        # buffered pipe whose lock a blocked read or write might still hold.
        try:
            with self.proc.stdin as stdin, self.proc.stdout as stdout:
                while not self.stopping.is_set():
                    job = self.jobs.get()
                    if job is None or self.stopping.is_set():
                        return
                    try:
                        try:
                            stdin.write(job.line)
                            stdin.flush()
                        except OSError as exc:
                            raise _PipeError(f"failed to write to MCP stdin: {exc}") from exc
                        resp = None
                        if job.request_id is not None:
                            while not self.stopping.is_set():
                                try:
                                    raw = stdout.readline()
                                except OSError as exc:
                                    raise _PipeError(f"failed to read from MCP stdout: {exc}") from exc
                                if not raw:
                                    raise _PipeError(
                                        "MCP server closed stdout unexpectedly", include_stderr=True
                                    )
                                if not raw.endswith(b"\n"):
                                    raise _PipeError(
                                        "MCP server returned an unterminated stdout frame", include_stderr=True
                                    )
                                resp = json.loads(raw.decode("utf-8"))
                                if resp.get("id") == job.request_id:
                                    break
                    except Exception as exc:
                        self._deliver(job, None, exc)
                        if isinstance(exc, _PipeError):
                            return
                    else:
                        self._deliver(job, resp, None)
        except OSError:
            # Closing the writer after a broken pipe can try to flush again.
            pass

    def _drain_stderr(self) -> None:
        assert self.proc.stderr is not None
        try:
            with self.proc.stderr as stream:
                while chunk := stream.read1(8192):
                    with self.stderr_lock:
                        self.stderr_tail.extend(chunk)
                        del self.stderr_tail[:max(0, len(self.stderr_tail) - self._STDERR_TAIL)]
        except OSError:
            pass

    def diagnostic(self) -> str:
        with self.stderr_lock:
            return self.stderr_tail.decode("utf-8", errors="replace").strip()

    def _wait(self, grace: float) -> bool:
        try:
            self.proc.wait(timeout=grace)
            return True
        except subprocess.TimeoutExpired:
            return False

    def close(self, *, abort: bool) -> None:
        with self.pending_lock:
            self.stopping.set()
            if self.pending is not None:
                job, self.pending = self.pending, None
                job.reply.put_nowait((time.monotonic(), None, _PipeError("MCP process is not running")))
            try:
                self.jobs.put_nowait(None)
            except queue.Full:
                pass
        if self.proc.poll() is None and (abort or not self._wait(self._EOF_GRACE)):
            for stop, grace in ((self.proc.terminate, self._TERM_GRACE), (self.proc.kill, self._KILL_GRACE)):
                try:
                    stop()
                except OSError:
                    pass  # The child can exit between poll and signal.
                if self._wait(grace):
                    break
        join_by = time.monotonic() + self._PIPE_GRACE
        for worker, pipes in ((self.wire, (self.proc.stdin, self.proc.stdout)),
                              (self.diagnostics, (self.proc.stderr,))):
            if worker.ident is None:
                # Only a failure to start this worker leaves these pipes owned
                # by the caller. Never close a live worker's pipes here.
                for pipe in pipes:
                    if pipe is not None:
                        try:
                            pipe.close()
                        except OSError:
                            pass
            elif worker.is_alive():
                worker.join(timeout=max(0.0, join_by - time.monotonic()))


class McpClient:
    """Synchronous NDJSON client matching `rozzmodeling mcp` (src/mcp.rs).

    The timeout covers each exchange (and the startup handshake as a whole).
    A timeout closes the direct child with a bounded cleanup grace. The request
    may have been received; it is never retried. Call start() for a new session.
    Exchanges are serialized; close can interrupt one that is pending.
    A descendant that inherits a pipe is not owned by the client; a daemon pipe
    worker may remain until that descendant closes it. Close never waits for it.
    """

    DEFAULT_PROTOCOL_VERSION = "2025-11-25"
    MODERN_PROTOCOL_VERSION = "2026-07-28"

    def __init__(
        self,
        executable: PathLikeStr,
        *,
        scene: PathLikeStr | None = None,
        preset: str | None = None,
        client_name: str = "rozzmodeling-py-sdk",
        client_version: str = "1.1.0",
        protocol_version: str = DEFAULT_PROTOCOL_VERSION,
        timeout: float = 60.0,
    ):
        self.executable = Path(executable).expanduser().resolve(strict=True)
        if not self.executable.is_file():
            raise ValueError("engine executable must be a file")
        if scene is not None and preset is not None:
            raise ValueError("specify at most one of scene or preset")
        self.scene = Path(scene) if scene is not None else None
        self.preset = preset
        self.client_name = client_name
        self.client_version = client_version
        self.protocol_version = protocol_version
        self.timeout = _checked_timeout(timeout)
        self._stdio: _Stdio | None = None
        self._lifecycle_lock = threading.Lock()
        self._exchange_lock = threading.Lock()
        self._next_id = 1
        self.server_info: dict[str, Any] | None = None

    def start(self) -> dict[str, Any]:
        argv = [str(self.executable), "mcp"]
        if self.scene is not None:
            argv.extend(["--scene", str(self.scene)])
        elif self.preset is not None:
            argv.extend(["--preset", self.preset])
        deadline = time.monotonic() + _checked_timeout(self.timeout)
        stdio: _Stdio | None = None
        try:
            with self._lifecycle_lock:
                if self._stdio is not None:
                    raise McpError("MCP client is already started")
                self.server_info = None
                proc = subprocess.Popen(
                    argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
                )
                stdio = self._stdio = _Stdio(proc)
                stdio.start()
            if self.protocol_version == self.MODERN_PROTOCOL_VERSION:
                init_result = self._request("server/discover", {}, deadline=deadline, expected=stdio)
                if self.protocol_version not in init_result.get("supportedVersions", ()):
                    raise McpError("MCP server did not advertise the requested modern protocol")
            else:
                init_result = self._request(
                    "initialize",
                    {
                        "protocolVersion": self.protocol_version,
                        "capabilities": {},
                        "clientInfo": {"name": self.client_name, "version": self.client_version},
                    },
                    deadline=deadline,
                    expected=stdio,
                )
                self._notify("notifications/initialized", {}, deadline=deadline, expected=stdio)
            with self._lifecycle_lock:
                if self._stdio is not stdio:
                    raise McpError("MCP process is not running")
                self.server_info = init_result
        except BaseException:
            if stdio is not None:
                self._disconnect(stdio, abort=False)
            raise
        return init_result

    def close(self) -> None:
        self._disconnect(None, abort=False)

    def __enter__(self) -> "McpClient":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _disconnect(self, expected: _Stdio | None, *, abort: bool) -> None:
        with self._lifecycle_lock:
            stdio = self._stdio
            if stdio is None or (expected is not None and expected is not stdio):
                return
            self._stdio = None
        stdio.close(abort=abort)

    def _exchange(
        self, payload: dict[str, Any], request_id: int | None, deadline: float | None, expected: _Stdio | None
    ) -> Any:
        stdio = self._stdio
        if stdio is None or (expected is not None and expected is not stdio):
            raise McpError("MCP process is not running")
        if not self._exchange_lock.acquire(blocking=False):
            raise McpError("MCP client already has a pending stdio exchange")
        try:
            seconds = _checked_timeout(self.timeout)
            expires = deadline if deadline is not None else time.monotonic() + seconds
            line = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
            job = _Exchange(line, request_id)
            if time.monotonic() < expires:
                stdio.submit(job)
                while (left := expires - time.monotonic()) > 0.0:
                    try:
                        done_at, resp, error = job.reply.get(timeout=min(left, .25))
                    except queue.Empty:
                        continue
                    if done_at <= expires:
                        if isinstance(error, _PipeError):
                            self._disconnect(stdio, abort=True)
                            # stderr is continuously drained; no wait for
                            # diagnostic EOF is necessary on the caller.
                            suffix = f": {stdio.diagnostic()}" if error.include_stderr else ""
                            raise McpError(f"{error}{suffix}") from error
                        if error is not None:
                            raise error
                        return resp
                    break
            self._disconnect(stdio, abort=True)
            raise McpError(f"MCP {payload['method']} timed out after {seconds:g} seconds")
        except KeyboardInterrupt:
            self._disconnect(stdio, abort=True)
            raise
        finally:
            self._exchange_lock.release()

    def _notify(
        self, method: str, params: dict[str, Any] | None = None, *,
        deadline: float | None = None, expected: _Stdio | None = None,
    ) -> None:
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self._exchange(msg, None, deadline, expected)

    def _request(
        self, method: str, params: dict[str, Any] | None = None, *,
        deadline: float | None = None, expected: _Stdio | None = None,
    ) -> dict[str, Any]:
        if self._stdio is None:
            raise McpError("MCP process is not running")
        req_id = self._next_id
        self._next_id += 1
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if self.protocol_version == self.MODERN_PROTOCOL_VERSION:
            params = {**(params or {}), "_meta": {
                "io.modelcontextprotocol/protocolVersion": self.protocol_version,
                "io.modelcontextprotocol/clientCapabilities": {},
            }}
        if params is not None:
            msg["params"] = params
        resp = self._exchange(msg, req_id, deadline, expected)
        if "error" in resp:
            err = resp["error"]
            raise McpError(
                str(err.get("message", "MCP RPC error")),
                code=err.get("code"),
                detail=err.get("data"),
            )
        return resp["result"]

    def ping(self) -> dict[str, Any]:
        return self._request("ping", {})

    def list_tools(self) -> list[dict[str, Any]]:
        result = self._request("tools/list", {})
        return list(result.get("tools", []))

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        result = self._request(
            "tools/call",
            {"name": name, "arguments": {} if arguments is None else arguments},
        )
        if result.get("isError"):
            structured = self.extract_structured(result)
            err = structured.get("error", structured) if isinstance(structured, dict) else structured
            msg = err.get("message", "MCP tool error") if isinstance(err, dict) else str(err)
            raise McpError(str(msg), detail=err)
        return result

    @staticmethod
    def extract_structured(tool_result: dict[str, Any]) -> dict[str, Any]:
        if isinstance(tool_result.get("structuredContent"), dict):
            return tool_result["structuredContent"]
        for item in tool_result.get("content", []):
            if isinstance(item, dict) and item.get("type") == "text":
                try:
                    parsed = json.loads(item["text"])
                    if isinstance(parsed, dict):
                        return parsed
                except (ValueError, KeyError):
                    continue
        return {}

    @staticmethod
    def extract_images(tool_result: dict[str, Any]) -> list[bytes]:
        images: list[bytes] = []
        for item in tool_result.get("content", []):
            if isinstance(item, dict) and item.get("type") == "image" and "data" in item:
                images.append(base64.b64decode(item["data"]))
        return images

    # --- Typed wrappers; newer tools are also available through call_tool ---

    def scene_open(self) -> dict[str, Any]:
        return self.extract_structured(self.call_tool("scene_open", {}))

    def scene_close(self, scene_id: str) -> dict[str, Any]:
        return self.extract_structured(self.call_tool("scene_close", {"scene_id": scene_id}))

    def scene_inspect(self, scene_id: str, *, full: bool = False) -> dict[str, Any]:
        return self.extract_structured(
            self.call_tool("scene_inspect", {"scene_id": scene_id, "full": full})
        )

    def scene_inspect_rig(self, scene_id: str, *, actor: str | None = None) -> dict[str, Any]:
        args: dict[str, Any] = {"scene_id": scene_id}
        if actor is not None:
            args["actor"] = actor
        return self.extract_structured(self.call_tool("scene_inspect_rig", args))

    def scene_pick_rig_surface(
        self,
        scene_id: str,
        origin: Sequence[float],
        direction: Sequence[float],
        *,
        actor: str | None = None,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {
            "scene_id": scene_id,
            "origin": [float(v) for v in origin],
            "direction": [float(v) for v in direction],
        }
        if actor is not None:
            args["actor"] = actor
        return self.extract_structured(self.call_tool("scene_pick_rig_surface", args))

    def scene_locate_static_bend_anchor(
        self,
        scene_id: str,
        expected_revision: int,
        preview_receipt: str,
        pixel: Sequence[int],
    ) -> dict[str, Any]:
        return self.extract_structured(
            self.call_tool(
                "scene_locate_static_bend_anchor",
                {
                    "scene_id": scene_id,
                    "expected_revision": int(expected_revision),
                    "preview_receipt": preview_receipt,
                    "pixel": [int(pixel[0]), int(pixel[1])],
                },
            )
        )

    def scene_apply(
        self, scene_id: str, expected_revision: int, batch: dict[str, Any]
    ) -> dict[str, Any]:
        return self.extract_structured(
            self.call_tool(
                "scene_apply",
                {
                    "scene_id": scene_id,
                    "expected_revision": int(expected_revision),
                    "batch": batch,
                },
            )
        )

    def scene_validate(
        self,
        scene_id: str,
        *,
        batch: dict[str, Any] | None = None,
        quality: bool = False,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {"scene_id": scene_id, "quality": quality}
        if batch is not None:
            args["batch"] = batch
        return self.extract_structured(self.call_tool("scene_validate", args))

    def scene_undo(self, scene_id: str, expected_revision: int) -> dict[str, Any]:
        return self.extract_structured(
            self.call_tool(
                "scene_undo",
                {"scene_id": scene_id, "expected_revision": int(expected_revision)},
            )
        )

    def scene_redo(self, scene_id: str, expected_revision: int) -> dict[str, Any]:
        return self.extract_structured(
            self.call_tool(
                "scene_redo",
                {"scene_id": scene_id, "expected_revision": int(expected_revision)},
            )
        )

    def scene_preview(
        self,
        scene_id: str,
        *,
        width: int = 320,
        height: int = 180,
        yaw_deg: float = 0.0,
        saved_joint_pose: bool = False,
        actor: str | None = None,
        pick_receipt: bool = False,
        custom_joint_pose: str | dict[str, Any] | None = None,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {
            "scene_id": scene_id,
            "width": int(width),
            "height": int(height),
            "yaw_deg": float(yaw_deg),
        }
        if saved_joint_pose:
            args["saved_joint_pose"] = True
        if actor is not None:
            args["actor"] = actor
        if pick_receipt:
            args["pick_receipt"] = True
        if isinstance(custom_joint_pose, str):
            if type(expected_revision) is not int:
                raise ValueError("a named custom joint pose requires expected_revision")
            args["custom_joint_pose"] = {
                "joint_id": custom_joint_pose,
                "expected_revision": expected_revision,
            }
        elif expected_revision is not None:
            raise ValueError("provide expected_revision inside the custom_joint_pose selector")
        elif custom_joint_pose is not None:
            args["custom_joint_pose"] = custom_joint_pose
        raw = self.call_tool("scene_preview", args)
        return {
            "data": self.extract_structured(raw),
            "images": self.extract_images(raw),
            "raw": raw,
        }

    def scene_preview_draft(
        self,
        scene_id: str,
        expected_revision: int,
        batch: dict[str, Any],
        *,
        width: int = 320,
        height: int = 180,
        yaw_degrees: Sequence[float] = (0.0, 45.0),
    ) -> dict[str, Any]:
        raw = self.call_tool(
            "scene_preview_draft",
            {
                "scene_id": scene_id,
                "expected_revision": int(expected_revision),
                "batch": batch,
                "width": int(width),
                "height": int(height),
                "yaw_degrees": [float(yaw_degrees[0]), float(yaw_degrees[1])],
            },
        )
        return {
            "data": self.extract_structured(raw),
            "images": self.extract_images(raw),
            "raw": raw,
        }
