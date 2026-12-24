"""Revision-bound local native editor commands; no remote endpoint, path RPC or shell."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import http.client
import json
import math
import os
from pathlib import Path, PureWindowsPath
import secrets
import subprocess
import threading
import time
from typing import Any, Callable

_PROTOCOL = "2025-11-25"
_MAX_BATCH = 16 * 1024
_MAX_WRITE = _MAX_BATCH + 1024
_MAX_LINE = 16 * 1024
_MAX_DISCOVERY_LINE = 64 * 1024
_READ_CHUNK = 4096
_TOKEN_ENV = "ROZZ_EDITOR_BRIDGE_TOKEN"


class LiveEditorError(RuntimeError):
    """Stable local/remote code, with no arbitrary server text or stderr."""

    def __init__(self, code: str, message: str, *, rpc_code: int | None = None):
        self.code = code
        self.rpc_code = rpc_code
        super().__init__(message)


def _problem() -> LiveEditorError:
    return LiveEditorError("editor_protocol", "The editor returned an invalid live-editor response")


def _timeout() -> LiveEditorError:
    return LiveEditorError("editor_timeout", "The editor bridge timed out and detached; the window remains open")


def _need(condition: bool) -> None:
    if not condition:
        raise _problem()


def _object(value: Any, keys: set[str]) -> dict[str, Any]:
    _need(isinstance(value, dict) and value.keys() == keys)
    return value


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    _need(len(result) == len(pairs))
    return result


def _parse_int(text: str) -> int:
    _need(len(text) <= 21)
    return int(text)


def _parse_float(text: str) -> float:
    _need(len(text) <= 64)
    value = float(text)
    _need(math.isfinite(value))
    return value


def _parse_constant(_: str) -> Any:
    raise _problem()


def _json(raw: str | bytes) -> Any:
    try:
        # Force UTF-8 rather than allowing json.loads(bytes) to autodetect a
        # different encoding. Resource limits apply before parsing.
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        return json.loads(text, object_pairs_hook=_unique, parse_int=_parse_int,
                          parse_float=_parse_float, parse_constant=_parse_constant)
    except (ValueError, OverflowError, RecursionError):
        raise _problem() from None


def _text(value: object, limit: int) -> bool:
    if not isinstance(value, str):
        return False
    try:
        return 0 < len(value.encode("utf-8")) <= limit
    except UnicodeError:
        return False


def _typed_code(value: object) -> bool:
    return (isinstance(value, str) and 1 <= len(value) <= 64 and
            all("a" <= c <= "z" or "0" <= c <= "9" or c == "_" for c in value))


def _direct_windows_path(value: str) -> bool:
    path = PureWindowsPath(value)
    if path.drive:
        if not (len(path.drive) == 2 and path.drive[0].lower() in "abcdefghijklmnopqrstuvwxyz"
                and path.drive[1] == ":" and path.root):
            return False
    elif path.root:
        return False
    for part in path.parts[bool(path.anchor):]:
        if (part in ("..", ".") or part.endswith((".", " ")) or PureWindowsPath(part).is_reserved()
                or any(c in '<>:"/\\|?*' or ord(c) < 32 for c in part)):
            return False
    return True


def _check_windows_location(path: Path) -> None:
    import ctypes
    from ctypes import wintypes

    # Lexical UNC/device forms were refused already. Check the drive before
    # looking up any file, and never follow a junction/symlink to a share.
    drive_type = ctypes.WinDLL("kernel32", use_last_error=True).GetDriveTypeW
    drive_type.argtypes, drive_type.restype = [wintypes.LPCWSTR], wintypes.UINT
    if not _direct_windows_path(os.fspath(path)) or drive_type(path.anchor) not in (2, 3):
        raise ValueError
    for ancestor in (*reversed(path.parents), path):
        if getattr(ancestor.lstat(), "st_file_attributes", 0) & 0x400:
            raise ValueError


def _local_file(value: str | os.PathLike[str], *, executable: bool) -> Path:
    try:
        name = os.fspath(value)
        if not isinstance(name, str) or not name or "\0" in name or "://" in name:
            raise ValueError
        if os.name == "nt" and not _direct_windows_path(name):
            raise ValueError
        path = Path(name).expanduser().absolute()
        if os.name == "nt":
            _check_windows_location(path)
        path = path.resolve(strict=True)
        if not path.is_file() or (os.name == "nt" and not _direct_windows_path(os.fspath(path))):
            raise ValueError
        if not executable and path.suffix.lower() not in (".json",".rzassets"):
            raise ValueError
        # Avoid implicit .bat or shell launches, even on a trusted local path.
        if executable:
            if os.name == "nt":
                if path.suffix.lower() != ".exe":
                    raise ValueError
            elif not os.access(path, os.X_OK):
                raise ValueError
            with path.open("rb") as file:
                if file.read(2) == b"#!":
                    raise ValueError
        return path
    except (OSError, RuntimeError, TypeError, ValueError):
        raise ValueError("use a direct local editor executable and a native .json scene") from None


def _gui_environment() -> dict[str, str]:
    # Deliberately omit PATH, HOME, PYTHON*, loader overrides, provider
    # credentials and proxies. The executable and project are absolute.
    keys = {"DISPLAY", "XAUTHORITY", "LANG", "LANGUAGE", "TMP", "TEMP", "TMPDIR",
            "LC_ALL", "LC_CTYPE", "LC_MESSAGES", "LC_NUMERIC"}
    if os.name == "nt":
        keys |= {"SYSTEMROOT", "WINDIR", "SYSTEMDRIVE"}
    env = {k: v for k, v in os.environ.items() if k.upper() in keys}
    if os.name == "posix" and "DISPLAY" in env and "XAUTHORITY" not in env:
        try:
            # Preserve the normal X11 authorization default without passing
            # HOME or reading/copying the authority file.
            env["XAUTHORITY"] = os.fspath(Path.home() / ".Xauthority")
        except RuntimeError:
            pass
    return env


def _pipe_writer(fd: int) -> Callable[[bytes], int]:
    if os.name == "posix":
        os.set_blocking(fd, False)

        def write(data: bytes) -> int:
            try:
                return os.write(fd, data)
            except BlockingIOError:
                return 0

        return write
    if os.name != "nt":
        raise OSError("the editor SDK requires anonymous local pipes")

    # os.set_blocking supported Windows pipes only starting with Python 3.12.
    # This applies the same nonblocking mode to the anonymous write handle
    # BEFORE launch. No peer can leave the sole owner trapped in WriteFile.
    import ctypes
    from ctypes import wintypes
    import msvcrt

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    set_state = kernel.SetNamedPipeHandleState
    set_state.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.DWORD)] * 3
    set_state.restype = wintypes.BOOL
    handle = msvcrt.get_osfhandle(fd)
    nonblocking_byte = wintypes.DWORD(1)  # PIPE_READMODE_BYTE | PIPE_NOWAIT
    if not set_state(handle, ctypes.byref(nonblocking_byte), None, None):
        raise ctypes.WinError(ctypes.get_last_error())
    write_file = kernel.WriteFile
    write_file.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                           ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
    write_file.restype = wintypes.BOOL

    def write(data: bytes) -> int:
        written = wintypes.DWORD()
        if not write_file(handle, ctypes.c_char_p(data), len(data), ctypes.byref(written), None):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(written.value)

    return write


@dataclass
class _Exchange:
    line: bytes
    ident: int | None
    line_limit: int = _MAX_LINE
    sent: bool = False
    response: dict[str, Any] | None = None


class _Take:
    """Atomic one-way handoff for a worker's exclusive ownership of an endpoint."""

    def __init__(self, value: Any):
        self._value = value
        self._lock = threading.Lock()

    def take(self) -> Any:
        with self._lock:
            value, self._value = self._value, None
            return value


def _close_unclaimed_fd(endpoint: _Take) -> None:
    fd = endpoint.take()
    if fd is not None:
        os.close(fd)


def _close_unclaimed_stream(endpoint: _Take) -> None:
    stream = endpoint.take()
    if stream is not None:
        stream.close()


class _Pipes:
    def __init__(self, writer: _Take, write: Callable[[bytes], int], reader: _Take):
        self.cv = threading.Condition()
        self.stopped = threading.Event()
        # Do not keep errors with tracebacks that retain pipe/frame buffers.
        self.error: tuple[str, str, int | None] | None = None
        self.pending: _Exchange | None = None
        self.next_write: _Exchange | None = None
        self._writer_end = writer
        self._reader_end = reader
        self._write = write

    def start(self) -> None:
        threading.Thread(target=self._send, name="rozz-live-stdin", daemon=True).start()
        threading.Thread(target=self._receive, name="rozz-live-stdout", daemon=True).start()

    def raise_if_closed(self) -> None:
        with self.cv:
            if self.error is not None:
                code, message, rpc = self.error
                raise LiveEditorError(code, message, rpc_code=rpc)

    def _retire_locked(self, error: LiveEditorError) -> None:
        if self.error is None:
            self.error = error.code, str(error), error.rpc_code
            self.pending = self.next_write = None
            self.stopped.set()
            self.cv.notify_all()

    def retire(self, error: LiveEditorError) -> None:
        with self.cv:
            self._retire_locked(error)

    def call(self, line: bytes, ident: int | None, end: float, *, discovery: bool = False) -> dict[str, Any] | None:
        exchange = _Exchange(line, ident, _MAX_DISCOVERY_LINE if discovery else _MAX_LINE)
        if not 0 < len(line) <= _MAX_WRITE:
            raise _problem()
        with self.cv:
            if self.error is not None:
                code, message, rpc = self.error
                raise LiveEditorError(code, message, rpc_code=rpc)
            if self.pending is not None or self.next_write is not None:
                raise LiveEditorError("editor_busy", "Only one editor request may be in flight")
            self.pending = self.next_write = exchange
            self.cv.notify_all()
            while self.error is None:
                remaining = end - time.monotonic()
                if remaining <= 0.0:
                    self._retire_locked(_timeout())
                    break
                if (ident is None and exchange.sent) or exchange.response is not None:
                    self.pending = None
                    return exchange.response
                self.cv.wait(remaining)
            assert self.error is not None
            code, message, rpc = self.error
            raise LiveEditorError(code, message, rpc_code=rpc)

    def _send(self) -> None:
        fd = self._writer_end.take()
        if fd is None:
            return
        try:
            while not self.stopped.is_set():
                with self.cv:
                    self.cv.wait_for(lambda: self.next_write is not None or self.stopped.is_set())
                    if self.stopped.is_set():
                        return
                    exchange, self.next_write = self.next_write, None
                    assert exchange is not None
                sent = 0
                while sent < len(exchange.line):
                    if self.stopped.is_set():
                        return
                    written = self._write(exchange.line[sent:])
                    if not 0 <= written <= len(exchange.line) - sent:
                        raise OSError("invalid nonblocking pipe write length")
                    if written:
                        sent += written
                    else:
                        self.stopped.wait(0.01)
                with self.cv:
                    exchange.sent = True
                    self.cv.notify_all()
        except Exception:
            self.retire(LiveEditorError("editor_pipe_failed", "The editor bridge could not write to its pipe"))
        finally:
            # Only this worker closes a live writer. Nonblocking I/O means
            # closing never has to wait for the other end to read.
            try:
                os.close(fd)
            except OSError:
                pass

    def _complete(self, raw: bytes) -> None:
        response = _json(raw)
        _need(isinstance(response, dict) and response.get("jsonrpc") == "2.0"
              and type(response.get("id")) is int
              and response.keys() in ({"jsonrpc", "id", "result"}, {"jsonrpc", "id", "error"}))
        with self.cv:
            if self.stopped.is_set():
                return
            exchange = self.pending
            _need(exchange is not None and exchange.ident == response["id"])
            # The peer can read our LF and answer before the writer regains
            # Python execution. Its transport still had to finish the write.
            self.cv.wait_for(lambda: exchange.sent or self.stopped.is_set())
            if not self.stopped.is_set():
                _need(exchange.response is None and self.pending is exchange)
                exchange.response = response
                self.cv.notify_all()

    def _receive(self) -> None:
        stdout = self._reader_end.take()
        if stdout is None:
            return
        pending = bytearray()
        try:
            with stdout:
                while data := stdout.read(_READ_CHUNK):
                    if self.stopped.is_set():
                        pending.clear()
                        continue
                    start = 0
                    try:
                        while start < len(data) and not self.stopped.is_set():
                            lf = data.find(b"\n", start)
                            stop = len(data) if lf < 0 else lf
                            width = stop - start
                            with self.cv:
                                cap = self.pending.line_limit if self.pending is not None else _MAX_LINE
                            _need(len(pending) + width <= cap)
                            pending.extend(data[start:stop])
                            if lf < 0:
                                break
                            self._complete(bytes(pending))
                            pending.clear()
                            start = stop + 1
                    except LiveEditorError as e:
                        self.retire(e)
                        pending.clear()
                        # A retired bridge never parses another frame, but
                        # draining/discarding keeps the editor independent of
                        # simultaneous late writes and its own lifecycle.
                self.retire(_problem() if pending else
                            LiveEditorError("editor_eof", "The editor closed its bridge output"))
        except Exception:
            self.retire(LiveEditorError("editor_pipe_failed", "The editor bridge could not read its pipe"))



def _identifier(x: object) -> bool:
    return _text(x, 64) and isinstance(x, str) and all(c.isalnum() or c in "_.-" for c in x)


def _revision(x: object) -> bool:
    return (isinstance(x, str) and 1 <= len(x) <= 20 and x[0] != "0"
            and x.isascii() and x.isdecimal() and int(x) < (1 << 64))


def _state(value: Any) -> dict[str, Any]:
    state = _object(value, {"revision", "dirty", "editable", "objects"})
    _need(_revision(state["revision"]) and type(state["dirty"]) is bool and type(state["editable"]) is bool
          and isinstance(state["objects"], list) and len(state["objects"]) <= 8)
    seen = set()
    for item in state["objects"]:
        obj = _object(item, {"id", "roughness"})
        ident, material = obj["id"], obj["roughness"]
        _need(_identifier(ident) and ident not in seen and type(material) in (float, int)
              and 0.0 <= material <= 1.0)
        seen.add(ident)
    return state


def _edit(revision: str, object_id: str, roughness: float) -> dict[str, Any]:
    if not _revision(revision) or not _identifier(object_id):
        raise ValueError("use the current decimal editor revision and an admitted object ID")
    if type(roughness) not in (float, int) or not 0.04 <= roughness <= 1.0:
        raise ValueError("roughness must be a finite number from 0.04 to 1.0")
    return {"revision": revision, "object_id": object_id, "roughness": roughness}


def _checkpoint_name(name: str) -> str:
    if (not isinstance(name, str) or not 6 <= len(name) <= 96 or not name.isascii()
            or not name[0].isalnum() or not name.lower().endswith(".json")
            or any(not (c.isalnum() or c in "._-") for c in name)
            or PureWindowsPath(name).is_reserved()):
        raise ValueError("use a portable sibling checkpoint filename ending in .json")
    return name


def _batch(revision: str, commands: list[dict[str, Any]]) -> dict[str, Any]:
    """Shape/size guard; the engine is authoritative about geometry and scene semantics."""
    if not _revision(revision) or not isinstance(commands, list) or not 1 <= len(commands) <= 32:
        raise ValueError("use the current revision and 1 to 32 editor commands")
    for i, command in enumerate(commands):
        if not isinstance(command, dict):
            raise ValueError("editor command must be an object")
        op = command.get("op")
        if op == "load_project" and i == 0 and set(command) == {"op"}:
            pass
        elif op == "save_project" and i == len(commands)-1 and set(command) == {"op"}:
            pass
        elif op not in ("create_object", "modify_object", "delete_object", "set_camera", "set_light", "sculpt_mesh", "simplify_mesh", "unwrap_mesh"):
            raise ValueError("unsupported operation, project path or project command order")
    data = {"revision":revision, "commands":commands}
    try:
        # Keep the byte bound identical for stdio, REST and WebSocket clients.
        if len(json.dumps(data, separators=(",", ":"), allow_nan=False).encode("ascii")) > _MAX_BATCH:
            raise ValueError("editor batch exceeds 16 KiB")
    except (TypeError, OverflowError, RecursionError):
        raise ValueError("editor batch must be bounded JSON") from None
    return data


class LiveEditorClient:
    """Open a local editor and apply explicitly scoped, revision-bound transactions.

    By default only inherited MCP stdio is connected. ``loopback=True`` also
    enables its private ephemeral REST/WebSocket listener. Close detaches this
    client and listener, never the editor or its unsaved document.
    """

    def __init__(self, executable: str | os.PathLike[str], *, scene: str | os.PathLike[str],
                 timeout: float = 5.0, loopback: bool = False, project_copy: str | None = None,
                 asset_page: int | None = None):
        if type(timeout) not in (float, int) or not 0 < timeout <= 60 or type(loopback) is not bool:
            raise ValueError("expected bounded timeout and a Boolean loopback choice")
        exe = _local_file(executable, executable=True)
        project = _local_file(scene, executable=False)
        self._interval = float(timeout)
        self._next_id = 1
        self._gate = threading.Lock()
        self._token = secrets.token_hex(32) if loopback else None
        self._port: int | None = None
        args = [os.fspath(exe), "window", "--scene", os.fspath(project), "--editor-bridge"]
        if asset_page is not None:
            if (type(asset_page) is not int or not 0 <= asset_page < (1 << 32)
                    or project.suffix.lower() != ".rzassets"):
                raise ValueError("asset_page must select one page of a .rzassets project")
            args += ["--asset-page", str(asset_page)]
        if project_copy is not None:
            name = _checkpoint_name(project_copy)
            if name.casefold() == project.name.casefold():
                raise ValueError("project_copy must differ from the open original")
            args += ["--editor-project-copy", name]
        env = _gui_environment()
        if self._token is not None:
            args.append("--editor-loopback")
            env[_TOKEN_ENV] = self._token
        with ExitStack() as cleanup:
            try:
                read_fd, write_fd = os.pipe()
                reader_fd, writer = _Take(read_fd), _Take(write_fd)
                cleanup.callback(_close_unclaimed_fd, reader_fd)
                cleanup.callback(_close_unclaimed_fd, writer)
                write = _pipe_writer(write_fd)
                ownership = ({"start_new_session": True} if os.name == "posix" else
                             {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS})
                end = time.monotonic() + self._interval
                child = subprocess.Popen(
                    args, stdin=read_fd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    env=env, bufsize=0, close_fds=True, shell=False, **ownership,
                )
            except OSError:
                raise LiveEditorError("editor_launch", "Could not safely launch the local live editor") from None
            _close_unclaimed_fd(reader_fd)
            assert child.stdout is not None
            reader = _Take(child.stdout)
            cleanup.callback(_close_unclaimed_stream, reader)
            self._process = child
            self._pipes = _Pipes(writer, write, reader)
            try:
                self._pipes.start()
                hello = _object(self._rpc("initialize", {
                    "protocolVersion": _PROTOCOL,
                    "capabilities": {},
                    "clientInfo": {"name": "rozzmodeling-live-sdk", "version": "2.0"},
                }, end), {"protocolVersion", "capabilities", "serverInfo", "instructions"})
                server = _object(hello["serverInfo"], {"name", "version"})
                _need(hello["protocolVersion"] == _PROTOCOL and hello["capabilities"] == {"tools": {}}
                      and server["name"] == "rozzmodeling" and _text(server["version"], 64)
                      and _text(hello["instructions"], 1024))
                self._rpc("notifications/initialized", None, end, notice=True)
                tools = _object(self._rpc("tools/list", {}, end), {"tools"})["tools"]
                _need(isinstance(tools, list) and len(tools) in (2, 3) and
                      all(isinstance(t, dict) and isinstance(t.get("name"), str) for t in tools) and
                      {t["name"] for t in tools} in ({"editor_state", "editor_set_roughness"},
                        {"editor_state", "editor_set_roughness", "editor_commands"}) and
                      len({t["name"] for t in tools}) == len(tools))
                self._supports_commands = any(t["name"] == "editor_commands" for t in tools)
                result = _object(self._tool("editor_state", {}, end), {"state", "port"})
                _state(result["state"])
                port = result["port"]
                _need((loopback and type(port) is int and 1 <= port <= 65535) or (not loopback and port is None))
                self._port = port
                if time.monotonic() >= end:
                    raise _timeout()
            except BaseException:
                self.close()
                raise

    @property
    def pid(self) -> int:
        return self._process.pid

    @property
    def closed(self) -> bool:
        return self._pipes.stopped.is_set()

    def close(self) -> None:
        self._pipes.retire(LiveEditorError("editor_detached", "The local live editor client detached"))
        self._token = None

    def __enter__(self) -> LiveEditorClient:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _rpc(self, method: str, params: dict[str, Any] | None, end: float,
             *, notice: bool = False) -> Any:
        request: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if notice:
            i = None
        else:
            i = self._next_id
            _need(i <= (1 << 31) - 1)
            self._next_id += 1
            request["id"] = i
        if params is not None:
            request["params"] = params
        response = self._pipes.call(json.dumps(request, separators=(",", ":"), allow_nan=False).encode("ascii") + b"\n",
                                    i, end, discovery=method == "tools/list")
        if response is None:
            return None
        if "error" in response:
            problem = response["error"]
            _need(isinstance(problem, dict) and type(problem.get("code")) is int
                  and -(1 << 31) <= problem["code"] < (1 << 31))
            raise LiveEditorError("editor_rpc_error", "The live editor rejected the RPC", rpc_code=problem["code"])
        return response["result"]

    def _tool(self, name: str, arguments: dict[str, Any], end: float) -> dict[str, Any]:
        response = _object(self._rpc("tools/call", {"name": name, "arguments": arguments}, end),
                           {"isError", "structuredContent", "content"})
        data, content = response["structuredContent"], response["content"]
        _need(isinstance(data, dict) and type(response["isError"]) is bool
              and isinstance(content, list) and len(content) == 1)
        text = _object(content[0], {"type", "text"})
        _need(text["type"] == "text" and _text(text["text"], _MAX_LINE) and _json(text["text"]) == data)
        if response["isError"]:
            error = _object(_object(data, {"error"})["error"], {"code"})["code"]
            _need(_typed_code(error))
            raise LiveEditorError(error, "The live editor declined this transaction")
        self._pipes.raise_if_closed()
        return data

    def _mcp(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if not self._gate.acquire(blocking=False):
            raise LiveEditorError("editor_busy", "Only one MCP request may be in flight")
        try:
            return self._tool(name, arguments, time.monotonic() + self._interval)
        except (KeyboardInterrupt, SystemExit):
            self.close()
            raise
        except LiveEditorError as e:
            if e.code in ("editor_timeout", "editor_protocol"):
                self.close()
            raise
        finally:
            self._gate.release()

    def state(self) -> dict[str, Any]:
        """Get the current editor revision and its small set of admitted targets."""
        try:
            result = _object(self._mcp("editor_state", {}), {"state", "port"})
            _need(result["port"] == self._port)
            return _state(result["state"])
        except LiveEditorError as e:
            if e.code == "editor_protocol":
                self.close()
            raise

    def set_roughness(self, revision: str, object_id: str, roughness: float) -> dict[str, Any]:
        """Set a plain object's roughness in the open window; nothing is saved."""
        try:
            return _state(_object(self._mcp("editor_set_roughness", _edit(revision, object_id, roughness)),
                                  {"state"})["state"])
        except LiveEditorError as e:
            if e.code == "editor_protocol":
                self.close()
            raise

    def commands(self, revision: str, commands: list[dict[str, Any]]) -> dict[str, Any]:
        """One native scene transaction/Undo. Only a granted checkpoint can be loaded/saved."""
        data = _batch(revision, commands)
        if not self._supports_commands:
            raise LiveEditorError("editor_commands_unavailable", "This editor has no command-batch capability")
        try:
            return _state(_object(self._mcp("editor_commands", data), {"state"})["state"])
        except LiveEditorError as e:
            if e.code == "editor_protocol":
                self.close()
            raise

    def rest_commands(self, revision: str, commands: list[dict[str, Any]]) -> dict[str, Any]:
        """The same transaction contract over explicitly enabled authenticated localhost REST."""
        return self._rest("POST", "/commands", _batch(revision, commands))

    def _loopback(self) -> tuple[int, dict[str, str]]:
        self._pipes.raise_if_closed()
        if self._port is None or self._token is None:
            raise LiveEditorError("editor_loopback_disabled", "Start the editor with loopback explicitly enabled")
        return self._port, {"Authorization": "Bearer " + self._token}

    def _rest(self, method: str, path: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
        port, headers = self._loopback()
        body = None if data is None else json.dumps(data, separators=(",", ":")).encode("ascii")
        if body is not None:
            headers["Content-Type"] = "application/json"
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=self._interval)
        try:
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            # No redirects or generic URL entry point; no response body larger
            # than the local editor's fixed small scene reference profile.
            raw = response.read(_MAX_LINE + 1)
            _need(0 < len(raw) <= _MAX_LINE)
            payload = _json(raw)
            if response.status != 200:
                reject = _object(payload, {"ok", "error"})
                _need(reject["ok"] is False and _typed_code(reject["error"]))
                raise LiveEditorError(reject["error"], "The local editor REST edit/read was declined")
            payload = _object(payload, {"ok", "state"})
            _need(payload["ok"] is True)
            return _state(payload["state"])
        except (KeyboardInterrupt, SystemExit):
            self.close()
            raise
        except OSError:
            # Wire outcome is unknown: never retry a potentially accepted
            # write. Ask state on a new explicit request if still connected.
            raise LiveEditorError("editor_rest_interrupted", "Local REST reply unavailable; read the current revision") from None
        finally:
            connection.close()

    def rest_state(self) -> dict[str, Any]:
        return self._rest("GET", "/state")

    def rest_set_roughness(self, revision: str, object_id: str, roughness: float) -> dict[str, Any]:
        return self._rest("POST", "/material/roughness", _edit(revision, object_id, roughness))

    @staticmethod
    def websocket_command_message(revision: str, commands: list[dict[str, Any]]) -> str:
        """Validated text for this editor's authenticated /events connection."""
        return json.dumps(_batch(revision, commands), separators=(",", ":"), allow_nan=False)

    def event_connection(self) -> tuple[str, dict[str, str]]:
        """Private URL and headers for a local WebSocket client. Do not log them."""
        port, headers = self._loopback()
        return f"ws://127.0.0.1:{port}/events", headers
