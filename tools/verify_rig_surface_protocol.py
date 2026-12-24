"""Test the new read-only CLI and MCP capabilities against a real pinned ELF."""
from pathlib import Path
import argparse
import json
import os
import subprocess

def jrun(binary, args, *, payload=None):
    return subprocess.run(
        [str(binary), *args], input=payload, text=True, capture_output=True, timeout=20,
        env={k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")},
    )

def cli_endpoint(binary):
    cp = jrun(binary, ["pick-rig-surface", "--preset", "human", "--origin", "0.083,1.02,0.5",
                       "--direction", "0,0,-1", "--actor", "adult_manikin"])
    assert cp.returncode == 0 and not cp.stderr, (cp.returncode, cp.stderr.strip())
    surface = json.loads(cp.stdout)["surface"]
    assert surface["actor"] == "adult_manikin"
    assert surface["space"] == "object_local_m" and surface["state"] == "unbent_morphed_bind"
    hit = surface["hit"]
    assert hit["triangle_index"] == 21472, hit
    assert hit["vertex_indices"] == [10812, 10988, 10987], hit
    assert abs(hit["anchor_m"][2] - 0.017570079) < 1e-6, hit
    return hit

def mcp_endpoint(binary):
    caller = {"io.modelcontextprotocol/protocolVersion": "2026-07-28",
              "io.modelcontextprotocol/clientCapabilities": {}}
    requested = {"scene_id": "scene_" + "0" * 32, "actor": "adult_manikin",
                 "origin_local_m": [0.083, 1.02, 0.5], "direction_local": [0, 0, -1]}
    payload = "".join(
        json.dumps({"jsonrpc": "2.0", "id": n, "method": method,
                    "params": {"_meta": caller, **params}}) + "\n"
        for n, method, params in [
            (1, "tools/list", {}),
            (2, "tools/call", {"name": "scene_pick_rig_surface", "arguments": requested}),
        ]
    )
    cp = jrun(binary, ["mcp", "--preset", "human"], payload=payload)
    assert cp.returncode == 0 and not cp.stderr, (cp.returncode, cp.stderr)
    listed, invoked = map(json.loads, cp.stdout.splitlines())
    tools = listed["result"]["tools"]
    match = [t for t in tools if t["name"] == "scene_pick_rig_surface"]
    assert len(match) == 1, ("missing discovery, direct actual invocation returned", invoked)
    assert match[0]["annotations"]["readOnlyHint"] is True
    error = invoked["result"]["structuredContent"]["error"]
    assert error["code"] == "unknown_scene", error
    return "listed read-only; actual call resolves session before geometry"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    fail = 0
    for operation in (cli_endpoint, mcp_endpoint):
        try:
            result = operation(args.binary.resolve())
        except AssertionError as exc:
            print(f"FAIL {operation.__name__}: {exc}")
            fail += 1
        else:
            print(f"PASS {operation.__name__}: {result}")
    return bool(fail)

if __name__ == "__main__":
    raise SystemExit(main())
