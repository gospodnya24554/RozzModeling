#!/usr/bin/env python3
"""Minimal companion HTTP server template for RozzModeling's pluggable AI 3D bridge.

Run this on a GPU machine (Colab, Kaggle, workstation) wrapping Hunyuan3D, Trellis,
Tripo, or Meshy, then point RozzModeling at it:

    set ROZZ_AI_3D_ENDPOINT=http://127.0.0.1:8787/generate_3d

Protocol expected by `scene_ai_bridge` (`action: "generate_3d"`):
  POST /generate_3d
  Content-Type: application/json
  Body: { "prompt": "...", "image_base64": "...", "format": "glb" }

  Response: either raw binary `model/gltf-binary` (GLB bytes) OR
            JSON `{ "glb_base64": "<base64-encoded-glb>" }`.
"""
from http.server import BaseHTTPRequestHandler, HTTPServer
import base64
import json
import os
from pathlib import Path

ASSET_DIR = Path(os.environ.get("ROZZ_AI_ASSET_DIR", ".")).resolve()


def generate_glb(payload: dict) -> bytes:
    """Replace this stub with your Hunyuan3D / Trellis / Tripo / Meshy call."""
    sample = payload.get("sample_glb")
    if sample:
        path = (ASSET_DIR / sample).resolve()
        if path.is_file() and path.suffix.lower() == ".glb" and ASSET_DIR in path.parents:
            return path.read_bytes()
    raise NotImplementedError(
        "Hook Hunyuan3D / Trellis / Tripo / Meshy inference inside generate_glb()."
    )


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/generate_3d":
            self.send_error(404, "Use POST /generate_3d")
            return
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        try:
            glb = generate_glb(payload)
        except Exception as exc:
            body = json.dumps({"error": str(exc)}).encode("utf-8")
            self.send_response(501)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        body = json.dumps({"glb_base64": base64.b64encode(glb).decode("ascii")}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8787"))
    print(f"RozzModeling AI 3D bridge listening on http://{host}:{port}/generate_3d")
    HTTPServer((host, port), Handler).serve_forever()
