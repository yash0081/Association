"""Localhost server for viewing a rendered design doc (stdlib ``http.server``, zero extra deps).

    ./doc-serve /tmp/demo-out                    # or: python -m docgen.serve <doc.json | doc_dir | run_dir> [--port 8765]

Serves:
  GET /          the interactive HTML viewer (rendered from ``doc.json``)
  GET /doc.json  the raw JSON sidecar
"""
from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .html import render_html


def resolve_doc_json(target: str | Path) -> Path:
    """Resolve a ``doc.json`` path, an ``--out`` directory, or a ``runs/<id>`` run directory."""
    p = Path(target)
    if p.is_file():
        return p
    for cand in (p / "doc.json", p / "doc" / "doc.json"):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"no doc.json found at {p}")


def make_server(target: str | Path, host: str = "127.0.0.1", port: int = 8765) -> tuple[ThreadingHTTPServer, Path]:
    doc_json = resolve_doc_json(target)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html", "/doc.html"):
                sidecar = json.loads(doc_json.read_text(encoding="utf8"))
                body = render_html(sidecar).encode("utf8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/doc.json":
                body = doc_json.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404, "not found")

        def log_message(self, fmt: str, *args) -> None:
            pass

    return ThreadingHTTPServer((host, port), Handler), doc_json


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="doc-serve")
    ap.add_argument("target", help="path to doc.json, --out dir, or runs/<id> dir")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args(argv)
    try:
        srv, doc_json = make_server(a.target, a.host, a.port)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    host, port = srv.server_address
    print(f"serving {doc_json} at http://{host}:{port}/  (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
