"""Localhost server for running the pipeline and exploring the design doc (stdlib ``http.server``, zero extra deps).

    ./doc-serve --repo /tmp/dummy-facts-reach --base HEAD~1 --head HEAD
    ./doc-serve /tmp/demo-out                    # pre-load an existing doc.json too

Serves:
  GET  /            the interactive HTML viewer + Run Pipeline bar
  GET  /doc.json    the latest rendered JSON sidecar
  GET  /api/status  current pipeline run status, live stage log, error, doc_version
  POST /api/run     kick off ``index -> map -> hld -> cells -> labels -> slices -> requirements -> correction -> render``
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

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


def _default_runner(repo: str, base: str, head: str, use_cache: bool,
                    runs_dir: Path, index_out: Path, log: Callable[[str], None]) -> tuple[Path, str]:
    """Run the full doc pipeline and return ``(doc_json_path, short_summary)``."""
    if not os.environ.get("SSL_CERT_FILE") and Path("/etc/ssl/cert.pem").is_file():
        os.environ["SSL_CERT_FILE"] = "/etc/ssl/cert.pem"

    from harness import GatewayClient, ModelConfig
    from mapper.__main__ import index_repo
    from .config import DocConfig
    from .pipeline import run_doc

    t0 = time.monotonic()
    log(f"[index] indexing {repo} ({base}..{head})...")
    repo_obj, changed, info = index_repo(repo, str(index_out), base, head)
    log(f"[index] {len(changed)} changed blocks in {info.get('seconds', 0):.1f}s")

    cfg = DocConfig.load()
    llm = GatewayClient(ModelConfig.load())
    cache = (runs_dir / "_cache") if use_cache else None
    res = asyncio.run(run_doc(
        llm, repo_obj, str(index_out), str(runs_dir), cfg,
        info=info, changed=changed,
        repo_info={"repo": repo, "base": info["base"], "head": info["head"]},
        cache_dir=cache, progress=log, index_seconds=info.get("seconds"),
    ))
    if not res.ok or not res.outputs or "json" not in res.outputs:
        raise RuntimeError(res.error or "pipeline failed without producing doc.json")
    doc_json = Path(res.outputs["json"])
    elapsed = time.monotonic() - t0
    summary = f"done in {elapsed:.1f}s · ${res.cost():.4f}"
    log(f"[done] {summary} -> {doc_json}")
    return doc_json, summary


def make_server(
    target: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    defaults: dict | None = None,
    runs_dir: str | Path = "/tmp/doc-ui-runs",
    index_out: str | Path = "/tmp/doc-ui-index",
    runner: Callable[[str, str, str, bool, Path, Path, Callable[[str], None]], tuple[Path, str]] | None = None,
) -> tuple[ThreadingHTTPServer, Path | None]:
    initial_doc = resolve_doc_json(target) if target is not None else None
    run_fn = runner or _default_runner
    runs_path = Path(runs_dir)
    index_path = Path(index_out)
    cfg_defaults = dict(defaults or {})

    lock = threading.Lock()
    state: dict = {
        "running": False,
        "log": [],
        "error": None,
        "summary": "",
        "doc_json": initial_doc,
        "doc_version": f"{time.time_ns()}:{initial_doc}" if initial_doc else "",
    }

    def append_log(msg: str) -> None:
        with lock:
            state["log"].append(str(msg))
            if len(state["log"]) > 400:
                state["log"] = state["log"][-400:]

    def worker(repo: str, base: str, head: str, use_cache: bool) -> None:
        try:
            doc_json, summary = run_fn(repo, base, head, use_cache, runs_path, index_path, append_log)
            with lock:
                state["doc_json"] = doc_json
                state["doc_version"] = f"{time.time_ns()}:{doc_json}"
                state["summary"] = summary
                state["error"] = None
        except Exception as e:
            append_log(f"[error] {e}")
            with lock:
                state["error"] = str(e)
        finally:
            with lock:
                state["running"] = False

    def send_json(handler: BaseHTTPRequestHandler, code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf8")
        handler.send_response(code)
        handler.send_header("Content-Type", "application/json; charset=utf-8")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html", "/doc.html"):
                with lock:
                    dj = state["doc_json"]
                sidecar = json.loads(dj.read_text(encoding="utf8")) if dj and dj.is_file() else None
                body = render_html(sidecar, live=True, defaults=cfg_defaults).encode("utf8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/doc.json":
                with lock:
                    dj = state["doc_json"]
                if not dj or not dj.is_file():
                    self.send_error(404, "no doc generated yet")
                    return
                body = dj.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/status":
                with lock:
                    payload = {
                        "running": state["running"],
                        "log": list(state["log"]),
                        "error": state["error"],
                        "summary": state["summary"],
                        "doc_ready": bool(state["doc_json"] and state["doc_json"].is_file()),
                        "doc_version": state["doc_version"],
                    }
                send_json(self, 200, payload)
            else:
                self.send_error(404, "not found")

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path != "/api/run":
                self.send_error(404, "not found")
                return
            length = int(self.headers.get("Content-Length") or "0")
            try:
                req = json.loads(self.rfile.read(length).decode("utf8") or "{}")
            except Exception:
                send_json(self, 400, {"error": "invalid JSON body"})
                return
            repo = str(req.get("repo") or "").strip()
            base = str(req.get("base") or "HEAD~1").strip()
            head = str(req.get("head") or "HEAD").strip()
            use_cache = bool(req.get("use_cache", True))
            if not repo or not Path(repo).is_dir():
                send_json(self, 400, {"error": f"repo directory not found: {repo!r}"})
                return
            with lock:
                if state["running"]:
                    send_json(self, 409, {"error": "pipeline is already running"})
                    return
                state["running"] = True
                state["error"] = None
                state["summary"] = ""
                state["log"] = [f"[start] repo={repo} base={base} head={head} cache={use_cache}"]
            threading.Thread(target=worker, args=(repo, base, head, use_cache), daemon=True).start()
            send_json(self, 202, {"ok": True})

        def log_message(self, fmt: str, *args) -> None:
            pass

    return ThreadingHTTPServer((host, port), Handler), initial_doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="doc-serve")
    ap.add_argument("target", nargs="?", default=None, help="optional path to an existing doc.json, --out dir, or runs/<id> dir")
    ap.add_argument("--repo", default="", help="default git repo path pre-filled in the Run Pipeline bar")
    ap.add_argument("--base", default="HEAD~1", help="default --base ref pre-filled in the Run Pipeline bar")
    ap.add_argument("--head", default="HEAD", help="default --head ref pre-filled in the Run Pipeline bar")
    ap.add_argument("--runs", default="/tmp/doc-ui-runs", help="runs directory for UI-triggered runs")
    ap.add_argument("--index-out", default="/tmp/doc-ui-index", help="index directory for UI-triggered runs")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args(argv)
    try:
        srv, doc_json = make_server(
            a.target, a.host, a.port,
            defaults={"repo": a.repo, "base": a.base, "head": a.head},
            runs_dir=a.runs, index_out=a.index_out,
        )
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    host, port = srv.server_address
    note = f" (preloaded {doc_json})" if doc_json else " (click Run Pipeline in browser)"
    print(f"serving UI at http://{host}:{port}/{note}  (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
