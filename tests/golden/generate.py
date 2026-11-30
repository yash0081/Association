"""Generate golden files with ORIGINAL Graphify.

Run with the reference venv (never with vendor/):

    _ref/.venv/bin/python tests/golden/generate.py

Writes tests/golden/<lang>.json = {"nodes": [...], "edges": [...]}. Do not edit the
output by hand and do not regenerate it to make the parity test pass.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fixtures_util import FIXTURES, GOLDEN, LANGS, fixture_files  # noqa: E402

import graphify  # noqa: E402  (original, from _ref/.venv)
from graphify.extract import extract  # noqa: E402


def main() -> None:
    assert "_ref" in str(Path(graphify.__file__)) or ".venv" in sys.executable, "run with _ref/.venv"
    try:
        from importlib.metadata import version
        gver = version("graphifyy")
    except Exception:
        gver = "unknown"
    # original writes graphify-out/cache under cwd; keep it out of the repo
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        for lang in LANGS:
            root = (FIXTURES / lang).resolve()
            files = fixture_files(lang)
            result = extract(files, root=root, parallel=False)
            assert not result["failed_sources"], (lang, result["failed_sources"])
            out = {"nodes": result["nodes"], "edges": result["edges"]}
            (GOLDEN / f"{lang}.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
            print(f"{lang}: {len(files)} files, {len(out['nodes'])} nodes, {len(out['edges'])} edges (graphifyy {gver})")


if __name__ == "__main__":
    main()
