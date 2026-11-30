"""Parity: vendor/graphify_core must reproduce ORIGINAL Graphify's output exactly.

Golden files in tests/golden/ were produced by tests/golden/generate.py running the
original graphify (from _ref/.venv). This test runs the vendored copy on the same
fixtures and requires nodes and edges to be identical, including list order.

Run (needs only vendor/graphify_core/requirements.txt, stdlib unittest):

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixtures_util import FIXTURES, GOLDEN, LANGS, fixture_files  # noqa: E402
from vendor.graphify_core import extract  # noqa: E402


def _first_diff(kind: str, want: list, got: list) -> str:
    out = [f"{kind}: golden has {len(want)}, vendored has {len(got)}"]
    wset = {json.dumps(x, sort_keys=True) for x in want}
    gset = {json.dumps(x, sort_keys=True) for x in got}
    for label, items in (("missing from vendored", wset - gset), ("extra in vendored", gset - wset)):
        for s in sorted(items)[:3]:
            out.append(f"  {label}: {s[:400]}")
    if not (wset ^ gset) and want != got:
        out.append("  same items, different ORDER")
    return "\n".join(out)


class VendorMatchesGolden(unittest.TestCase):
    def _run(self, lang: str) -> dict:
        root = (FIXTURES / lang).resolve()
        files = fixture_files(lang)
        self.assertTrue(files, f"no fixtures for {lang}")
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                result = extract(files, root=root)
            finally:
                os.chdir(cwd)
        self.assertEqual(result["failed_sources"], [], f"{lang}: extraction failed")
        # same normalisation the golden went through (JSON round-trip)
        return json.loads(json.dumps({"nodes": result["nodes"], "edges": result["edges"]}))


def _make(lang: str):
    def test(self: VendorMatchesGolden) -> None:
        golden = json.loads((GOLDEN / f"{lang}.json").read_text())
        got = self._run(lang)
        problems = [
            _first_diff(k, golden[k], got[k]) for k in ("nodes", "edges") if golden[k] != got[k]
        ]
        self.assertFalse(problems, f"{lang} differs from golden:\n" + "\n".join(problems))
    return test


for _lang in LANGS:
    setattr(VendorMatchesGolden, f"test_{_lang}", _make(_lang))


if __name__ == "__main__":
    unittest.main()
