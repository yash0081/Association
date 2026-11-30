"""The Phase 9 fixture repo (tests/test_facts.py): a python service, a Next.js + Express app and a JS library."""

LOGGER_USERS = ("svc/api.py", "svc/worker.py", "svc/db/store.py", "svc/jobs/run.py", "svc/web/views.py")

FILES: dict[str, str] = {
    # ---- python service ------------------------------------------------------------------------------------
    "pyproject.toml": '[project]\nname = "svc"\ndependencies = ["fastapi", "click"]\n\n'
                      '[project.scripts]\nsvc-cli = "svc.cli:main"\n',
    "Dockerfile": 'FROM python:3.12\nWORKDIR /app\nCOPY . .\nCMD ["uvicorn", "svc.api:app", "--host", "0.0.0.0"]\n',
    "Procfile": "worker: python -m svc.worker\n",
    ".github/workflows/ci.yml": (
        "name: ci\non: [push]\njobs:\n  seed:\n    runs-on: ubuntu-latest\n    steps:\n"
        "      - uses: actions/checkout@v4\n      - name: seed\n        run: |\n          pip install -e .\n"
        "          python scripts/seed.py --fast\n      - run: echo done\n"),
    "scripts/seed.py": "def seed():\n    return 1\n",
    "svc/__init__.py": "",
    "svc/log.py": "def get_logger():\n    return None\n",
    "svc/fmt.py": "def fmt(x):\n    return str(x)\n",
    "svc/bulk.py": "from svc.fmt import fmt\n\n\ndef bulk():\n" + "".join(f"    fmt({i})\n" for i in range(30)),
    "svc/internal.py": "def orphan_helper():\n    return 1\n\n\ndef used_helper():\n    return 2\n",
    "svc/api.py": (
        "from fastapi import FastAPI\nfrom svc.internal import used_helper\nfrom svc.log import get_logger\n\n"
        "app = FastAPI()\n\n\n@app.get(\"/items\")\ndef list_items():\n" + "    get_logger()\n" * 5
        + "    return used_helper()\n\n\nif __name__ == \"__main__\":\n    import uvicorn\n    uvicorn.run(app)\n"),
    "svc/cli.py": (
        "import click\nfrom svc.log import get_logger\n\n\n@click.command()\ndef main():\n    get_logger()\n\n\n"
        "@click.command()\ndef hello():\n    get_logger()\n"),
    "svc/worker.py": "from svc.log import get_logger\n\n\ndef run():\n" + "    get_logger()\n" * 5,
    "svc/db/__init__.py": "",
    "svc/db/store.py": "from svc.log import get_logger\n\n\ndef save():\n" + "    get_logger()\n" * 5,
    "svc/jobs/__init__.py": "",
    "svc/jobs/run.py": "from svc.log import get_logger\n\n\ndef go():\n" + "    get_logger()\n" * 5,
    "svc/web/__init__.py": "",
    "svc/web/views.py": "from svc.log import get_logger\n\n\ndef index():\n" + "    get_logger()\n" * 5,
    "tests/test_api.py": (
        "from svc.api import list_items\n\n\ndef test_list():\n    assert list_items()\n\n\nclass TestApi:\n"
        "    def test_again(self):\n        assert list_items()\n\n    def helper(self):\n        return 1\n"),
    # ---- go / rust -----------------------------------------------------------------------------------------
    "cmd/tool/main.go": "package main\n\nfunc main() {\n}\n",
    "tools/rs/Cargo.toml": '[package]\nname = "rs"\nversion = "0.1.0"\n\n[[bin]]\nname = "rs-tool"\npath = "src/main.rs"\n',
    "tools/rs/src/main.rs": "fn main() {}\n",
    # ---- next + express app --------------------------------------------------------------------------------
    "apps/web/package.json": (
        '{\n  "name": "web",\n  "private": true,\n  "dependencies": {"next": "14.0.0", "express": "4.0.0"},\n'
        '  "bin": {"web-cli": "./bin/cli.js"},\n'
        '  "scripts": {"start": "node server/index.js", "dev": "tsx watch src/dev.ts && echo ok", "build": "next build"}\n}\n'),
    "apps/web/bin/cli.js": "function run() {}\nrun();\n",
    "apps/web/server/index.js": (
        'const express = require("express");\nconst app = express();\n\nfunction listItems(req, res) {\n  res.send("x");\n}\n\n'
        'function unused() {}\n\napp.get("/items", listItems);\n'),
    "apps/web/src/dev.ts": "export function dev(): void {}\n",
    "apps/web/app/page.tsx": "export default function Page() {\n  return null;\n}\n",
    "apps/web/app/api/items/route.ts": "export async function GET() {\n  return 1;\n}\n\nfunction local() {}\n",
    # ---- js library ----------------------------------------------------------------------------------------
    "packages/lib/package.json": '{\n  "name": "lib",\n  "version": "1.0.0",\n  "main": "dist/index.js"\n}\n',
    "packages/lib/src/index.ts": 'export { add } from "./math";\nexport function hello(): string {\n  return "hi";\n}\n',
    "packages/lib/src/math.ts": "export function add(a: number, b: number): number {\n  return a + b;\n}\n\nfunction internal() {}\n",
    "packages/lib/src/other.ts": "export function notReexported() {}\n",
    "packages/lib/src/index.test.ts": 'import { hello } from "./index";\n\ntest("hello", () => {\n  hello();\n});\n',
}
