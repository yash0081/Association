"""Tag every imported name (and every name created from one) as internal / external / unknown.

Output per file:  ``FileTags.as_dict()`` -> ``{name: {"module": ..., "tag": "internal"|"external"|"unknown"}}``

* a name bound by an import takes the tag of its module (``symbols/resolve.py``: in the repo -> internal, else external,
  cannot be decided -> unknown);
* a module-scope variable created from an external name is external (``router = APIRouter()``,
  ``client = httpx.Client()``, ``const app = express()``) and so is anything created from *that* (``sub = router.x()``);
  internal and unknown names are not propagated;
* every import that stayed "unknown" is handed, in one batch, to ``classify_unresolved_imports(items) -> labels``.
  The default returns "unknown" for each; plug in an agent-backed classifier here later. A returned "internal" /
  "external" replaces the tag (``via="classifier"``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

from adapter.imports_pass import Bindings

from .resolve import ModuleResolver

TAGS = ("internal", "external", "unknown")


@dataclass(frozen=True)
class UnresolvedImport:
    file: str
    name: str                # local name ("" for imports that bind none)
    module: str | None       # specifier as written (None = non-literal dynamic import)
    line: int
    reason: str
    language: str


def classify_unresolved_imports(items: Sequence[UnresolvedImport]) -> list[str]:
    """Interface for deciding imports the deterministic rules could not. Must return one label per item, each of
    "internal" | "external" | "unknown", in order. For now everything stays "unknown"."""
    return ["unknown"] * len(items)


@dataclass(frozen=True)
class NameTag:
    name: str
    module: str | None
    tag: str
    path: str | None         # repo path of the module (internal only)
    how: str                 # relative | root | src | ancestor_root | workspace | alias | baseurl | not_in_repo | ...
    via: str                 # import | alias | classifier
    imported: str | None = None     # original name in the module
    line: int = 0
    reason: str = ""


@dataclass
class ModuleTag:
    module: str | None
    tag: str
    path: str | None
    how: str
    kind: str                # import | side_effect | reexport | nested | dynamic | require | dynamic_unresolved
    line: int


@dataclass
class FileTags:
    file: str
    names: dict[str, NameTag] = field(default_factory=dict)
    modules: list[ModuleTag] = field(default_factory=list)      # every specifier in the file, bound or not
    unresolved: list[UnresolvedImport] = field(default_factory=list)

    def as_dict(self) -> dict[str, dict[str, str | None]]:
        return {n: {"module": t.module, "tag": t.tag} for n, t in self.names.items()}


def tag_file(file: str, b: Bindings, resolver: ModuleResolver) -> FileTags:
    ft = FileTags(file)
    lang = "python" if b.language == "python" else "js"
    for imp in b.imports:
        r = resolver.resolve(lang, imp.module, file, imp.imported)
        key = f"*:{imp.module}" if imp.name == "*" else imp.name
        ft.names[key] = NameTag(imp.name, imp.module, r.tag, r.path, r.how, "import", imp.imported, imp.line, r.reason)
        ft.modules.append(ModuleTag(imp.module, r.tag, r.path, r.how, imp.kind, imp.line))
        if r.tag == "unknown":
            ft.unresolved.append(UnresolvedImport(file, imp.name, imp.module, imp.line, r.reason, b.language))
    for m in b.modules:
        r = resolver.resolve(lang, m.module, file)
        ft.modules.append(ModuleTag(m.module, r.tag, r.path, r.how, m.kind, m.line))
        if r.tag == "unknown":
            ft.unresolved.append(UnresolvedImport(file, "", m.module, m.line, r.reason, b.language))
    return ft


def apply_labels(ft: FileTags, labels: Sequence[str]) -> None:
    for item, label in zip(ft.unresolved, labels):
        if label not in TAGS:
            raise ValueError(f"classify_unresolved_imports returned {label!r}; expected one of {TAGS}")
        if label == "unknown":
            continue
        for key, t in list(ft.names.items()):
            if t.name == item.name and t.module == item.module and t.line == item.line:
                ft.names[key] = NameTag(t.name, t.module, label, t.path, t.how, "classifier", t.imported, t.line,
                                        "classified: " + t.reason)
        for mt in ft.modules:
            if mt.module == item.module and mt.line == item.line and mt.tag == "unknown":
                mt.tag = label


def propagate_aliases(ft: FileTags, b: Bindings) -> None:
    """name = <expr rooted in an external name>  =>  name is external (fixed point, so chains work)."""
    changed = True
    while changed:
        changed = False
        for a in b.aliases:
            root = ft.names.get(a.root)
            if root is not None and root.tag == "external" and a.name not in ft.names:
                ft.names[a.name] = NameTag(a.name, root.module, "external", None, root.how, "alias", root.imported,
                                           a.line, f"created from external {a.root!r}")
                changed = True


def tag_all(bindings: dict[str, Bindings], resolver: ModuleResolver,
            classifier: Callable[[Sequence[UnresolvedImport]], Sequence[str]] = classify_unresolved_imports
            ) -> dict[str, FileTags]:
    tags = {f: tag_file(f, b, resolver) for f, b in sorted(bindings.items())}
    items = [u for ft in tags.values() for u in ft.unresolved]
    labels = list(classifier(items)) if items else []
    if len(labels) != len(items):
        raise ValueError(f"classify_unresolved_imports returned {len(labels)} labels for {len(items)} items")
    pos = 0
    for ft in tags.values():
        apply_labels(ft, labels[pos:pos + len(ft.unresolved)])
        pos += len(ft.unresolved)
    for f, ft in tags.items():
        propagate_aliases(ft, bindings[f])
    return tags
