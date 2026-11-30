# Vendored from Graphify (https://github.com/Graphify-Labs/graphify), Apache-2.0.
# See LICENSE and NOTICE in this directory.
# Source: graphify/extractors/engine.py
# Commit: 290cacaf82be5a35007fae5d06342a042fa89db7 (tag v0.9.122)
# Partial copy: _extract_generic pruned of config.ts_module branches for languages not shipped (wave A keeps python/javascript/typescript/tsx).

from __future__ import annotations

import hashlib
import importlib
import json
import threading
from unicodedata import normalize
from .base import _LANGUAGE_BUILTIN_GLOBALS, _make_id, _read_source_bytes, _read_text
from .ids import _file_stem, DeclIdRegistry, normalize_id
from .models import LanguageConfig
from .python_scope import _python_param_names, _python_param_shadow_checker
from .resolution import _resolve_js_import_target, _walk_js_tree
from .security import sanitize_metadata
from pathlib import Path
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from tree_sitter import Node


# JSX tags that render a component (the closing tag repeats the name; not counted).
_JSX_ELEMENT_TYPES = frozenset({"jsx_opening_element", "jsx_self_closing_element"})

REFERENCE_CONTEXTS = frozenset({
    "field", "parameter_type", "return_type", "generic_arg", "attribute", "value", "type",
})


def _source_location(line: int | str | None) -> str | None:
    if line is None:
        return None
    if isinstance(line, str):
        return line if line.startswith("L") else f"L{line}"
    return f"L{line}"


def _semantic_reference_edge(
    source: str,
    target: str,
    context: str,
    source_file: str,
    line: int | str | None,
) -> dict:
    if context not in REFERENCE_CONTEXTS:
        raise ValueError(f"unknown reference context: {context}")
    return {
        "source": source,
        "target": target,
        "relation": "references",
        "context": context,
        "confidence": "EXTRACTED",
        "source_file": source_file,
        "source_location": _source_location(line),
        "weight": 1.0,
    }


_PYTHON_TYPE_CONTAINERS = frozenset({
    "list", "dict", "set", "tuple", "frozenset", "type",
    "List", "Dict", "Set", "Tuple", "FrozenSet", "Type",
    "Optional", "Union", "Sequence", "Iterable", "Mapping", "MutableMapping",
    "Iterator", "Callable", "Awaitable", "AsyncIterable", "AsyncIterator", "Coroutine",
    "Generator", "AsyncGenerator", "ContextManager", "AsyncContextManager",
    "Annotated", "ClassVar", "Final", "Literal", "Concatenate", "ParamSpec", "TypeVar",
    "None", "Ellipsis",
    # PEP 673: `Self` names the enclosing class, not a corpus symbol. Emitting a
    # ref mints a sourceless stub with the bare id `self` that every `-> Self`
    # method in the corpus collapses onto (a god node), the same keyword-type
    # pitfall as Rust's `Self`. Dropping it matches how the `-> "ClassName"`
    # self forward-ref is already left unresolved. `typing.Self` resolves to the
    # same tail and is covered by the attribute branch below.
    "Self",
})

_PYTHON_ANNOTATION_NOISE = frozenset({
    # scalar builtins
    "str", "int", "float", "bool", "bytes", "bytearray", "complex", "object",
    "True", "False",
    # unittest.mock
    "MagicMock", "Mock", "AsyncMock", "NonCallableMock",
    "NonCallableMagicMock", "PropertyMock", "patch", "sentinel",
})

# Builtin/stdlib decorators (@property, @dataclass, @functools.wraps, …) are
# ambient vocabulary, not corpus symbols: emitting decorator edges for them
# fabricates sourceless stub nodes on nearly every class-heavy file, and the
# unique-function rewire can collapse them onto an unrelated local definition
# (a corpus defining its own `def wraps(...)` gets a false decorator edge).
# Same name-based tradeoff as `patch`/`Mock` in _PYTHON_ANNOTATION_NOISE.
_PYTHON_DECORATOR_NOISE = frozenset({
    "property", "staticmethod", "classmethod", "abstractmethod",
    "abstractproperty", "cached_property", "wraps", "lru_cache", "cache",
    "singledispatch", "singledispatchmethod", "total_ordering",
    "contextmanager", "asynccontextmanager", "overload", "override",
    "final", "no_type_check", "runtime_checkable", "dataclass",
})

# `@x.setter` / `@x.getter` / `@x.deleter` are the property-descriptor protocol,
# not references to corpus symbols named setter/getter/deleter. Emitting a
# decorator edge for them fabricates a sourceless stub on nearly every file with
# a property setter, and the bare `deleter`/`getter` stub collapses into a
# cross-file god node. `_python_is_property` already excludes `.getter` for the
# read-semantics; the decorator-edge path mirrors it here.
_PYTHON_PROPERTY_ACCESSOR_SUFFIXES = (".setter", ".getter", ".deleter")


def _python_collect_type_refs(node, source: bytes, generic: bool, out: list[tuple[str, str]]) -> None:
    """Walk a Python type annotation; append (name, role) where role is 'type' or 'generic_arg'.

    Builtin/typing containers (list, dict, Optional, Union, …) are not emitted as refs themselves,
    but their nested type arguments still count as generic_arg.
    """
    if node is None:
        return
    t = node.type
    if t == "type":
        for c in node.children:
            if c.is_named:
                _python_collect_type_refs(c, source, generic, out)
        return
    if t == "identifier":
        name = _read_text(node, source)
        if name and name not in _PYTHON_TYPE_CONTAINERS and name not in _PYTHON_ANNOTATION_NOISE:
            out.append((name, "generic_arg" if generic else "type"))
        return
    if t == "attribute":
        tail = _read_text(node, source).rsplit(".", 1)[-1]
        if tail and tail not in _PYTHON_TYPE_CONTAINERS and tail not in _PYTHON_ANNOTATION_NOISE:
            out.append((tail, "generic_arg" if generic else "type"))
        return
    if t == "generic_type":
        for c in node.children:
            if c.type == "identifier":
                container = _read_text(c, source)
                if container and container not in _PYTHON_TYPE_CONTAINERS and container not in _PYTHON_ANNOTATION_NOISE:
                    out.append((container, "generic_arg" if generic else "type"))
            elif c.type == "type_parameter":
                for sub in c.children:
                    if sub.is_named:
                        _python_collect_type_refs(sub, source, True, out)
        return
    if t == "subscript":
        value = node.child_by_field_name("value")
        if value is not None:
            _python_collect_type_refs(value, source, generic, out)
        for c in node.children:
            # `==`, not `is`: py-tree-sitter hands back a new Node object on
            # every access, so `is` never matched and the value was walked a
            # second time as one of its own generic arguments.
            if c == value or not c.is_named:
                continue
            _python_collect_type_refs(c, source, True, out)
        return
    if node.is_named:
        for c in node.children:
            if c.is_named:
                _python_collect_type_refs(c, source, generic, out)


def _csharp_argc(call_node) -> int | None:
    """Argument count of a C# invocation, or None for anything else."""
    if call_node.type != "invocation_expression":
        return None
    args = call_node.child_by_field_name("arguments")
    return sum(1 for c in args.children if c.type == "argument") if args is not None else 0


def _csharp_pick_overload(overloads: list[dict], argc: int | None) -> dict | None:
    """The one overload a call with ``argc`` arguments can mean, or None.

    ``overloads`` are the method nodes of one name on one type. Only the
    argument count is known at the call site, so two overloads that both
    accept it (``M(int)`` / ``M(string)``, or ``M(int)`` / ``M(params int[])``)
    stay undecided; C# would pick by argument types, which are not known here
    (#4584).
    """
    if argc is None:
        return None
    fits = []
    for n in overloads:
        meta = n.get("metadata") or {}
        arity = meta.get("arity")
        if not isinstance(arity, int):
            return None
        low = meta.get("min_arity", arity)
        if low <= argc and (argc <= arity or meta.get("variadic")):
            fits.append(n)
    return fits[0] if len(fits) == 1 else None


_CSHARP_TYPE_PARAMETER_SCOPE_DECLARATIONS = frozenset({
    "class_declaration",
    "interface_declaration",
    "record_declaration",
    "struct_declaration",
    "method_declaration",
})


def _csharp_type_parameters_in_scope(node, source: bytes) -> frozenset[str]:
    """Return C# type-parameter names visible from ``node``."""
    names: set[str] = set()
    scope = node
    while scope is not None:
        if scope.type in _CSHARP_TYPE_PARAMETER_SCOPE_DECLARATIONS:
            for child in scope.children:
                if child.type != "type_parameter_list":
                    continue
                for param in child.children:
                    if param.type == "type_parameter":
                        name_node = next(
                            (sub for sub in param.children if sub.type == "identifier"),
                            None,
                        )
                        if name_node is not None:
                            name = _read_text(name_node, source)
                            if name:
                                names.add(name)
                    elif param.type == "identifier":
                        name = _read_text(param, source)
                        if name:
                            names.add(name)
        scope = scope.parent
    return frozenset(names)


_JAVA_TYPE_PARAMETER_SCOPE_DECLARATIONS = frozenset({
    "class_declaration",
    "interface_declaration",
    "record_declaration",
    "method_declaration",
    "constructor_declaration",
})


def _java_type_parameters_in_scope(node, source: bytes) -> frozenset[str]:
    """Return Java type-parameter names visible from ``node``."""
    names: set[str] = set()
    scope = node
    while scope is not None:
        if scope.type in _JAVA_TYPE_PARAMETER_SCOPE_DECLARATIONS:
            params = scope.child_by_field_name("type_parameters")
            if params is not None:
                for param in params.children:
                    if param.type != "type_parameter":
                        continue
                    name_node = next(
                        (child for child in param.children if child.type == "type_identifier"),
                        None,
                    )
                    if name_node is not None:
                        names.add(_read_text(name_node, source))
        scope = scope.parent
    return frozenset(names)


_JAVA_BUILTIN_TYPES = frozenset({
    # java.lang — core
    "Object", "String", "CharSequence", "StringBuilder", "StringBuffer",
    "Number", "Byte", "Short", "Integer", "Long", "Float", "Double",
    "Boolean", "Character", "Void", "Class", "Enum", "Record", "Math",
    "System", "Thread", "Runnable", "Comparable", "Iterable", "Cloneable",
    "AutoCloseable", "Appendable", "Readable", "Process", "ProcessBuilder",
    "Runtime", "Package", "ThreadLocal", "InheritableThreadLocal",
    # java.lang — throwables
    "Throwable", "Exception", "RuntimeException", "Error",
    "IllegalArgumentException", "IllegalStateException", "NullPointerException",
    "IndexOutOfBoundsException", "ArrayIndexOutOfBoundsException",
    "ClassCastException", "NumberFormatException", "ArithmeticException",
    "UnsupportedOperationException", "InterruptedException",
    "CloneNotSupportedException", "SecurityException", "StackOverflowError",
    "OutOfMemoryError", "AssertionError",
    # java.util — collections & core
    "Collection", "List", "ArrayList", "LinkedList", "Vector", "Stack",
    "Set", "HashSet", "LinkedHashSet", "TreeSet", "SortedSet", "NavigableSet",
    "EnumSet", "Map", "HashMap", "LinkedHashMap", "TreeMap", "SortedMap",
    "NavigableMap", "Hashtable", "EnumMap", "Properties", "Queue", "Deque",
    "ArrayDeque", "PriorityQueue", "Iterator", "ListIterator", "Comparator",
    "Optional", "OptionalInt", "OptionalLong", "OptionalDouble", "Collections",
    "Arrays", "Objects", "Date", "Calendar", "Random", "UUID", "Scanner",
    "StringJoiner", "StringTokenizer", "BitSet", "Spliterator", "Locale",
    "NoSuchElementException", "ConcurrentModificationException",
    # java.util.stream
    "Stream", "IntStream", "LongStream", "DoubleStream", "Collector",
    "Collectors",
    # java.util.function
    "Function", "BiFunction", "Consumer", "BiConsumer", "Supplier",
    "Predicate", "BiPredicate", "UnaryOperator", "BinaryOperator",
    "IntFunction", "ToIntFunction", "ToLongFunction", "ToDoubleFunction",
    # java.util.concurrent
    "Callable", "Future", "CompletableFuture", "CompletionStage", "Executor",
    "ExecutorService", "Executors", "ScheduledExecutorService", "TimeUnit",
    "ConcurrentHashMap", "ConcurrentMap", "CopyOnWriteArrayList",
    "BlockingQueue", "CountDownLatch", "Semaphore", "CyclicBarrier",
    "AtomicInteger", "AtomicLong", "AtomicBoolean", "AtomicReference",
    # java.time
    "Instant", "Duration", "Period", "LocalDate", "LocalTime", "LocalDateTime",
    "ZonedDateTime", "OffsetDateTime", "ZoneId", "ZoneOffset", "DayOfWeek",
    "Month", "Year", "Clock", "DateTimeFormatter",
    # java.io / java.nio.file
    "IOException", "UncheckedIOException", "FileNotFoundException", "File",
    "InputStream", "OutputStream", "Reader", "Writer", "BufferedReader",
    "BufferedWriter", "InputStreamReader", "OutputStreamWriter", "FileReader",
    "FileWriter", "PrintStream", "PrintWriter", "ByteArrayInputStream",
    "ByteArrayOutputStream", "Serializable", "Closeable", "Path", "Paths",
    "Files",
    # java.math
    "BigDecimal", "BigInteger",
})


def _java_receiver_type_name(type_node, source: bytes) -> str | None:
    """Return the concrete declared type usable for Java receiver resolution."""
    if type_node is None:
        return None
    t = type_node.type
    if t == "type_identifier":
        name = _read_text(type_node, source)
    elif t == "scoped_type_identifier":
        name = _read_text(type_node, source)
    elif t == "generic_type":
        base = next(
            (
                child
                for child in type_node.children
                if child.type in ("type_identifier", "scoped_type_identifier")
            ),
            None,
        )
        return _java_receiver_type_name(base, source)
    else:
        return None
    if (
        not name
        or name in _JAVA_BUILTIN_TYPES
        or name in _java_type_parameters_in_scope(type_node, source)
    ):
        return None
    return name


def _java_declarator_names(declaration_node, source: bytes) -> list[str]:
    names: list[str] = []
    for child in declaration_node.children:
        if child.type != "variable_declarator":
            continue
        name_node = child.child_by_field_name("name")
        if name_node is not None:
            name = _read_text(name_node, source)
            if name:
                names.append(name)
    return names


_JAVA_NAMED_BINDINGS = frozenset({
    "formal_parameter", "variable_declarator", "enhanced_for_statement",
    "resource", "catch_formal_parameter", "instanceof_expression",
})

_JAVA_LISTED_BINDINGS = frozenset({
    "inferred_parameters", "record_pattern_component", "type_pattern",
})


def _java_bound_names(method_node, source: bytes) -> set[str]:
    """Every name a Java method binds itself, typed or not: parameters, locals
    (`var` too), lambda, catch, for-each, resource and pattern variables.

    A receiver outside this set and the class's own fields can only be a field
    the class inherits (or one of an enclosing class), never a local."""
    names: set[str] = set()
    stack = [method_node.child_by_field_name("parameters"), method_node.child_by_field_name("body")]
    while stack:
        node = stack.pop()
        if node is None:
            continue
        if node.type in _JAVA_NAMED_BINDINGS:
            name_node = node.child_by_field_name("name")
            if name_node is not None and name_node.type == "identifier":
                names.add(_read_text(name_node, source))
        elif node.type in _JAVA_LISTED_BINDINGS:
            names.update(_read_text(c, source) for c in node.children if c.type == "identifier")
        elif node.type == "lambda_expression":
            params = node.child_by_field_name("parameters")
            if params is not None and params.type == "identifier":
                names.add(_read_text(params, source))
        stack.extend(node.children)
    return names


def _java_lambda_parameters(
    lambda_node,
    source: bytes,
) -> list[tuple[str, str | None]]:
    parameters = lambda_node.child_by_field_name("parameters")
    if parameters is None:
        return []
    if parameters.type == "identifier":
        return [(_read_text(parameters, source), None)]
    if parameters.type == "inferred_parameters":
        return [
            (_read_text(child, source), None)
            for child in parameters.children
            if child.type == "identifier"
        ]
    bindings: list[tuple[str, str | None]] = []
    for parameter in parameters.children:
        if parameter.type not in ("formal_parameter", "spread_parameter"):
            continue
        name_node = parameter.child_by_field_name("name")
        if name_node is not None:
            bindings.append((
                _read_text(name_node, source),
                _java_receiver_type_name(
                    parameter.child_by_field_name("type"), source
                ),
            ))
    return bindings


def _java_method_receiver_types(
    method_node,
    source: bytes,
    field_types: dict[str, str],
) -> dict[str, str]:
    """Build the receiver type table visible to one Java method.

    Current-class fields are the base scope, and parameters shadow them for the
    full method. Conflicting local declarations are omitted because raw call
    facts do not retain lexical scope.
    """
    method_types: dict[str, str] = {}
    ambiguous: set[str] = set()

    def bind(name: str, type_name: str | None) -> None:
        if not name or not type_name or name in ambiguous:
            return
        previous = method_types.get(name)
        if previous is not None and previous != type_name:
            method_types.pop(name, None)
            ambiguous.add(name)
        else:
            method_types[name] = type_name

    params = method_node.child_by_field_name("parameters")
    if params is not None:
        for param in params.children:
            if param.type not in ("formal_parameter", "spread_parameter"):
                continue
            type_name = _java_receiver_type_name(
                param.child_by_field_name("type"), source
            )
            name_node = param.child_by_field_name("name")
            if name_node is not None:
                bind(_read_text(name_node, source), type_name)

    body = method_node.child_by_field_name("body")
    stack = list(body.children) if body is not None else []
    while stack:
        node = stack.pop()
        if node.type in (
            "class_declaration",
            "class_body",
            "interface_declaration",
            "record_declaration",
            "enum_declaration",
            "annotation_type_declaration",
        ):
            continue
        if node.type == "lambda_expression":
            # Raw calls are method-scoped, so a lambda-local binding cannot be
            # distinguished from an enclosing binding with the same name.
            for name, type_name in _java_lambda_parameters(node, source):
                if type_name is None or field_types.get(name) not in (None, type_name):
                    method_types.pop(name, None)
                    ambiguous.add(name)
                else:
                    bind(name, type_name)
        if node.type == "local_variable_declaration":
            type_name = _java_receiver_type_name(
                node.child_by_field_name("type"), source
            )
            for name in _java_declarator_names(node, source):
                if field_types.get(name) not in (None, type_name):
                    method_types.pop(name, None)
                    ambiguous.add(name)
                else:
                    bind(name, type_name)
        stack.extend(node.children)

    table = dict(field_types)
    table.update(method_types)
    for name in ambiguous:
        table.pop(name, None)
    table.update({f"this.{name}": type_name for name, type_name in field_types.items()})
    return table


_PY_TYPE_ALIAS_ANNOTATIONS = frozenset({
    "TypeAlias", "typing.TypeAlias", "typing_extensions.TypeAlias",
})

_PY_NEW_TYPE_CALLEES = frozenset({"NewType", "typing.NewType", "typing_extensions.NewType"})


def _python_alias_name(stmt, source: bytes) -> str | None:
    """The type name a module-level statement declares as an explicit alias.

    `type Vector = ...` / `type Pair[T] = ...` (PEP 695), `Matrix: TypeAlias = ...`
    and `UserId = NewType("UserId", int)` each declare one. A bare
    `JsonValue = Union[...]` is an alias by convention only and is not one.
    A same-name re-export (`Field: TypeAlias = core.Field`, `type Field =
    core.Field[int]`, or `Field: TypeAlias = Field` after `from core import
    Field`) denotes the original type and declares no new name, so it
    returns None: references keep resolving to the one real `Field`.
    """
    if stmt.type == "type_alias_statement":
        left, right = stmt.child_by_field_name("left"), stmt.child_by_field_name("right")
        name = _read_text(left, source).split("[", 1)[0].strip() if left is not None else ""
    elif stmt.type == "expression_statement" and len(stmt.named_children) == 1:
        assign = stmt.named_children[0]
        left = assign.child_by_field_name("left") if assign.type == "assignment" else None
        if left is None or left.type != "identifier":
            return None
        name, right = _read_text(left, source), assign.child_by_field_name("right")
        annotation = assign.child_by_field_name("type")
        if annotation is None:
            callee = right.child_by_field_name("function") if right is not None and right.type == "call" else None
            # NewType always mints a new type, even under its own name.
            return name if callee is not None and _read_text(callee, source) in _PY_NEW_TYPE_CALLEES else None
        if _read_text(annotation, source).strip() not in _PY_TYPE_ALIAS_ANNOTATIONS:
            return None
    else:
        return None
    if not name.isidentifier():
        return None
    target = _read_text(right, source).split("[", 1)[0].strip() if right is not None else ""
    if target.rsplit(".", 1)[-1] == name:
        return None
    return name


def _python_pre_scan_underscore_collisions(root_node, source: bytes, stem: str) -> dict[str, set[str]]:
    """Pre-scan a Python module for name-only differences that collapse to one node id.

    ``ids.py:make_id`` strips leading/trailing underscores from every part before
    normalizing, so ``_get_connection`` and ``get_connection`` mint the SAME id.
    ``add_node`` then silently drops whichever declaration is walked second — no
    warning, exit 0 — so a public method can be entirely absent from the graph
    while its private-by-convention sibling (or a dunder, which strips the same
    way: ``__x``/``__x__``/``x`` all collapse too) occupies the public name (#3302).

    Returns ``{plain_nid: {raw names that would collide on it}}`` for every
    module-level function, module-level class, and direct method of a
    module-level class — the cases the id-minting code actually distinguishes
    via ``parent_class_nid``. Module-level classes share the functions' scope, so
    ``class Session`` / ``def session()`` and ``class Foo`` / ``class FOO``
    (casefold) collide there too (#2810). Methods are keyed under their class's
    *resolved* id: a salted class mints its methods under the salted id, so
    keying them under the plain one would miss every method collision inside it.
    Deliberately does not recurse into nested classes or nested functions: this
    keeps the scope key trivially exact (matching ``_make_id(stem, class_name)``,
    which only holds because Python never populates ``namespace_stack``) rather
    than replicating the corpus-wide id-computation rules for every nesting shape.
    A collision entirely inside an unhandled nested scope is simply not caught
    here — a strict miss, never a false positive, since the map is only ever
    consulted for a nid this same scan actually computed.
    """
    groups: dict[str, set[str]] = {}

    def _record(plain_nid: str, name: str) -> None:
        groups.setdefault(plain_nid, set()).add(name)

    def _undecorated(node):
        # `@dataclass class X` / `@property def x` wrap the definition in a
        # decorated_definition; the walker mints the wrapped one's id unchanged.
        if node.type == "decorated_definition":
            return node.child_by_field_name("definition") or node
        return node

    classes: list = []  # (class_name, body) for the method pass below
    for child in map(_undecorated, root_node.children):
        alias_name = _python_alias_name(child, source)
        if alias_name:
            _record(_make_id(stem, alias_name), alias_name)
        elif child.type == "function_definition":
            name_node = child.child_by_field_name("name")
            if name_node is not None:
                name = _read_text(name_node, source)
                if name:
                    _record(_make_id(stem, name), name)
        elif child.type == "class_definition":
            class_name_node = child.child_by_field_name("name")
            body = child.child_by_field_name("body")
            if class_name_node is None or body is None:
                continue
            class_name = _read_text(class_name_node, source)
            if not class_name:
                continue
            _record(_make_id(stem, class_name), class_name)
            classes.append((class_name, body))

    module_groups = {nid: names for nid, names in groups.items() if len(names) >= 2}
    for class_name, body in classes:
        class_nid = _underscore_salted_nid(_make_id(stem, class_name), class_name, module_groups)
        for member in map(_undecorated, body.children):
            if member.type != "function_definition":
                continue
            name_node = member.child_by_field_name("name")
            if name_node is None:
                continue
            name = _read_text(name_node, source)
            if name:
                _record(_make_id(class_nid, name), name)

    return {nid: names for nid, names in groups.items() if len(names) >= 2}


def _underscore_salted_nid(plain_nid: str, name: str, groups: dict[str, set[str]],
                           private_prefixes: tuple[str, ...] = ("_",),
                           private_suffixes: tuple[str, ...] = (),
                           leaf=None) -> str:
    """Resolve a declaration's real node id against the collision map.

    Shared by the Python and C# pre-scans (#3302, #4415). A name with no
    leading underscore at all is "public" per PEP 8 convention.
    When a collision group has exactly one public member, that member keeps the
    plain id — cross-file/documentation references overwhelmingly target the
    public name, and keeping it stable means an incremental rebuild that adds or
    removes a private-by-convention sibling re-points nothing. Every other
    member of the group (including the public one when it is NOT unique, e.g.
    `_x`/`__x` colliding with no public member at all) is salted, so the outcome
    never depends on declaration order — mirrors the exported/unexported rule
    the Go extractor uses for its own case-only collision (#2779).
    ``private_prefixes`` widens what counts as non-public: JS/TS also marks
    members private with ``$`` and ``#`` (#4475).
    ``private_suffixes`` does the same for a trailing mark: C++ spells a
    private member ``find_`` as often as ``_find``.
    ``leaf`` maps a name to the part whose spelling decides that (Lua judges
    ``M._load`` by ``_load``).
    """
    names = groups.get(plain_nid)
    if not names or len(names) < 2:
        return plain_nid
    public = [n for n in names
              for part in [leaf(n) if leaf is not None else n]
              if not part.startswith(private_prefixes) and not part.endswith(private_suffixes)]
    if len(public) == 1 and name == public[0]:
        return plain_nid
    salt = hashlib.sha1(name.encode("utf-8"), usedforsecurity=False).hexdigest()[:6]
    return _make_id(plain_nid, salt)


_JS_PRIVATE_MEMBER_PREFIXES = ("_", "$", "#")

_JS_MEMBER_METHOD_TYPES = ("method_definition", "method_signature", "abstract_method_signature")


def _ts_function_property(member: Node) -> bool:
    """Recognize a property with an explicit function type."""
    if member.type != "property_signature":
        return False
    annotation = member.child_by_field_name("type")
    while annotation is not None and annotation.type in ("type_annotation", "parenthesized_type"):
        annotation = next((child for child in annotation.named_children if not child.is_extra), None)
    return annotation is not None and annotation.type == "function_type"


def _js_member_nid(class_nid: str, member_node, name: str, source: bytes,
                   groups_cache: dict, *, include_function_properties: bool = False) -> str:
    """Node id for a JS/TS class member, salted when a sibling collides (#4475).

    ``make_id`` drops ``_``, ``$`` and ``#``, so ``updateHash`` / ``_updateHash``,
    ``close`` / ``#close`` and ``set`` / ``$set`` in one class body mint one id
    and the second declaration vanished. The member names of the enclosing
    class body are grouped by the id they would get (methods, signatures and
    function-valued fields, the members the walk turns into ``.name()`` nodes),
    then ``_underscore_salted_nid`` applies the Python/C# rule: a unique public
    name keeps the plain id, every other colliding name gets a salted one.
    Members that collide with nothing keep their old id. Getter/setter pairs
    and overloads share one name, so they are not a collision.
    """
    body = member_node.parent
    if body is None:
        return _make_id(class_nid, name)
    key = (class_nid, body.start_byte, body.end_byte)
    groups = groups_cache.get(key)
    if groups is None:
        names: dict[str, set[str]] = {}
        for c in body.children:
            if c.type in _JS_MEMBER_METHOD_TYPES or (
                include_function_properties and _ts_function_property(c)
            ):
                name_node = c.child_by_field_name("name")
            elif c.type in ("field_definition", "public_field_definition"):
                value = c.child_by_field_name("value")
                if value is None or value.type not in _JS_FUNCTION_VALUE_TYPES:
                    continue
                name_node = c.child_by_field_name("property") or c.child_by_field_name("name")
            else:
                continue
            text = _read_text(name_node, source) if name_node is not None else ""
            if text:
                names.setdefault(_make_id(class_nid, text), set()).add(text)
        groups = {nid: ns for nid, ns in names.items() if len(ns) >= 2}
        groups_cache[key] = groups
    return _underscore_salted_nid(_make_id(class_nid, name), name, groups,
                                  _JS_PRIVATE_MEMBER_PREFIXES)


def _lua_field_name(name: str) -> str:
    """``M:load`` and ``M.load`` name one table field; spell both with ``.``."""
    return name.replace(":", ".")


def _lua_field_leaf(name: str) -> str:
    return name.rsplit(".", 1)[-1]


# GPU C++ dialects (Metal, CUDA) route through the C++ extractor, but their
# address-space / execution-space / function qualifiers are not part of the C++
# grammar. tree-sitter-cpp parses a leading qualifier (`kernel`, `__global__`,
# ...) as the declaration's `type_identifier` (the real type is pushed into an
# ERROR node), and the type-ref collector would emit it. Each one then becomes a
# sourceless, corpus-shared god node that every shader/kernel `references` — a
# provenance violation (a node with no source_file) that also pollutes god-node
# rankings. These words are legal identifiers in plain C++, so the filter is
# keyed by file extension and never applied to `.cpp`/`.cc`/`.h`/etc.
_METAL_TYPE_QUALIFIER_KEYWORDS = frozenset({
    "kernel", "vertex", "fragment",
    "device", "constant", "threadgroup", "threadgroup_imageblock",
    "thread", "ray_data", "object_data",
})

_CUDA_TYPE_QUALIFIER_KEYWORDS = frozenset({
    "__global__", "__device__", "__host__", "__shared__", "__constant__",
    "__managed__", "__restrict__", "__forceinline__", "__noinline__",
    "__grid_constant__", "__launch_bounds__",
})

_CPP_DIALECT_TYPE_QUALIFIERS: dict[str, frozenset[str]] = {
    ".metal": _METAL_TYPE_QUALIFIER_KEYWORDS,
    ".cu": _CUDA_TYPE_QUALIFIER_KEYWORDS,
    ".cuh": _CUDA_TYPE_QUALIFIER_KEYWORDS,
}


class _CppStdName(str):
    """A type name that was written `std::`-qualified (`std::chrono::seconds` ->
    ``seconds``). The reference keeps its tail as its label, but it names the
    standard library, so ``ensure_named_node`` gives it a stub of its own that
    the corpus-wide rewire never maps onto a project symbol (#5219)."""
    __slots__ = ()


def _python_collect_param_refs(params_node, source: bytes) -> list[tuple[str, str]]:
    """Collect type refs from each typed parameter under a `parameters` node."""
    out: list[tuple[str, str]] = []
    if params_node is None:
        return out
    for child in params_node.children:
        if child.type in ("typed_parameter", "typed_default_parameter"):
            type_node = child.child_by_field_name("type")
            _python_collect_type_refs(type_node, source, False, out)
    return out


# pytest fixtures (#ISSUE). A test or fixture names a fixture as a parameter:
# `def test_x(runner): runner.invoke(cli)`, with `runner` defined in the same
# file or a conftest.py above it. The parameter has no annotation, so it is
# typed from what the fixture returns.
_PYTEST_FIXTURE_DECORATORS = frozenset({"pytest.fixture", "fixture", "pytest_asyncio.fixture"})

_PYTHON_ITERATOR_WRAPPERS = frozenset({
    "Iterator", "Iterable", "Generator", "AsyncIterator", "AsyncIterable", "AsyncGenerator",
})

# A fixture whose returned type is unknown still shadows one further up.
PYTEST_FIXTURE_UNTYPED = "?"


def _python_is_pytest_fixture(func_node, source: bytes) -> bool:
    parent = func_node.parent
    if parent is None or parent.type != "decorated_definition":
        return False
    for dec in parent.children:
        if dec.type != "decorator":
            continue
        expr = next(iter(dec.named_children), None)
        if expr is not None and expr.type == "call":
            expr = expr.child_by_field_name("function")
        if expr is not None and _read_text(expr, source) in _PYTEST_FIXTURE_DECORATORS:
            return True
    return False


def _python_base_name_node(arg):
    """The `identifier` a Python class base names, or None.

    A parameterized base (`Base[T]`, `Repo[User]`) parses as a `subscript`
    whose `value` field is the base itself; the `[...]` holds only type
    arguments. `mod.Base`, `mod.Base[T]` and calls stay None.

    Known limitation: a subscript whose value is a plain identifier that is not
    a type (`class Dyn(registry['k'])`) is indistinguishable from `Base[int]`
    at the AST level, so it yields the identifier (`registry`) here and may emit
    a spurious `inherits` edge. Harmless unless a corpus class is literally named
    `registry`; the common generic case dominates.
    """
    if arg.type == "subscript":
        arg = arg.child_by_field_name("value")
    return arg if arg is not None and arg.type == "identifier" else None


def _python_annotation_class(type_node, source: bytes) -> str | None:
    """`Client`, `mod.Client`, or the item of `Iterator[Client]` /
    `Generator[Client, None, None]` (a yield fixture); anything else is None."""
    node = type_node
    while node is not None and node.type == "type":
        node = next(iter(node.named_children), None)
    if node is None:
        return None
    if node.type == "generic_type":
        head = next((c for c in node.named_children if c.type in ("identifier", "attribute")), None)
        params = next((c for c in node.named_children if c.type == "type_parameter"), None)
        if head is None or params is None:
            return None
        if _read_text(head, source).rsplit(".", 1)[-1] not in _PYTHON_ITERATOR_WRAPPERS:
            return None
        return _python_annotation_class(next(iter(params.named_children), None), source)
    if node.type not in ("identifier", "attribute"):
        return None
    name = _read_text(node, source).rsplit(".", 1)[-1]
    return name if name[:1].isupper() else None


def _python_fixture_type(func_node, source: bytes, local_types: dict[str, str | None]) -> str:
    """The class a fixture returns or yields: its return annotation, else every
    `return` / `yield` naming one class (`return CliRunner()`, `yield client`
    after `client = Client()`). Anything else is PYTEST_FIXTURE_UNTYPED."""
    ret = func_node.child_by_field_name("return_type")
    if ret is not None:
        return _python_annotation_class(ret, source) or PYTEST_FIXTURE_UNTYPED
    found: set[str | None] = set()
    body = func_node.child_by_field_name("body")
    stack = list(body.children) if body is not None else []
    while stack:
        node = stack.pop()
        if node.type in ("function_definition", "class_definition", "lambda"):
            continue
        value = None
        if node.type == "return_statement":
            value = next(iter(node.named_children), None)
        elif node.type == "yield":
            value = next(iter(node.named_children), None)
        else:
            stack.extend(node.children)
            continue
        if value is None:
            continue
        if value.type == "call":
            fn = value.child_by_field_name("function")
            name = _read_text(fn, source).rsplit(".", 1)[-1] if fn is not None and fn.type in ("identifier", "attribute") else ""
            found.add(name if name[:1].isupper() else None)
        elif value.type == "identifier":
            found.add(local_types.get(_read_text(value, source)))
        else:
            found.add(None)
    if len(found) == 1:
        only = next(iter(found))
        if only:
            return only
    return PYTEST_FIXTURE_UNTYPED


def _python_untouched_params(func_node, source: bytes) -> set[str]:
    """Parameters with no annotation and no default that the body never rebinds:
    the ones pytest may fill with a fixture."""
    params = func_node.child_by_field_name("parameters")
    names: set[str] = set()
    if params is not None:
        for child in params.children:
            if child.type == "identifier":
                names.add(_read_text(child, source))
    rebound: set[str] = set()
    body = func_node.child_by_field_name("body")
    stack = list(body.children) if body is not None else []
    while stack:
        node = stack.pop()
        if node.type in ("function_definition", "class_definition", "lambda"):
            continue
        if node.type in ("assignment", "augmented_assignment", "for_statement", "for_in_clause"):
            _python_collect_assignment_targets(node.child_by_field_name("left"), source, rebound)
        elif node.type == "named_expression":
            _python_collect_assignment_targets(node.child_by_field_name("name"), source, rebound)
        elif node.type in ("as_pattern_target", "global_statement", "nonlocal_statement", "delete_statement"):
            stack_ids = [node]
            while stack_ids:
                cur = stack_ids.pop()
                if cur.type == "identifier":
                    rebound.add(_read_text(cur, source))
                stack_ids.extend(cur.children)
        stack.extend(node.children)
    return names - rebound - {"self", "cls"}


def _python_is_test_module(str_path: str) -> bool:
    name = str_path.replace("\\", "/").rsplit("/", 1)[-1]
    return name == "conftest.py" or (name.startswith("test_") and name.endswith(".py")) or name.endswith("_test.py")


def _python_collect_assignment_targets(node, source: bytes, out: set[str]) -> None:
    """Identifiers bound as `pattern` targets under a Python AST subtree.

    Recurses through `pattern_list` / `tuple_pattern` / `list_pattern` so tuple
    unpacking (`a, b = ...`, `for a, b in ...`) contributes every bound name.
    """
    if node is None:
        return
    if node.type == "identifier":
        out.add(_read_text(node, source))
        return
    if node.type in ("pattern_list", "tuple_pattern", "list_pattern"):
        for c in node.children:
            _python_collect_assignment_targets(c, source, out)


def _python_import_bound_names(node, source: bytes) -> list[str]:
    """Local names an `import_statement`/`import_from_statement` node binds.

    A plain `import x` binds `x`; `import x as y` binds `y`; `from m import
    x` binds `x`; `from m import x as y` binds `y`. `from m import *` binds
    no name graphify can see without resolving the imported module, so the
    wildcard contributes nothing here, same convention as the receiver
    shadow checker's own `import_names` this mirrors.
    """
    names: list[str] = []
    past_import = False
    for item in node.children:
        if item.type == "import":
            past_import = True
            continue
        if not past_import:
            continue
        if item.type == "aliased_import":
            alias = item.child_by_field_name("alias")
            if alias is not None:
                names.append(_read_text(alias, source))
        elif item.type == "dotted_name":
            names.append(_read_text(item, source).split(".")[0])
    return names


def _python_local_import_names(func_def_node, source: bytes) -> set[str]:
    """Names a Python function body's OWN `import`/`from ... import` statements
    bind, not descending into nested `function_definition`/`class_definition`/
    `lambda` subtrees (their imports belong to a different scope).

    A narrower, import-only analogue of `_python_local_bound_names`: kept
    separate so the bare-call lexical resolution guard built on it (#5421)
    does not also start suppressing the parameter-shadowing case, which is a
    distinct, already-tracked issue (#5418).
    """
    bound: set[str] = set()

    def walk(n) -> None:
        for child in n.children:
            t = child.type
            if t in ("function_definition", "class_definition", "lambda"):
                continue
            if t in ("import_statement", "import_from_statement"):
                bound.update(_python_import_bound_names(child, source))
            walk(child)

    body = func_def_node.child_by_field_name("body")
    if body is not None:
        walk(body)
    return bound


def _python_call_shadowed_by_local_import(node, callee_name: str, source: bytes) -> bool:
    """Does an enclosing Python function body, or a directly enclosing class
    body, bind `callee_name` via its OWN `import`/`from ... import` statement?

    A function-local import is only valid in its own lexical scope: `from m
    import x` inside `caller()` binds `x` there, so a bare `x()` call in that
    body names the imported symbol, not a same-named module-level function or
    class elsewhere in the file (#5421). A closure keeps this binding visible
    to a nested `def` too, so a miss at the nearest enclosing function climbs
    to the next enclosing function, same as a captured parameter would be
    (#5421's deep, nested closure case). A class body is not part of that
    chain: its own bindings are invisible to its methods without `self`/the
    class name, so a class is checked only when `node` sits directly in its
    body (not inside one of its methods), and climbing past a class (from a
    nested method, or from the class's own decorator/base list, evaluated
    before the class exists) never counts that class's own imports, though it
    still continues on to whatever scope encloses the class. Requires the
    walk to have arrived through a function's own body, not its
    parameters/decorators or a default/annotation value (which evaluate in
    the scope around it): a call reached that way is left unshadowed and the
    walk stops there rather than climbing further, a narrow gap this
    conservative check accepts rather than risk suppressing a real edge.
    """
    n = node
    own_scope = True
    while (parent := n.parent) is not None:
        if parent.type == "class_definition" and not own_scope:
            # A class scope never propagates its own bindings to a nested
            # method or a nested class, whether climbing up from one or
            # reached through this class's own decorator/base list: skip it
            # and keep climbing to whatever encloses it, which a nested
            # method CAN still close over.
            n = parent
            continue
        if parent.type in ("function_definition", "class_definition"):
            body = parent.child_by_field_name("body")
            if body is not None and n == body:
                if callee_name in _python_local_import_names(parent, source):
                    return True
                own_scope = False
                n = parent
                continue
            return False
        n = parent
    return False


# Languages whose `self`/`this` member calls bind through _self_call_target.
_SELF_CALL_LANGUAGES = frozenset({
    "tree_sitter_python", "tree_sitter_javascript", "tree_sitter_typescript",
    "tree_sitter_swift", "tree_sitter_ruby", "tree_sitter_php",
})


def _self_call_target(
    caller_nid: str,
    callee: str,
    receiver: str,
    label_to_nid: dict[str, str],
    scope_parents: dict[str, str],
    method_owner: dict[str, str],
    methods_by_owner: dict[tuple[str, str], str],
    class_bases: dict[str, list[str]],
    walk_bases: bool = True,
    require_method_owner: bool = False,
) -> str | None:
    """In-file target of a known current-instance or base-instance method call.

    ``walk_bases=False`` stops after the caller's own class and otherwise keeps
    the plain lookup: JS/TS `extends` edges come from the later symbol pass, so
    the chain is unknown here and an inherited `this.m()` must not be refused.

    The receiver is the caller's own instance, so the lookup starts at the
    enclosing class (skipped for `super`) and walks its in-file bases one level
    at a time, nearest first, the order the ObjC resolver already uses for
    `self`. Two hits on one level are a multiple-inheritance tie this pass
    cannot order, so neither is bound. A method of a class outside that chain is
    never the target: the file-wide name map used to hand `self.save()` in one
    class to whichever class declared save() last. A file-wide hit that is not
    a method (a module-level callable stored on the instance) still binds, as
    before.
    """
    scope: str | None = caller_nid
    while scope and scope not in method_owner:
        scope = scope_parents.get(scope)
    fallback = label_to_nid.get(callee)
    if not scope:
        return None if require_method_owner else fallback
    level = [method_owner[scope]]
    seen: set[str] = set()
    skip_own = receiver == "super"
    while level:
        seen.update(level)
        if not skip_own:
            hits = {methods_by_owner[(c, callee)] for c in level if (c, callee) in methods_by_owner}
            if hits:
                return hits.pop() if len(hits) == 1 else None
        if not walk_bases:
            # JS/TS: the `extends` chain is unknown at this pass. An inherited
            # `this.m()` must keep the plain lookup, but `super.m()` can never
            # mean the caller's own method, so a file-wide fallback here is just
            # a wrong self-loop onto the overriding method — fail closed instead.
            return None if skip_own else fallback
        skip_own = False
        level = list(dict.fromkeys(
            base for c in level for base in class_bases.get(c, ()) if base not in seen
        ))
    return None if fallback in method_owner else fallback


# Languages whose unqualified `m()` call binds through _lexical_call_target, with
# the relations that bring a supertype's methods into a class: a Java interface's
# and a Scala trait's are inherited, a C# interface's are not (_lexical_class_bases
# skips those by name, so a class called IOBase is still a base). Kotlin is left
# out: it falls back to a top-level function when a member's parameters do not fit.
_LEXICAL_CALL_LANGUAGES = {
    "tree_sitter_java": ("inherits", "implements"),
    "tree_sitter_c_sharp": ("inherits", "implements"),
    "tree_sitter_scala": ("inherits", "mixes_in"),
    "tree_sitter_cpp": ("inherits",),
}


def _lexical_class_bases(
    edges: list[dict],
    relations: tuple[str, ...],
    label_by_nid: dict[str, str],
    nid_to_sf: dict[str, str],
    method_owner: dict[str, str],
    methods_by_owner: dict[tuple[str, str], str],
    class_parent: dict[str, str],
    interfaces: set[str],
) -> dict[str, list[str]]:
    """Supertypes of each class, in declaration order, for _lexical_call_target.

    Targets named in ``interfaces`` (C#: those the file declares) are left out. A
    base declared further down the file is still a sourceless stub during the call
    walk, so it is read as the one class of this file that bears its name; two such
    classes, or none, leave it a stub. An anonymous class (a class inside a method)
    is labelled with the type after its ``new``, which is read the same way.
    """
    supers = [e for e in edges if e["relation"] in relations and label_by_nid.get(e["target"]) not in interfaces]
    by_name: dict[str, list[str]] = {}
    for nid in dict.fromkeys([owner for owner, _ in methods_by_owner] + [e["source"] for e in supers]):
        if class_parent.get(nid) not in method_owner:   # an anonymous class is labelled with its base
            by_name.setdefault(label_by_nid.get(nid, ""), []).append(nid)
    bases: dict[str, list[str]] = {}
    for e in supers:
        target = e["target"]
        if not nid_to_sf.get(target):
            named = by_name.get(label_by_nid.get(target, ""), [])
            if len(named) == 1:
                target = named[0]
        bases.setdefault(e["source"], []).append(target)
    for nid, outer in class_parent.items():
        if outer in method_owner:
            named = by_name.get(label_by_nid.get(nid, "").split("<", 1)[0].strip(), [])
            if len(named) == 1:
                bases.setdefault(nid, []).append(named[0])
    return bases


def _lexical_call_target(
    caller_nid: str,
    callee: str,
    label_to_nid: dict[str, str],
    method_owner: dict[str, str],
    methods_by_owner: dict[tuple[str, str], str],
    class_bases: dict[str, list[str]],
    class_parent: dict[str, str],
) -> str | None:
    """In-file target of an unqualified call ``m()`` made from a method.

    The nearest class that has an ``m``: the caller's own class and its in-file
    bases (nearest first, as _self_call_target walks them), then the class around
    it, and so on outward; an anonymous class steps out through the method that
    holds it. Two hits on one level are a tie this pass cannot order: neither is
    bound. A name no class on that path declares (a free function, a constructor
    call) keeps the file-wide lookup, as does a walk that reaches a nested class
    shared by several classes of one name, since which class lies around it is
    unknown. A supertype outside this file is invisible, so a method inherited
    from it can lose to an enclosing class that declares the same name.
    """
    cls: str | None = method_owner.get(caller_nid, caller_nid)
    visited: set[str] = set()
    while cls and cls not in visited:
        visited.add(cls)
        level = [cls]
        seen: set[str] = set()
        while level:
            seen.update(level)
            hits = {methods_by_owner[(c, callee)] for c in level if (c, callee) in methods_by_owner}
            if hits:
                return hits.pop() if len(hits) == 1 else None
            level = list(dict.fromkeys(
                base for c in level for base in class_bases.get(c, ()) if base not in seen
            ))
        outer = class_parent.get(cls)
        cls = method_owner.get(outer, outer) if outer else None
    return label_to_nid.get(callee)


def _python_local_bound_names(func_def_node, source: bytes) -> set[str]:
    """Names bound LOCALLY inside a Python function: parameters plus assignment,
    `for`, `with ... as`, and comprehension targets.

    Used by the indirect-dispatch guard to reject a call-argument identifier that
    is a parameter or a local binding — it names a local value, not the module-
    level function/class that happens to share the name. Nested `function_definition`
    and `class_definition` subtrees are NOT descended into: their bindings belong
    to a different scope.
    """
    bound: set[str] = set()
    bound |= _python_param_names(func_def_node.child_by_field_name("parameters"), source)

    def walk(n) -> None:
        for child in n.children:
            t = child.type
            if t in ("function_definition", "class_definition", "lambda"):
                continue  # inner scope — its bindings are not this function's locals
            if t == "assignment":
                _python_collect_assignment_targets(
                    child.child_by_field_name("left"), source, bound
                )
            elif t in ("for_statement", "for_in_clause"):
                _python_collect_assignment_targets(
                    child.child_by_field_name("left"), source, bound
                )
            elif t == "with_statement":
                for item in child.children:
                    if item.type == "with_clause":
                        for wi in item.children:
                            if wi.type == "with_item":
                                alias = wi.child_by_field_name("alias")
                                _python_collect_assignment_targets(alias, source, bound)
            elif t == "named_expression":  # walrus :=
                _python_collect_assignment_targets(
                    child.child_by_field_name("name"), source, bound
                )
            walk(child)

    body = func_def_node.child_by_field_name("body")
    if body is not None:
        walk(body)
    return bound


def _python_module_bound_names(root, source: bytes) -> set[str]:
    """Names rebound by assignment at MODULE scope (top-level `x = ...`, `for`, walrus).

    The module-scope analogue of the per-function shadow set: a dispatch-table value
    whose name is reassigned to data at module level (`handler = build()`) names that
    value, not a same-named function, so it must not manufacture an indirect edge.
    Function and class bodies are not descended into — their bindings are local.
    """
    bound: set[str] = set()

    def walk(n) -> None:
        for child in n.children:
            t = child.type
            if t in ("function_definition", "class_definition", "lambda"):
                continue  # inner scope — not a module-level binding
            if t == "assignment":
                _python_collect_assignment_targets(
                    child.child_by_field_name("left"), source, bound
                )
            elif t in ("for_statement", "for_in_clause"):
                _python_collect_assignment_targets(
                    child.child_by_field_name("left"), source, bound
                )
            elif t == "named_expression":  # walrus :=
                _python_collect_assignment_targets(
                    child.child_by_field_name("name"), source, bound
                )
            walk(child)

    walk(root)
    return bound


def _python_receiver_shadow_checker(root, source: bytes, *, module_bindings=None):
    """Conservative lexical guard for a module or proved module-instance receiver.

    A module-root plain import is the only eligible binding. Other bindings in
    any enclosing scope make the receiver unsafe, regardless of statement order.
    Cache each scope scan because every member call in that scope asks again.
    """
    scope_types = {"module", "function_definition", "class_definition", "lambda"}
    scopes: dict[int, tuple[set[str], dict[str, int], bool]] = {}
    # A nested function can mutate module/captured bindings later. Dynamic
    # namespace operations can also replace an import without an assignment AST.
    dynamic_binding = False
    dynamic_names = {"exec", "eval", "globals", "locals", "vars", "setattr", "delattr"}
    pending = [root]
    while pending:
        candidate = pending.pop()
        # Namespace mutators can be called directly, qualified, or saved under
        # an alias. Reject references as well as calls, including imported aliases.
        if (candidate.type in {"global_statement", "nonlocal_statement"}
                or (candidate.type == "identifier"
                    and _read_text(candidate, source) in dynamic_names)):
            dynamic_binding = True
            break
        pending.extend(candidate.named_children)

    def target_names(node, names: set[str]) -> bool:
        if node is None:
            return False
        if node.type == "identifier":
            names.add(_read_text(node, source))
            return True
        if node.type in {"tuple_pattern", "list_pattern", "pattern_list",
                         "parenthesized_expression", "as_pattern_target"}:
            return all(target_names(c, names) for c in node.named_children)
        if node.type in {"attribute", "subscript"}:
            return target_names(node.child_by_field_name("object") or node.named_children[0], names)
        return False

    def import_names(node) -> list[str] | None:
        names: list[str] = []
        past_import = False
        for item in node.children:
            if item.type == "import":
                past_import = True
                continue
            if not past_import:
                continue
            if item.type == "aliased_import":
                alias = item.child_by_field_name("alias")
                if alias is None:
                    return None
                names.append(_read_text(alias, source))
            elif item.type == "dotted_name":
                names.append(_read_text(item, source).split(".")[0])
            elif item.type == "wildcard_import":
                return None
        return names

    def facts(scope):
        key = scope.id
        if key in scopes:
            return scopes[key]
        bound: set[str] = set()
        plain_imports: dict[str, int] = {}
        unsafe = bool(scope.has_error or scope.child_by_field_name("type_parameters")
                      or (scope.type == "module" and dynamic_binding))
        if scope.type in {"function_definition", "lambda"}:
            bound.update(_python_param_names(scope.child_by_field_name("parameters"), source))

        def bind_names(node, names) -> None:
            # A module-instance query supplies the exact declaration/assignment
            # nodes it has proved. Every other binding still shadows the name.
            bound.update(name for name in names if not (
                scope.type == "module" and module_bindings is not None
                and node.id in module_bindings.get(name, ())
            ))

        def walk(node) -> None:
            nonlocal unsafe
            for child in node.named_children:
                kind = child.type
                if kind in {"function_definition", "class_definition"}:
                    name = child.child_by_field_name("name")
                    if name is None:
                        unsafe = True
                    else:
                        bind_names(child, [_read_text(name, source)])
                    continue
                if kind == "lambda":
                    continue
                if kind in {"global_statement", "nonlocal_statement", "match_statement", "ERROR"}:
                    unsafe = True
                    continue
                if kind in {"import_statement", "import_from_statement"}:
                    names = import_names(child)
                    if names is None:
                        unsafe = True
                    elif kind == "import_statement" and scope.type == "module" and node == scope:
                        for name in names:
                            plain_imports[name] = plain_imports.get(name, 0) + 1
                    else:
                        bind_names(child, names)
                    continue
                if kind in {"assignment", "augmented_assignment", "for_statement", "for_in_clause"}:
                    assigned_names: set[str] = set()
                    if not target_names(child.child_by_field_name("left"), assigned_names):
                        unsafe = True
                    bind_names(child, assigned_names)
                elif kind == "type_alias_statement":
                    left = child.child_by_field_name("left")
                    name = _read_text(left, source).split("[", 1)[0].strip() if left is not None else ""
                    if name.isidentifier():
                        bound.add(name)
                    else:
                        unsafe = True
                elif kind == "named_expression":
                    if not target_names(child.child_by_field_name("name"), bound):
                        unsafe = True
                elif kind == "with_item":
                    alias = child.child_by_field_name("alias")
                    value = child.child_by_field_name("value")
                    if alias is None and value is not None and value.type == "as_pattern":
                        alias = value.child_by_field_name("alias")
                    if alias is not None and not target_names(alias, bound):
                        unsafe = True
                elif kind == "as_pattern" and node.type == "except_clause":
                    if not target_names(child.child_by_field_name("alias"), bound):
                        unsafe = True
                elif kind == "delete_statement":
                    for item in child.named_children:
                        if not target_names(item, bound):
                            unsafe = True
                walk(child)

        body = scope if scope.type == "module" else scope.child_by_field_name("body")
        if body is None:
            unsafe = True
        else:
            walk(body)
        scopes[key] = (bound, plain_imports, unsafe)
        return scopes[key]

    def is_shadowed(call, receiver: str) -> bool:
        node = call
        found_module = False
        while node is not None:
            if node.type in scope_types:
                bound, plain_imports, unsafe = facts(node)
                if unsafe or receiver in bound:
                    return True
                if node.type == "module":
                    found_module = True
                    if module_bindings is not None:
                        if receiver not in module_bindings or plain_imports.get(receiver):
                            return True
                    elif plain_imports.get(receiver) != 1:
                        return True
            node = node.parent
        return not found_module

    return is_shadowed


def _python_module_instance_types(root, source: bytes):
    """Direct module constructor bindings, guarded by the existing lexical scan.

    A constructor must be declared or imported once before the assignment. The
    corpus resolver still has to prove it names a unique visible class. Imports
    under aliases retain the original class name. Conditional bindings, dynamic
    namespace mutation and any other rebindings deliberately stay unresolved.
    """
    declarations: dict[str, list[tuple[str, Node]]] = {}
    assignments = []
    for statement in root.named_children:
        if statement.type == "class_definition":
            name = _read_text(statement.child_by_field_name("name"), source)
            declarations.setdefault(name, []).append((name, statement))
        elif statement.type == "import_from_statement":
            for item in statement.children_by_field_name("name"):
                if item.type == "aliased_import":
                    name = _read_text(item.child_by_field_name("name"), source)
                    local = _read_text(item.child_by_field_name("alias"), source)
                else:
                    name = local = _read_text(item, source)
                if name.isidentifier() and local.isidentifier():
                    declarations.setdefault(local, []).append((name, statement))
        elif statement.type == "expression_statement":
            assignments.extend(c for c in statement.named_children if c.type == "assignment")

    instances = {}
    for assignment in assignments:
        left = assignment.child_by_field_name("left")
        right = assignment.child_by_field_name("right")
        if left is None or left.type != "identifier" or right is None or right.type != "call":
            continue
        function = right.child_by_field_name("function")
        if function is None or function.type != "identifier":
            continue
        receiver, constructor = _read_text(left, source), _read_text(function, source)
        origins = declarations.get(constructor, [])
        if len(origins) != 1 or origins[0][1].start_byte >= assignment.start_byte:
            continue
        class_name, declaration = origins[0]
        allowed = {constructor: {declaration.id}}
        allowed.setdefault(receiver, set()).add(assignment.id)
        shadowed = _python_receiver_shadow_checker(root, source, module_bindings=allowed)
        if not shadowed(assignment, constructor) and not shadowed(assignment, receiver):
            instances[receiver] = (class_name, shadowed)
    return instances


_PYTHON_PROPERTY_DECORATORS = frozenset({"property", "cached_property", "functools.cached_property"})


def _python_is_property(func_node, source: bytes) -> bool:
    """`@property` / `@cached_property` / `@x.getter`: reading the attribute runs it."""
    parent = func_node.parent
    if parent is None or parent.type != "decorated_definition":
        return False
    for dec in parent.children:
        if dec.type != "decorator":
            continue
        expr = next(iter(dec.named_children), None)
        text = _read_text(expr, source) if expr is not None else ""
        if text in _PYTHON_PROPERTY_DECORATORS or text.endswith(".getter"):
            return True
    return False


def _same_node(a, b) -> bool:
    # tree-sitter hands out a new wrapper per access: compare spans, not identity
    return a is not None and b is not None and (a.start_byte, a.end_byte, a.type) == (b.start_byte, b.end_byte, b.type)


def _python_attribute_is_store(node) -> bool:
    """`x.a = ...`, `for x.a in ...`, `del x.a`: not a read of `a`. `x.a += ...`
    is: it reads `a` (the getter runs) before it writes it."""
    child, parent = node, node.parent
    while parent is not None and parent.type in ("pattern_list", "tuple_pattern", "list_pattern"):
        child, parent = parent, parent.parent
    if parent is None:
        return False
    if parent.type in ("assignment", "for_statement", "for_in_clause"):
        return _same_node(parent.child_by_field_name("left"), child)
    return parent.type == "delete_statement"


def _python_property_reads(
    function_bodies, source: bytes, str_path: str,
    var_types: dict[str, dict[str, str | None]],
    attr_types: dict[str, dict[str, str | None]],
    method_owner: dict[str, str],
) -> list[dict]:
    """Raw calls for attribute reads that may run a `@property` getter.

    `response.text` names no call, but reading it runs `Response.text` when that
    is a property. Only reads whose receiver is typed the way a member call
    would be are recorded: `self.a` (minus the fields the class assigns,
    `self.a = ...`), a typed local or parameter (`receiver_type`), and
    `self.X.a` with `X` bound to one class (`_python_self_attr_type`). The
    resolver binds them like member calls and keeps only targets marked
    `_py_property`, as a `references` edge, so a plain field or a method reference gets no edge.
    """
    out: list[dict] = []
    for caller_nid, body in function_bodies:
        owner = method_owner.get(caller_nid, "")
        fields = attr_types.get(owner, {})
        stack = list(getattr(body, "children", ()))
        while stack:
            node = stack.pop()
            if node.type in ("function_definition", "class_definition", "lambda"):
                continue
            stack.extend(node.children)
            if node.type != "attribute":
                continue
            parent = node.parent
            if parent is not None and parent.type == "call" and _same_node(parent.child_by_field_name("function"), node):
                continue  # a method call: the call walk owns it
            if _python_attribute_is_store(node):
                continue
            obj, attr_n = node.child_by_field_name("object"), node.child_by_field_name("attribute")
            if obj is None or attr_n is None:
                continue
            attr = _read_text(attr_n, source)
            typed: dict = {}
            if obj.type == "identifier":
                name = _read_text(obj, source)
                if name == "self":
                    if owner and attr not in fields:
                        typed = {"receiver": "self"}
                else:
                    cls = var_types.get(caller_nid, {}).get(name)
                    if cls:
                        typed = {"receiver": name, "receiver_type": cls}
            else:
                self_attr = _python_self_attr(obj, source)
                cls = fields.get(self_attr) if self_attr else None
                if cls:
                    typed = {"receiver": f"self.{self_attr}", "_python_self_attr_type": cls}
            if typed:
                out.append({
                    "caller_nid": caller_nid,
                    "callee": attr,
                    "is_member_call": True,
                    "source_file": str_path,
                    "source_location": f"L{node.start_point[0] + 1}",
                    "_python_attr_read": True,
                    **typed,
                })
    return out


def _python_self_attr(node, source: bytes) -> str | None:
    """``X`` when ``node`` is the attribute ``self.X`` (#2860), else None."""
    if node is None or node.type != "attribute":
        return None
    obj, attr = node.child_by_field_name("object"), node.child_by_field_name("attribute")
    if obj is None or attr is None or _read_text(obj, source) != "self":
        return None
    return _read_text(attr, source)


def _python_self_attr_bindings(body, source: bytes, local_types: dict[str, str | None] | None = None):
    """Yield ``(attr, type_name)`` for every ``self.attr = ...`` in a method body
    (#2860). ``type_name`` is the annotation (``self.attr: T = ...``) or the bare
    class of ``self.attr = Ctor(...)``, and None for any other value so the
    caller can poison the field; ``self.attr = None`` binds nothing. An unchanged
    typed parameter/local also carries its class through ``self.attr = value``."""
    local_types = local_types or {}
    stack = list(body.named_children)
    while stack:
        node = stack.pop()
        if node.type in ("function_definition", "class_definition", "lambda"):
            continue
        stack.extend(node.named_children)
        left = node.child_by_field_name("left") if node.type == "assignment" else None
        if left is None:
            continue
        value, right = node.child_by_field_name("type"), node.child_by_field_name("right")
        bound_type = None
        if value is None and right is not None:
            if right.type == "none":
                continue
            if right.type == "identifier":
                bound_type = local_types.get(_read_text(right, source))
            value = right.child_by_field_name("function") if right.type == "call" else None
        name = _read_text(value, source) if value is not None else (bound_type or "")
        typed = name.isidentifier() and name[:1].isupper()
        for target in (left.named_children if left.type == "pattern_list" else [left]):
            attr = _python_self_attr(target, source)
            if attr:
                yield attr, (name if typed and target is left else None)


_JS_SCOPE_BOUNDARY = frozenset({
    "function_declaration", "function_expression", "function", "arrow_function",
    "method_definition", "class_declaration", "class", "generator_function",
    "generator_function_declaration",
})


def _js_collect_pattern_idents(node, source: bytes, bound: set) -> None:
    """Collect binding identifier names from a JS/TS pattern (a parameter, or a
    declarator LHS). Recurses through destructuring (object/array patterns, rest)
    but never into the default-value side of `x = default` or a type annotation,
    so only names actually bound by the pattern are collected."""
    t = node.type
    if t in ("identifier", "shorthand_property_identifier_pattern"):
        bound.add(_read_text(node, source))
        return
    if t == "type_annotation":
        return  # `(h: Handler)` — Handler is a type, not a bound name
    if t == "assignment_pattern":  # `x = default` — only x is bound
        left = node.child_by_field_name("left")
        if left is not None:
            _js_collect_pattern_idents(left, source, bound)
        return
    if t == "pair_pattern":  # `{ a: localName }` — localName is bound
        val = node.child_by_field_name("value")
        if val is not None:
            _js_collect_pattern_idents(val, source, bound)
        return
    for c in node.children:
        if c.is_named:
            _js_collect_pattern_idents(c, source, bound)


def _js_local_bound_names(func_node, source: bytes) -> set[str]:
    """Names bound locally inside a JS/TS function, into the FUNCTION-WIDE
    scope: parameters plus `var` declarator targets. Mirrors
    `_python_local_bound_names`: an argument that is a parameter or local
    binding names a local value, not a same-named module function, so it
    must not manufacture an indirect_call edge. Nested function and class
    scopes are not descended into.

    `let`/`const` declarator targets and `for`/`for-in`/`for-of` loop
    bindings are NOT collected here (#2822): unlike `var`, which is
    function-scoped (hoisted) regardless of how deeply it is nested inside
    an if/try/bare-`{}` block or a loop, `let`/`const` (and a `for`/`for-in`
    loop's own binding, whatever keyword it uses) are scoped to exactly the
    block or loop they are declared in. Collecting them into this
    function-wide set suppressed a genuine reference to a same-named module
    callable anywhere else in the function, even far outside the block that
    actually owns the binding. `walk_calls` in this module folds each of
    those into `extra_locals` for exactly its own block/loop subtree
    instead, the same mechanism already used for `catch (e)` bindings.
    """
    bound: set[str] = set()
    params = func_node.child_by_field_name("parameters")
    if params is not None:
        _js_collect_pattern_idents(params, source, bound)
    # An arrow with ONE unparenthesised parameter exposes it as `parameter`
    # (singular) — there is no `parameters` list node — so `x => f(x)` bound
    # nothing at all and `x` read as a by-name reference to any same-named
    # callable in the corpus. Same singular/plural trap as `catch_clause`.
    solo = func_node.child_by_field_name("parameter")
    if solo is not None:
        _js_collect_pattern_idents(solo, source, bound)

    def walk(n) -> None:
        for c in n.children:
            if c.type in _JS_SCOPE_BOUNDARY:
                continue  # inner scope — its bindings are not this function's locals
            if c.type == "variable_declarator" and n.type == "variable_declaration":
                # n.type distinguishes `var` (variable_declaration) from
                # `let`/`const` (lexical_declaration) — only var belongs in
                # the function-wide set, see the docstring above (#2822).
                name = c.child_by_field_name("name")
                if name is not None:
                    _js_collect_pattern_idents(name, source, bound)
            elif c.type == "for_in_statement" and any(gc.type == "var" for gc in c.children):
                # `for (var entry of xs)`: var is still function-scoped/hoisted
                # here too, unlike the let/const form (#2822) -- the loop
                # binding is the `left` pattern, NOT wrapped in a
                # variable_declarator, so the branch above misses it.
                left = c.child_by_field_name("left")
                if left is not None:
                    _js_collect_pattern_idents(left, source, bound)
            walk(c)

    body = func_node.child_by_field_name("body")
    if body is not None:
        walk(body)
    return bound


def _js_direct_lexical_names(node, source: bytes, *, ignore_require: bool = True) -> frozenset[str]:
    """Names bound by `let`/`const` declarators that are DIRECT children of
    node (not nested inside a further block, loop, function, or class).

    Used to scope a lexical binding to exactly the block or `for` loop it is
    declared in (#2822), rather than the whole enclosing function: `node` is
    a `statement_block` or a C-style `for_statement`, both of which have any
    `lexical_declaration` they directly own as a plain child.
    """
    names: set[str] = set()
    for child in node.children:
        if child.type != "lexical_declaration":
            continue
        for declarator in child.children:
            if declarator.type == "variable_declarator":
                val = declarator.child_by_field_name("value")
                if ignore_require and val is not None and val.type == "call_expression":
                    fn = val.child_by_field_name("function")
                    if fn is not None and fn.type == "identifier" and _read_text(fn, source) == "require":
                        continue
                name = declarator.child_by_field_name("name")
                if name is not None:
                    _js_collect_pattern_idents(name, source, names)
    return frozenset(names)


def _js_enclosing_bound_names(node, source: bytes) -> set[str]:
    """Names bound by every scope that ENCLOSES ``node``, up to (not including)
    the program: each enclosing function's params and `var`s, plus the
    `let`/`const`, loop and `catch` bindings of each enclosing block.

    A closure body that is tracked on its own (so `walk_calls` starts at that
    body, not at the enclosing function's) never sees the bindings the
    #2241/#2822 folds would have carried down to it. Without them a name
    captured from an enclosing function (`function (item) { confirm({ action:
    function () { del(item) } }) }`) reads as a free reference and resolves to
    any same-named callable in the corpus (#5217). Mirrors exactly what
    `walk_calls` folds into `extra_locals` on its way down.
    """
    bound: set[str] = set()
    anc = node.parent
    while anc is not None and anc.type != "program":
        t = anc.type
        if t in _JS_SCOPE_BOUNDARY and t not in ("class_declaration", "class"):
            bound |= _js_local_bound_names(anc, source)
        elif t in ("statement_block", "for_statement"):
            bound |= _js_direct_lexical_names(anc, source)
        elif t == "for_in_statement":
            left = anc.child_by_field_name("left")
            if left is not None:
                _js_collect_pattern_idents(left, source, bound)
        elif t == "catch_clause":
            param = anc.child_by_field_name("parameter")
            if param is not None:
                _js_collect_pattern_idents(param, source, bound)
        anc = anc.parent
    return bound


def _js_receiver_binding_scope(node, name: str, source: bytes, bindings_by_scope: dict,
                               *, for_property_alias: bool = False):
    """Find the nearest scope binding the receiver, including across closures."""
    scope = node.parent
    while scope is not None:
        # Case labels have one shared lexical scope. Do not read through it
        # when resolving a property alias; this index does not model its bindings.
        if for_property_alias and scope.type == "switch_body":
            return scope
        bindings = bindings_by_scope.get(scope)
        if bindings is None:
            bound: set[str] = set()
            if scope.type in _JS_SCOPE_BOUNDARY:
                bound.update(_js_local_bound_names(scope, source))
                if scope.type not in ("method_definition", "arrow_function"):
                    own_name = scope.child_by_field_name("name")
                    if own_name is not None:
                        bound.add(_read_text(own_name, source))
            if scope.type in ("program", "statement_block", "for_statement"):
                bound.update(_js_direct_lexical_names(scope, source, ignore_require=not for_property_alias))
                for child in scope.named_children:
                    if child.type in (
                        "function_declaration", "generator_function_declaration",
                        "class_declaration", "abstract_class_declaration",
                    ):
                        declared_name = child.child_by_field_name("name")
                        if declared_name is not None:
                            bound.add(_read_text(declared_name, source))
            if scope.type in ("catch_clause", "for_in_statement"):
                field = "parameter" if scope.type == "catch_clause" else "left"
                pattern = scope.child_by_field_name(field)
                if pattern is not None:
                    _js_collect_pattern_idents(pattern, source, bound)
            bindings = frozenset(bound)
            bindings_by_scope[scope] = bindings
        if name in bindings:
            return scope
        scope = scope.parent
    return None


def _js_module_bound_names(root, source: bytes) -> set[str]:
    """Module-scope names rebound to NON-function data (`const X = {...}`, `let y = 5`).

    The JS/TS module-scope shadow set. Unlike the per-function set, a declarator
    whose value is itself a function (`const cb = () => {}`) is EXCLUDED: that name
    IS a callable we want dispatch tables to resolve to, not a data shadow.
    """
    bound: set[str] = set()

    def walk(n) -> None:
        for c in n.children:
            if c.type in _JS_SCOPE_BOUNDARY:
                continue
            if c.type == "variable_declarator":
                value = c.child_by_field_name("value")
                if value is None or value.type not in _JS_FUNCTION_VALUE_TYPES:
                    name = c.child_by_field_name("name")
                    if name is not None:
                        _js_collect_pattern_idents(name, source, bound)
            walk(c)

    walk(root)
    return bound


def _js_import_binds_external(raw: str, str_path: str) -> bool:
    """True when a JS/TS import specifier names a module outside the scanned corpus.

    Reuses `_resolve_js_import_target`, so this is graphify's own verdict rather
    than a second opinion: a specifier it cannot resolve is an external package
    (the `ref`-namespaced branch). The extra `node_modules` test covers the case
    where resolution *succeeds* but lands in a dependency tree — a `tsconfig`
    `paths` entry mapping a package to its own installed copy
    (`"lucide-react": ["./node_modules/lucide-react"]`) is common, and
    `node_modules` is pruned from every scan, so the target is never a node.
    """
    resolved = _resolve_js_import_target(raw, str_path)
    if resolved is None:
        return False  # empty specifier — binds nothing
    _target_nid, resolved_path = resolved
    if resolved_path is None:
        return True  # unresolved after relative / alias / workspace lookup
    return "node_modules" in resolved_path.parts


def _js_external_import_names(root, source: bytes, str_path: str) -> set[str]:
    """Names an `import` binds to a module OUTSIDE the corpus.

    An imported name is a module-scoped binding: within this file it denotes the
    imported symbol and nothing else. Neither shadow set collects it —
    `_js_local_bound_names` reads parameters and `variable_declarator`s and
    `_js_module_bound_names` only the latter — so the name reaches
    `_emit_indirect_ref` as an unresolved by-name reference, gets resolved against
    the corpus-wide label index, and fabricates an `indirect_call` (INFERRED, 0.8)
    to any unique same-named callable elsewhere in the corpus. That is the symptom
    already fixed for `catch` bindings, single-parameter arrows and untracked
    closures; an import binding is the same class of shadow, and a UI kit makes it
    land constantly because icon names (`Palette`, `Search`, `Filter`) collide with
    ordinary component names.

    Only imports the corpus cannot contain are collected. A relative specifier
    resolves to a real file and that edge is the graph's whole point, so those
    names stay resolvable.
    """
    bound: set[str] = set()

    def _clause_names(clause) -> None:
        for c in clause.children:
            if c.type == "identifier":            # import Default from "pkg"
                bound.add(_read_text(c, source))
            elif c.type == "namespace_import":    # import * as NS from "pkg"
                for ident in c.children:
                    if ident.type == "identifier":
                        bound.add(_read_text(ident, source))
            elif c.type == "named_imports":       # import { A, B as C } from "pkg"
                for spec in c.children:
                    if spec.type != "import_specifier":
                        continue
                    idents = [g for g in spec.children if g.type == "identifier"]
                    # `B as C` exposes both names; only the LAST one is bound here.
                    if idents:
                        bound.add(_read_text(idents[-1], source))

    def walk(n) -> None:
        for c in n.children:
            if c.type == "import_statement":
                src_node = c.child_by_field_name("source")
                if src_node is not None:
                    raw = _read_text(src_node, source).strip("\"'`")
                    if _js_import_binds_external(raw, str_path):
                        for child in c.children:
                            if child.type == "import_clause":
                                _clause_names(child)
                continue
            walk(c)

    walk(root)
    return bound


def _js_dispatch_value_idents(coll_node):
    """Yield identifier value-nodes of a JS/TS object/array literal that are
    function-reference candidates: object property VALUES and shorthand properties
    (`{ handler }`), and array elements. Keys and inline methods are not references."""
    if coll_node.type == "object":
        for c in coll_node.children:
            if c.type == "pair":
                val = c.child_by_field_name("value")
                if val is not None and val.type == "identifier":
                    yield val
            elif c.type == "shorthand_property_identifier":
                yield c
    else:  # array
        for el in coll_node.children:
            if el.type == "identifier":
                yield el


def _find_body(node, config: LanguageConfig):
    """Find the body node using config.body_field, falling back to child types."""
    b = node.child_by_field_name(config.body_field)
    if b:
        return b
    for child in node.children:
        if child.type in config.body_fallback_child_types:
            return child
    return None


def _ts_object_literal_type(value, source: bytes):
    """Find a direct object literal or one wrapped in unqualified Readonly."""
    if value is None or value.type != "generic_type":
        return value if value is not None and value.type == "object_type" else None
    name = value.child_by_field_name("name")
    arguments = value.child_by_field_name("type_arguments")
    if (name is None or name.type != "type_identifier"
            or _read_text(name, source) != "Readonly" or arguments is None):
        return None
    types = [child for child in arguments.named_children if not child.is_extra]
    return types[0] if len(types) == 1 and types[0].type == "object_type" else None


_TS_LEXICAL_SCOPES = {"program", "statement_block", "switch_body"}

_TS_NAMESPACE_TYPES = {"internal_module", "module"}

_TsNamespaceScope = tuple["Node", tuple[str, ...]]


def _ts_enclosing_scope(node: Node) -> Node | None:
    scope = node.parent
    while scope is not None and scope.type not in _TS_LEXICAL_SCOPES:
        scope = scope.parent
    return scope


def _ts_namespace_exports(node: Node, body: Node, declaration_file: bool) -> bool:
    parent = node.parent
    if parent is not None and parent.type == "ambient_declaration":
        parent = parent.parent
    if parent is not None and parent.type == "export_statement":
        return True
    if node.type.startswith("import_"):
        return False

    # Ambient namespaces export their members implicitly unless the body
    # contains an export declaration such as `export {}` or `export = name`.
    context: Node | None = body
    while not declaration_file and context is not None:
        if context.type == "ambient_declaration":
            break
        context = context.parent
    if context is None:
        return False
    return not any(child.type == "export_statement" and
                   child.child_by_field_name("declaration") is None
                   for child in body.named_children)


def _ts_namespace_scope(
    body: Node, source: bytes, declaration_file: bool,
) -> _TsNamespaceScope | None:
    """Identify namespace bodies that share exported members within this file."""
    namespace = body.parent
    if namespace is None or namespace.type not in _TS_NAMESPACE_TYPES:
        return None
    name = namespace.child_by_field_name("name")
    if name is None:
        name = next((child for child in namespace.named_children
                     if child.type in {"identifier", "nested_identifier", "string"}), None)
    scope = _ts_enclosing_scope(namespace)
    if name is None or scope is None:
        return None
    if name.type == "string":
        parts = (f'"{_read_text(name, source)[1:-1]}"',)
    else:
        parts = tuple(
            _read_text(part, source) for part in _walk_js_tree(name)
            if part is not None and part.type in {"identifier", "property_identifier"}
        )
    if _ts_namespace_exports(namespace, scope, declaration_file):
        enclosing = _ts_namespace_scope(scope, source, declaration_file)
        if enclosing is not None:
            return enclosing[0], (*enclosing[1], *parts)
    return scope, parts


def _ts_readonly_binding_scopes(
    root: Node, source: bytes, config: LanguageConfig, declaration_file: bool,
) -> tuple[set[Node], set[_TsNamespaceScope]]:
    """Index local type bindings named Readonly and namespace exports of that name."""
    scopes: set[Node] = set()
    exports: set[_TsNamespaceScope] = set()
    for node in _walk_js_tree(root):
        if node is None:
            continue
        if node.type in config.class_types or node.type == "type_parameter":
            name = node.child_by_field_name("name")
        elif node.type == "import_specifier":
            name = node.child_by_field_name("alias") or node.child_by_field_name("name")
        elif node.type in ("import_clause", "namespace_import", "import_require_clause", "import_alias"):
            name = next((child for child in node.named_children if child.type == "identifier"), None)
        else:
            continue
        parent = node.parent
        if name is None or _read_text(name, source) != "Readonly" or parent is None:
            continue
        if node.type == "type_parameter":
            scope = parent.parent
        else:
            scope = _ts_enclosing_scope(node)
        if scope is None:
            continue
        scopes.add(scope)
        if node.type != "type_parameter" and _ts_namespace_exports(node, scope, declaration_file):
            namespace = _ts_namespace_scope(scope, source, declaration_file)
            if namespace is not None:
                exports.add(namespace)
    return scopes, exports


def _ts_has_readonly_binding(
    alias: Node, source: bytes, declaration_file: bool,
    scopes: set[Node], exports: set[_TsNamespaceScope],
) -> bool:
    scope: Node | None = alias
    while scope is not None:
        if scope in scopes:
            return True
        if exports and scope.type == "statement_block":
            namespace = _ts_namespace_scope(scope, source, declaration_file)
            if namespace is not None:
                owner, parts = namespace
                if any((owner, parts[:n]) in exports for n in range(1, len(parts) + 1)):
                    return True
        scope = scope.parent
    return False


def _ts_receiver_type_binding(node, name: str, source: bytes, config: LanguageConfig):
    """Find the closest same-file declaration or unaliased named import of a type."""
    scope = node.parent
    while scope is not None:
        params = scope.child_by_field_name("type_parameters")
        if params is not None and any(
            (ident := child.child_by_field_name("name")) is not None
            and _read_text(ident, source) == name
            for child in params.named_children if child.type == "type_parameter"
        ):
            return params
        if scope.type in _TS_LEXICAL_SCOPES:
            declarations = []
            for child in scope.named_children:
                if child.type == "export_statement":
                    child = child.child_by_field_name("declaration")
                if child is not None and child.type == "ambient_declaration":
                    child = next(iter(child.named_children), None)
                if child is None:
                    continue
                if (child.type in config.class_types
                        and (ident := child.child_by_field_name("name")) is not None
                        and _read_text(ident, source) == name):
                    declarations.append(child)
                if child.type == "import_statement":
                    declarations.extend(
                        spec for spec in _walk_js_tree(child)
                        if spec.type == "import_specifier"
                        and spec.child_by_field_name("alias") is None
                        and (ident := spec.child_by_field_name("name")) is not None
                        and _read_text(ident, source) == name
                    )
            if declarations:
                return declarations[0] if len(declarations) == 1 else scope
        scope = scope.parent
    return None


def _ts_property_receiver_type(block, name: str, source: bytes, bindings_by_scope: dict,
                               object_literal_type, config: LanguageConfig) -> tuple[int, str, bool] | None:
    """Read `const alias = parameter.property` from the two lexical bindings."""
    for declaration in block.named_children:
        if (declaration.type != "lexical_declaration"
                or not any(child.type == "const" for child in declaration.children)):
            continue
        alias = next((child for child in declaration.named_children
                      if child.type == "variable_declarator"
                      and (target := child.child_by_field_name("name")) is not None
                      and target.type == "identifier" and _read_text(target, source) == name), None)
        if alias is not None:
            break
    else:
        return None
    value = alias.child_by_field_name("value")
    if (alias.child_by_field_name("type") is not None or value is None
            or value.type != "member_expression"
            or value.child_by_field_name("optional_chain") is not None):
        return None
    base, prop = value.child_by_field_name("object"), value.child_by_field_name("property")
    if base is None or base.type != "identifier" or prop is None or prop.type != "property_identifier":
        return None

    base_name = _read_text(base, source)
    function = _js_receiver_binding_scope(base, base_name, source, bindings_by_scope, for_property_alias=True)
    if function is None or function.type not in _TS_FUNCTION_NODES:
        return None
    params = function.child_by_field_name("parameters")
    if params is None:
        return None
    param = next((item for item in params.named_children if item.type == "required_parameter"
                  and (pattern := item.child_by_field_name("pattern")) is not None
                  and pattern.type == "identifier" and _read_text(pattern, source) == base_name), None)
    annotation = param.child_by_field_name("type") if param is not None else None
    if annotation is None:
        return None
    shape = next((child for child in annotation.named_children if not child.is_extra), None)
    if shape is not None and shape.type == "type_identifier":
        binding = _ts_receiver_type_binding(shape, _read_text(shape, source), source, config)
        if (binding is None or binding.type != "type_alias_declaration"
                or binding.child_by_field_name("type_parameters") is not None):
            return None
        shape = binding.child_by_field_name("value")
    body = object_literal_type(shape)
    if body is None:
        return None

    prop_name = _read_text(prop, source)
    members = [item for item in body.named_children
               if (member_name := item.child_by_field_name("name")) is not None
               and _read_text(member_name, source) == prop_name]
    if len(members) != 1 or members[0].type != "property_signature":
        return None
    member = members[0]
    annotation = member.child_by_field_name("type")
    if annotation is None or any(child.type == "?" for child in member.children):
        return None
    declared = [child for child in annotation.named_children if not child.is_extra]
    if len(declared) != 1 or declared[0].type != "type_identifier":
        return None
    type_name = _read_text(declared[0], source)
    binding = _ts_receiver_type_binding(declared[0], type_name, source, config)
    if binding is not None:
        if binding.type == "import_specifier":
            return alias.end_byte, type_name, True
        if binding.type in config.class_types:
            scope = _ts_enclosing_scope(binding)
            if scope is not None and scope.type == "program":
                return alias.end_byte, type_name, False
    return None


def _js_import_is_type_only(node) -> bool:
    """Recognize unambiguous TypeScript type contexts around an import call."""
    while node is not None:
        if node.type in {"type_annotation", "type_alias_declaration", "type_query",
                         "interface_declaration", "constraint", "default_type"}:
            return True
        if node.type in {"statement_block", "program"}:
            break
        node = node.parent
    return False


def _dynamic_import_js(node, source: bytes, caller_nid: str, str_path: str, edges: list,
                       seen_dyn_pairs: set) -> bool:
    """Detect dynamic import() calls in JS/TS and emit imports_from edges.

    Handles patterns like:
      await import('./foo.js')
      import('./foo.js').then(...)
      const m = await import(`./foo`)

    Returns True if the node was a dynamic import (caller should skip normal call handling).
    """
    # Dynamic import is a call_expression whose function child is the keyword "import".
    # tree-sitter-typescript parses `import('...')` as call_expression with first child
    # being an "import" token (type="import").
    func_node = node.child_by_field_name("function")
    if func_node is None:
        # Fallback: check first child directly (some TS versions)
        if node.children and _read_text(node.children[0], source) == "import":
            func_node = node.children[0]
        else:
            return False
    if _read_text(func_node, source) != "import":
        return False
    if _js_import_is_type_only(node):
        return True

    # Extract the module path from the arguments
    args = node.child_by_field_name("arguments")
    if args is None:
        return True  # It's an import() but no args — skip
    for arg in args.children:
        if arg.type == "template_string":
            # Skip dynamic template literals — path can't be statically resolved
            if any(c.type == "template_substitution" for c in arg.children):
                break
            raw = _read_text(arg, source).strip("`")
        elif arg.type == "string":
            raw = _read_text(arg, source).strip("'\" ")
        else:
            continue
        if not raw:
            break
        # Resolve path using the same logic as static imports.
        resolved = _resolve_js_import_target(raw, str_path)
        if resolved is None:
            break
        tgt_nid, resolved_path = resolved
        pair = (caller_nid, tgt_nid)
        if pair not in seen_dyn_pairs:
            seen_dyn_pairs.add(pair)
            edge = {
                "source": caller_nid,
                "target": tgt_nid,
                # A deferred `import(...)` is a real dependency, so keep it as an
                # `imports_from` edge (visible in the graph) but mark it `deferred`
                # so find_import_cycles does not treat it as a static import and
                # report a phantom file cycle (#1241).
                "relation": "imports_from",
                "context": "import",
                "deferred": True,
                "confidence": "EXTRACTED",
                "source_file": str_path,
                "source_location": f"L{node.start_point[0] + 1}",
                "weight": 1.0,
            }
            # Key the target salt by the resolved target file so a same-basename
            # cross-extension sibling isn't mis-salted onto the importer (#1814).
            if resolved_path is not None:
                edge["target_file"] = str(resolved_path)
            edges.append(edge)
        break
    return True


def _csharp_receiver_type_name(type_node, source: bytes) -> str | None:
    """Resolve a C# declared type to a receiver-typable class name, or None.

    Predefined primitives (``int``/``bool``/``string``) and ``dynamic`` own no
    definition *inside this corpus*, so an instance lookup on them never binds.
    They are still returned: an extension method (``this string``) dispatches on
    exactly that type name, and dropping the name made every such call
    untypeable before it reached the extension pass (#4828). ``var``
    (``implicit_type``) still carries no name at all.
    """
    info = _read_csharp_type_name(type_node, source)
    if not info:
        return None
    name = ".".join((info[2], info[0])) if info[1] and info[2] else info[0]
    return name or None


def _csharp_loop_source(expr, source: bytes) -> tuple[str, str] | None:
    """``(field, suffix)`` for a ``foreach`` over ``f``, ``this.f``,
    ``f.Values`` or ``f.Keys``; None for anything else."""
    if expr is None:
        return None
    if expr.type == "identifier":
        return _read_text(expr, source), ""
    if expr.type != "member_access_expression":
        return None
    inner = expr.child_by_field_name("expression")
    name = expr.child_by_field_name("name")
    if inner is None or name is None or name.type != "identifier":
        return None
    member = _read_text(name, source)
    if inner.type in ("this", "this_expression"):
        return member, ""
    if member in ("Values", "Keys"):
        root = _csharp_loop_source(inner, source)
        if root is not None and root[1] == "":
            return root[0], "." + member
    return None


def _csharp_element_type_name(type_node, source: bytes) -> str | None:
    """The element type of a C# array or list type, else None (#4246).

    ``xs[i]`` on a ``T[]`` / ``List<T>`` / ``IList<T>`` / ``IReadOnlyList<T>``
    yields a ``T``. A jagged array, a nested collection or any other indexer
    names no single element class, so it stays untyped.
    """
    if type_node is None:
        return None
    if type_node.type == "array_type":
        elem = type_node.child_by_field_name("type")
    elif type_node.type == "generic_name":
        info = _read_csharp_type_name(type_node, source)
        if not info or info[0] not in ("List", "IList", "IReadOnlyList"):
            return None
        args = next(
            (c for c in type_node.children if c.type == "type_argument_list"), None
        )
        named = args.named_children if args is not None else []
        elem = named[0] if len(named) == 1 else None
    else:
        return None
    if elem is None or elem.type not in ("identifier", "qualified_name", "generic_name"):
        return None
    name = _csharp_receiver_type_name(elem, source)
    # A nested collection (`List<List<T>>`) or a type parameter (`List<T>` in
    # `class Box<T>`) names no concrete element class.
    if name in ("List", "IList", "IReadOnlyList") or name in (
        _csharp_type_parameters_in_scope(type_node, source)
    ):
        return None
    return name


def _csharp_identifier_path(node, source: bytes) -> list[str] | None:
    """``["A", "B", "C"]`` for a C# expression written ``A.B.C``, else None.

    Only a chain of plain identifiers joined by ``.`` qualifies: a call, an
    index, ``this``, a generic name or ``global::`` anywhere in it is not a
    name the type resolver can read.
    """
    parts: list[str] = []
    while node is not None and node.type == "member_access_expression":
        name = node.child_by_field_name("name")
        if name is None or name.type != "identifier":
            return None
        parts.append(_read_text(name, source))
        node = node.child_by_field_name("expression")
    if node is None or node.type != "identifier":
        return None
    parts.append(_read_text(node, source))
    parts.reverse()
    return parts


def _csharp_deferred_member(access, source: bytes) -> list | None:
    """``["member", receiver, name, []]`` for ``var x = T.P`` (#5376).

    The variable's type is the declared type of the property or field ``P`` on
    ``T``, which may be declared in another file, so the cross-file pass
    resolves it. Only a plain ``identifier.identifier`` access qualifies, or a
    qualified ``N.T.P`` whose receiver is a dotted chain of identifiers: the
    receiver is then kept dotted (``"N.T"``) for the call site to resolve as a
    type path.
    """
    inner = access.child_by_field_name("expression")
    name = access.child_by_field_name("name")
    if name is None or name.type != "identifier":
        return None
    path = _csharp_identifier_path(inner, source)
    if not path:
        return None
    return ["member", ".".join(path), _read_text(name, source), []]


def _csharp_deferred_call(invocation, source: bytes) -> list | None:
    """``[receiver, method, type args]`` for ``var x = R.M<A>(...)`` (#4266).

    The variable's type is the return type of the called method, which may be
    declared in another file, so the cross-file pass resolves it. ``receiver``
    is an identifier, ``"this"`` or ``""`` (unqualified call); each type
    argument is its class name or None. Any other call shape returns None.
    """
    fn = invocation.child_by_field_name("function")
    recv = ""
    if fn is not None and fn.type == "member_access_expression":
        inner = fn.child_by_field_name("expression")
        fn = fn.child_by_field_name("name")
        if inner is not None and inner.type in ("this", "this_expression"):
            recv = "this"
        elif inner is not None and inner.type == "identifier":
            recv = _read_text(inner, source)
        else:
            return None
    if fn is None or fn.type not in ("identifier", "generic_name"):
        return None
    args: list[str | None] = []
    if fn.type == "generic_name":
        tal = next((c for c in fn.children if c.type == "type_argument_list"), None)
        for arg in tal.named_children if tal is not None else []:
            args.append(_csharp_receiver_type_name(arg, source))
        name_node = next((c for c in fn.children if c.type == "identifier"), None)
    else:
        name_node = fn
    if name_node is None:
        return None
    return ["call", recv, _read_text(name_node, source), args]


def _csharp_method_receiver_types(
    method_node,
    source: bytes,
    field_types: dict[str, str],
) -> tuple[dict[str, list[tuple[int, int, str | list | None]]], dict[str, str | None]]:
    """Build the SCOPED receiver bindings visible to one C# method (#2299, #2472).

    The C# twin of ``_java_method_receiver_types``, but positional: instead of
    a flat name -> type map, the first element maps each name to a list of
    ``(scope_start_byte, scope_end_byte, type_name)`` bindings and the second
    is the class field/property base scope; ``_csharp_scoped_receiver_type``
    resolves a call site against them by byte offset. C# scoping is per-method,
    so a name rebound in a DIFFERENT method never affects this one (#2299) —
    and, since #2472, an untypable binding (``out var x``) in one lexical scope
    no longer wipes a same-named typed binding in a sibling or nested scope
    (a ``static`` local-function parameter, a declaration in the other branch
    of an ``if``), the regression the #2346 declaration-expression harvest
    exposed under the old method-wide poison rule.

    A receiver_type is stamped iff exactly one binding is lexically visible at
    the call site (innermost scope wins) and it is typed; an untypable or tied
    binding at the call site yields no edge (never a guess). Scope ranges are
    deliberately conservative — a pattern binding (``is T x``, ``case T x:``)
    spans its whole enclosing block, which is over-wide, but over-wide only
    ever produces ties (drop), never a wrong bind. The class-field conflict
    rule is unchanged: a local binding disagreeing with a same-named
    field/property's type drops the name entirely. Residual limitation:
    ``out var x`` itself stays untyped — resolving it from the callee's
    ``out`` parameter signature is a separate, pre-existing gap.
    """
    bindings: dict[str, list[tuple[int, int, str | list | None]]] = {}
    field_poisoned: set[str] = set()
    # `foreach (var x in field)` loops, typed once every local is bound so a
    # local or parameter shadowing the field is seen wherever it is declared.
    pending_loops: list[tuple] = []  # (loop variable, field, suffix, foreach node)

    def bind(
        name: str | None, type_name: str | list | None, scope_node,
        elem_type: str | None = None,
    ) -> None:
        if not name or scope_node is None:
            return
        # `name[]` carries the element type for `name[i].M()` (#4246); every
        # binding shadows it too, so an untyped local still hides a field's.
        for key, value in ((name, type_name), (name + "[]", elem_type)):
            if field_types.get(key) not in (None, value):
                field_poisoned.add(key)
            bindings.setdefault(key, []).append(
                (scope_node.start_byte, scope_node.end_byte, value)
            )

    def bind_parameter(param, scope_node) -> None:
        name_node = param.child_by_field_name("name")
        if name_node is not None:
            ptype = param.child_by_field_name("type")
            bind(
                _read_text(name_node, source),
                _csharp_receiver_type_name(ptype, source),
                scope_node,
                _csharp_element_type_name(ptype, source),
            )

    body = method_node.child_by_field_name("body")
    # Parameters scope to the BODY range: a parameter and an (illegal)
    # same-named top-level local share one C# declaration space, and equal
    # ranges tie at the call site — drop, never a guess.
    param_scope = body if body is not None else method_node
    params = method_node.child_by_field_name("parameters")
    if params is not None:
        for param in params.children:
            if param.type == "parameter":
                bind_parameter(param, param_scope)

    stack = (
        [(child, param_scope) for child in body.children]
        if body is not None
        else []
    )
    while stack:
        node, scope = stack.pop()
        if node.type in (
            "class_declaration",
            "struct_declaration",
            "interface_declaration",
            "record_declaration",
            "enum_declaration",
        ):
            continue
        if node.type == "lambda_expression":
            # A lambda parameter is visible exactly inside the lambda: a typed
            # one binds its type there, an untyped one (`x => ...`,
            # `(z) => ...`) binds None so calls on it inside the lambda stay
            # unstamped — without wiping a same-named outer binding (#2472).
            lam_params = node.child_by_field_name("parameters")
            if lam_params is not None:
                if lam_params.type == "implicit_parameter":
                    bind(_read_text(lam_params, source), None, node)
                else:
                    for param in lam_params.children:
                        if param.type == "parameter":
                            bind_parameter(param, node)
                        elif param.type == "implicit_parameter":
                            bind(_read_text(param, source), None, node)
        elif node.type == "local_function_statement":
            lf_params = node.child_by_field_name("parameters")
            if lf_params is not None:
                for param in lf_params.children:
                    if param.type == "parameter":
                        bind_parameter(param, node)
        elif node.type == "local_declaration_statement":
            vd = next(
                (c for c in node.children if c.type == "variable_declaration"), None
            )
            if vd is not None:
                declared = _csharp_receiver_type_name(
                    vd.child_by_field_name("type"), source
                )
                declared_elem = _csharp_element_type_name(
                    vd.child_by_field_name("type"), source
                )
                for declarator in vd.children:
                    if declarator.type != "variable_declarator":
                        continue
                    name_node = declarator.child_by_field_name("name") or next(
                        (g for g in declarator.children if g.type == "identifier"),
                        None,
                    )
                    if name_node is None:
                        continue
                    type_name = declared
                    if type_name is None:
                        # `var v = new T()` — recover T from the object-creation.
                        for g in declarator.children:
                            if g.type == "object_creation_expression":
                                type_name = _csharp_receiver_type_name(
                                    g.child_by_field_name("type"), source
                                )
                                break
                            if g.type == "invocation_expression":
                                # `var v = R.M<A>()` — typed cross-file from
                                # M's declared return type (#4266).
                                type_name = _csharp_deferred_call(g, source)
                                break
                            if g.type == "member_access_expression":
                                # `var a = T.P` — typed cross-file from P's
                                # declared type (#5376).
                                type_name = _csharp_deferred_member(g, source)
                                break
                    bind(_read_text(name_node, source), type_name, scope, declared_elem)
        elif node.type == "foreach_statement":
            # The loop variable is visible inside the loop: bound to its
            # explicit type, or for `var` to the element type of the field or
            # property it iterates (resolved after the walk, below).
            left = node.child_by_field_name("left")
            if left is not None and left.type == "identifier":
                loop_type = _csharp_receiver_type_name(
                    node.child_by_field_name("type"), source
                )
                loop_source = (
                    None if loop_type
                    else _csharp_loop_source(node.child_by_field_name("right"), source)
                )
                if loop_source is not None:
                    pending_loops.append((_read_text(left, source), *loop_source, node))
                else:
                    bind(_read_text(left, source), loop_type, node)
        elif node.type in ("declaration_expression", "declaration_pattern"):
            # #2346: inline-declared receivers. `out Sect s` is a
            # declaration_expression; `is Leaf lf`, `is not Node nd`,
            # `case Twig tw:` and a switch-arm `Stem st =>` are
            # declaration_patterns — all carry `type` + `name` fields and
            # bind the name for the enclosing block. `out var v`
            # (implicit_type) yields None from _csharp_receiver_type_name
            # and stays untypable inside that block only — no guess at its
            # own call sites, no method-wide wipe of other scopes (#2472).
            name_node = node.child_by_field_name("name")
            if name_node is not None and name_node.type == "identifier":
                bind(
                    _read_text(name_node, source),
                    _csharp_receiver_type_name(
                        node.child_by_field_name("type"), source
                    ),
                    scope,
                )
        child_scope = (
            node
            if node.type in (
                "block", "lambda_expression", "local_function_statement"
            )
            else scope
        )
        stack.extend((child, child_scope) for child in node.children)

    for name, field, suffix, loop in pending_loops:
        shadowed = any(
            start <= loop.start_byte < end for start, end, _ in bindings.get(field, [])
        )
        bind(name, None if shadowed else field_types.get(field + suffix + "{}"), loop)

    # A poisoned field stays in the base scope as None: it types nothing, but
    # the name is still declared, so it is never read as a type name.
    base: dict[str, str | None] = {
        name: None if name in field_poisoned else type_name
        for name, type_name in field_types.items()
    }
    for name in field_poisoned:
        bindings.pop(name, None)
    return bindings, base


def _ts_receiver_type_table(
    root, source: bytes, table: dict[str, str],
    field_table: "dict[str, dict[str, str]] | None" = None,
) -> None:
    """Add TS/JS receiver bindings to ``table`` (name -> TypeName), for member-call
    resolution beyond the constructor-injected `this.field` case (#1630):

      * local ``const/let/var x = new Foo()`` -> ``x: Foo`` (Pattern A);
      * a type-annotated parameter ``(svc: Svc)`` -> ``svc: Svc`` (Pattern B), so a
        call on the param — including inside a returned closure — resolves.

    File-scoped, first-binding-wins (merged into the constructor-injection table,
    which is populated first and therefore wins on a name clash). Only a bare
    ``type_identifier`` (a single class/interface name) is recorded — an array,
    union, generic, qualified, or predefined type is skipped (precision over
    recall, matching the receiver-typed resolvers for Swift/C#/C++)."""
    def _bare_type_ident(type_annotation):
        # type_annotation -> ": T"; accept only a single type_identifier child.
        idents = [c for c in type_annotation.children if c.type == "type_identifier"]
        others = [c for c in type_annotation.children
                  if c.is_named and c.type not in ("type_identifier",)]
        if len(idents) == 1 and not others:
            return _read_text(idents[0], source)
        return None

    def _optional_type_ident(type_annotation):
        # `: T | undefined` / `: T | null`: an optional field still holds a T.
        unions = [c for c in type_annotation.children if c.is_named]
        if len(unions) != 1 or unions[0].type != "union_type":
            return None
        members = [c for c in unions[0].children if c.is_named]
        idents = [c for c in members if c.type == "type_identifier"]
        empties = [c for c in members if _read_text(c, source) in ("undefined", "null")]
        if len(idents) == 1 and len(idents) + len(empties) == len(members):
            return _read_text(idents[0], source)
        return None

    def _class_name(class_body) -> str | None:
        # `class Foo { .. }` -> "Foo"; an unnamed class expression -> None
        owner = class_body.parent if class_body is not None and class_body.type == "class_body" else None
        name = owner.child_by_field_name("name") if owner is not None else None
        return _read_text(name, source) if name is not None else None

    def _new_type(new_expr) -> str | None:
        ctor = new_expr.child_by_field_name("constructor")
        return _read_text(ctor, source) if ctor is not None and ctor.type in ("identifier", "type_identifier") else None

    constructor_assigned: dict[str, dict[str, set[str]]] = {}
    method_assigned: dict[str, dict[str, set[str]]] = {}
    stack = [root]
    while stack:
        n = stack.pop()
        t = n.type
        if t == "variable_declarator":
            name_n = n.child_by_field_name("name")
            value = n.child_by_field_name("value")
            if (name_n is not None and name_n.type == "identifier"
                    and value is not None and value.type == "new_expression"):
                ctor = value.child_by_field_name("constructor")
                if ctor is not None and ctor.type in ("identifier", "type_identifier"):
                    name = _read_text(name_n, source)
                    tname = _read_text(ctor, source)
                    if name and tname and name not in table:
                        table[name] = tname
        elif t == "required_parameter" or t == "optional_parameter":
            pat = n.child_by_field_name("pattern")
            ann = n.child_by_field_name("type")
            if pat is not None and pat.type == "identifier" and ann is not None:
                tname = _bare_type_ident(ann)
                name = _read_text(pat, source)
                if name and tname and name not in table:
                    table[name] = tname
        elif t in ("public_field_definition", "field_definition") and field_table is not None:
            # A class field (`protected repo: Repo`, `#root: Node = new Node()`,
            # `private logger = new Logger()`) is what `this.repo.m()` reads, the
            # same as a constructor parameter property. It is recorded under its
            # own class only, so two classes in one file with a same-named field
            # of different types never borrow each other's type. Static fields are
            # kept apart: only a static method reads them as `this.field`.
            name_n = n.child_by_field_name("name") or n.child_by_field_name("property")
            owner_name = _class_name(n.parent)
            if owner_name is not None and any(c.type == "static" for c in n.children):
                owner_name += _TS_STATIC_SUFFIX
            if (name_n is not None
                    and name_n.type in ("property_identifier", "private_property_identifier")):
                ann = n.child_by_field_name("type")
                value = n.child_by_field_name("value")
                tname = None
                if ann is not None:
                    tname = _bare_type_ident(ann) or _optional_type_ident(ann)
                elif value is not None and value.type == "new_expression":
                    tname = _new_type(value)
                name = _read_text(name_n, source)
                if name and tname:
                    if owner_name is not None:
                        field_table.setdefault(owner_name, {}).setdefault(name, tname)
                    elif name not in table:
                        # An unnamed class (`export default class { .. }`) has no
                        # node to key its fields by, and its methods have no class
                        # either: keep the file table they read.
                        table[name] = tname
        elif t == "method_definition" and field_table is not None:
            mname = n.child_by_field_name("name")
            owner_name = _class_name(n.parent)
            if mname is not None and owner_name is not None:
                method_name = _read_text(mname, source)
                is_constructor = method_name == "constructor"
                is_static = any(c.type == "static" for c in n.children)
                field_owner = owner_name + _TS_STATIC_SUFFIX if is_static else owner_name

                accessor = next((c.type for c in n.children if c.type in ("get", "set")), None)
                if accessor is not None:
                    # `get repo(): Repo` / `set repo(r: Repo)` read and write a
                    # `this.repo` of that type, like a field.
                    tname = None
                    if accessor == "get":
                        ret = n.child_by_field_name("return_type")
                        tname = (_bare_type_ident(ret) or _optional_type_ident(ret)) if ret is not None else None
                    else:
                        params = n.child_by_field_name("parameters")
                        first = next((p for p in params.named_children if p.type in ("required_parameter", "optional_parameter")), None) if params is not None else None
                        ann = first.child_by_field_name("type") if first is not None else None
                        tname = (_bare_type_ident(ann) or _optional_type_ident(ann)) if ann is not None else None
                    if tname:
                        field_table.setdefault(field_owner, {}).setdefault(_read_text(mname, source), tname)

                # Parameter properties are declarations and therefore outrank
                # assignments. Typed parameters also let any method infer
                # `this.field = parameter`, not just a constructor.
                params = n.child_by_field_name("parameters")
                typed: dict[str, str] = {}
                for p in params.named_children if params is not None else ():
                    if p.type not in ("required_parameter", "optional_parameter"):
                        continue
                    pat, ann = p.child_by_field_name("pattern"), p.child_by_field_name("type")
                    if pat is None or pat.type != "identifier" or ann is None:
                        continue
                    tname = _bare_type_ident(ann) or _optional_type_ident(ann)
                    if not tname:
                        continue
                    pname = _read_text(pat, source)
                    typed[pname] = tname
                    if is_constructor and any(c.type in ("accessibility_modifier", "readonly") for c in p.children):
                        field_table.setdefault(owner_name, {}).setdefault(pname, tname)

                # Collect field assignments throughout the method, including nested
                # blocks and arrows (which preserve `this`). A plain nested function
                # has its own `this`, so stop at that boundary.
                body = n.child_by_field_name("body")
                pending = [body] if body is not None else []
                while pending:
                    item = pending.pop()
                    if item is not body and item.type in (
                        "method_definition", "function_declaration", "function_expression",
                        "generator_function_declaration", "generator_function",
                    ):
                        continue
                    if item.type == "assignment_expression":
                        left = item.child_by_field_name("left")
                        right = item.child_by_field_name("right")
                        if left is not None and right is not None and left.type == "member_expression":
                            obj = left.child_by_field_name("object")
                            prop = left.child_by_field_name("property")
                            if obj is not None and obj.type == "this" and prop is not None:
                                field_name = _read_text(prop, source)
                                tname = (
                                    typed.get(_read_text(right, source))
                                    if right.type == "identifier"
                                    else _new_type(right) if right.type == "new_expression"
                                    else None
                                )
                                if field_name and tname:
                                    assignments = constructor_assigned if is_constructor else method_assigned
                                    assignments.setdefault(field_owner, {}).setdefault(field_name, set()).add(tname)
                    pending.extend(item.children)
        for c in n.children:
            stack.append(c)
    if field_table is not None:
        # Declared field/accessor/parameter-property types were inserted directly
        # into field_table during the walk. Constructor assignments are next, and
        # method assignments are fallback evidence only. Any conflicting assignment
        # at a higher tier blocks inference from a lower tier.
        constructor_conflicts: set[tuple[str, str]] = set()
        for cls, fields in constructor_assigned.items():
            for name, types in fields.items():
                if len(types) == 1:
                    field_table.setdefault(cls, {}).setdefault(name, next(iter(types)))
                elif len(types) > 1:
                    constructor_conflicts.add((cls, name))
        for cls, fields in method_assigned.items():
            for name, types in fields.items():
                if (cls, name) in constructor_conflicts:
                    continue
                if len(types) == 1:
                    field_table.setdefault(cls, {}).setdefault(name, next(iter(types)))


_TS_STATIC_SUFFIX = "\x00static"


def _ts_attach_class_fields(result: dict, field_table: dict[str, dict[str, str]], str_path: str) -> None:
    """Put each class's field types on its node as `_ts_fields`.

    Node ids are casefolded, so `class UsecaseVisitor` and `const usecaseVisitor`
    in one file are one node, labeled after either name; classes are matched the
    same way, and two classes folding together keep only the fields they type
    alike."""
    def _fold(label: str) -> str:
        return "".join(c for c in str(label) if c.isascii() and c.isalnum()).lower()

    by_key: dict[tuple[str, bool], dict[str, str]] = {}
    for cls, fields in field_table.items():
        static = cls.endswith(_TS_STATIC_SUFFIX)
        merged = by_key.setdefault((_fold(cls.removesuffix(_TS_STATIC_SUFFIX)), static), {})
        for name, tname in fields.items():
            merged[name] = tname if merged.get(name, tname) == tname else ""
    if not by_key:
        return
    for node in result.get("nodes", []):
        if node.get("source_file") != str_path:
            continue
        for static, attr in ((False, "_ts_fields"), (True, "_ts_static_fields")):
            fields = by_key.get((_fold(node.get("label", "")), static))
            kept = {k: v for k, v in sorted((fields or {}).items()) if v}
            if kept:
                node[attr] = kept


def _ts_in_static_method(node) -> bool:
    """Whether ``node`` runs in a `static` method, where `this` is the class.
    Arrow functions keep the enclosing `this`; other functions end the search."""
    while node is not None:
        if node.type == "method_definition":
            return any(c.type == "static" for c in node.children)
        if node.type in _TS_FUNCTION_NODES and node.type != "arrow_function":
            return False
        node = node.parent
    return False


_TS_FUNCTION_NODES = frozenset({
    "arrow_function", "method_definition", "function_declaration", "function_expression",
    "generator_function_declaration", "generator_function",
})


def _ts_field_destructured_from_this(ident, name: str, source: bytes) -> str | None:
    """The `this` field that ``name`` was destructured from, or None.

    `const { creator } = this` and `const { creator: c } = this` in the function
    around the call (or around an arrow function holding it, since an arrow keeps
    the outer `this`) make `creator` / `c` the `creator` field. The search stops at
    the first function that binds its own `this`, and only reads declarations of
    that function itself, not of functions nested in it."""
    node = ident.parent
    while node is not None:
        if node.type in _TS_FUNCTION_NODES:
            body = node.child_by_field_name("body")
            stack = [body] if body is not None else []
            while stack:
                n = stack.pop()
                if n.type == "variable_declarator":
                    pattern, value = n.child_by_field_name("name"), n.child_by_field_name("value")
                    if (pattern is not None and pattern.type == "object_pattern"
                            and value is not None and value.type == "this"):
                        for p in pattern.named_children:
                            if p.type == "shorthand_property_identifier_pattern" and _read_text(p, source) == name:
                                return name
                            if p.type == "pair_pattern":
                                key, val = p.child_by_field_name("key"), p.child_by_field_name("value")
                                if (key is not None and val is not None and val.type == "identifier"
                                        and _read_text(val, source) == name):
                                    return _read_text(key, source)
                stack.extend(c for c in n.children if c.type not in _TS_FUNCTION_NODES)
            if node.type != "arrow_function":
                return None
        node = node.parent
    return None


def _find_require_call(value_node):
    """Return the call_expression node if `value_node` is a `require(...)` call
    or `require(...).x` member access. Otherwise None."""
    if value_node is None:
        return None
    if value_node.type == "call_expression":
        fn = value_node.child_by_field_name("function")
        if fn is not None and fn.type == "identifier":
            return value_node
    if value_node.type == "member_expression":
        obj = value_node.child_by_field_name("object")
        return _find_require_call(obj)
    return None


def _js_value_is_require(value_node, source: bytes) -> bool:
    """True only when `value_node` is a literal `require(...)` call (or
    `require(...).x`). `_find_require_call` matches any `identifier(...)` callee,
    so the module-scope binding guard must name-check the callee; otherwise it
    also suppresses real `const x = factory()` nodes and breaks #2604/#2552
    (#4634)."""
    call = _find_require_call(value_node)
    if call is None:
        return False
    fn = call.child_by_field_name("function")
    return fn is not None and _read_text(fn, source) == "require"


def _js_require_specifier(value_node, source: bytes) -> str | None:
    """The string literal argument of a `require(...)` call, or None."""
    call = _find_require_call(value_node)
    if call is None:
        return None
    args = call.child_by_field_name("arguments")
    if args is None:
        return None
    for arg in args.children:
        if arg.type == "string":
            raw = _read_text(arg, source).strip("'\"` ")
            if raw:
                return raw
    return None


def _js_require_resolves_locally(value_node, source: bytes, str_path: str) -> bool:
    """True when a `require(...)` binding's specifier resolves to a file in the
    corpus. A require of an external package (`require('some-plugin')`) has no
    file to redirect `new X()`/`extends X` to, so suppressing its local node the
    same way as a resolvable require leaves the use with no edge at all (#4688)
    -- the caller should only suppress the node for the resolvable case."""
    raw = _js_require_specifier(value_node, source)
    if raw is None:
        return False
    resolved = _resolve_js_import_target(raw, str_path)
    # An unresolved specifier (external package) still returns a `ref:`-namespaced
    # id with no resolved path -- only a real local-file resolution has one.
    return resolved is not None and resolved[1] is not None


def _require_imports_js(node, source: bytes, importer_nid: str, stem: str, edges: list, str_path: str) -> bool:
    """Detect CommonJS require imports inside lexical_declaration / variable_declaration.

    Handles three patterns:
      const { foo, bar } = require('./mod')   → file → mod (imports_from), file → foo, file → bar
      const mod         = require('./mod')   → file → mod (imports_from)
      const x           = require('./mod').y → file → mod (imports_from), file → y

    Returns True if any require import was found.
    """
    if node.type not in ("lexical_declaration", "variable_declaration"):
        return False
    found = False
    for child in node.children:
        if child.type != "variable_declarator":
            continue
        value = child.child_by_field_name("value")
        call = _find_require_call(value)
        if call is None:
            continue
        fn = call.child_by_field_name("function")
        if fn is None or _read_text(fn, source) != "require":
            continue
        args = call.child_by_field_name("arguments")
        if args is None:
            continue
        raw = None
        for arg in args.children:
            if arg.type == "string":
                raw = _read_text(arg, source).strip("'\"` ")
                break
        if not raw:
            continue
        resolved = _resolve_js_import_target(raw, str_path)
        if resolved is None:
            continue
        tgt_nid, resolved_path = resolved
        # A relative specifier with no file behind it resolves to the attempted
        # absolute path. Minting an id from that bakes the checkout location
        # (and the OS username) into the graph, so treat it as unresolved, the
        # same as static imports do (#2457).
        if resolved_path is not None and not resolved_path.is_file():
            tgt_nid = _make_id("ref", raw)
            resolved_path = None
        line = node.start_point[0] + 1
        edge = {
            "source": importer_nid,
            "target": tgt_nid,
            "relation": "imports_from",
            "context": "import",
            "confidence": "EXTRACTED",
            "source_file": str_path,
            "source_location": f"L{line}",
            "weight": 1.0,
        }
        # Key the target salt by the resolved target file so a same-basename
        # cross-extension sibling isn't mis-salted onto the importer (#1814).
        if resolved_path is not None:
            edge["target_file"] = str(resolved_path)
        edges.append(edge)
        found = True

        # Symbol-level edges for destructured / accessor binders.
        target_stem = _file_stem(resolved_path) if resolved_path is not None else None
        name_node = child.child_by_field_name("name")
        sym_names: list[str] = []
        if name_node is not None and name_node.type == "object_pattern":
            # `const { a, b: alias } = require('./m')` — emit edges for each property key
            for prop in name_node.children:
                if prop.type == "shorthand_property_identifier_pattern":
                    sym_names.append(_read_text(prop, source))
                elif prop.type == "pair_pattern":
                    key = prop.child_by_field_name("key")
                    if key is not None:
                        sym_names.append(_read_text(key, source))
        elif value is not None and value.type == "member_expression":
            # `const x = require('./m').y` — symbol is the property accessed
            prop = value.child_by_field_name("property")
            if prop is not None:
                sym_names.append(_read_text(prop, source))
        if target_stem is not None:
            for sym in sym_names:
                edges.append({
                    "source": importer_nid,
                    "target": _make_id(target_stem, sym),
                    "relation": "imports",
                    "context": "import",
                    "confidence": "EXTRACTED",
                    "source_file": str_path,
                    "source_location": f"L{line}",
                    "weight": 1.0,
                    "_require_target_file": str(resolved_path),
                    "_require_imported_name": sym,
                })
    return found


_JS_FUNCTION_VALUE_TYPES = frozenset({"arrow_function", "function_expression", "function", "generator_function"})


def _scan_js_nested_function_declarations(
    container_node, parent_nid: str, *, source: bytes, config,
    add_node, add_edge, callable_def_nids: set | None,
    local_bound_names: dict | None, function_bodies: list,
    scope_parents: dict[str, str] | None = None,
    lexical_nids_by_scope: dict[str, dict[str, str]] | None = None,
) -> None:
    """Emit a node + `contains` edge for every named `function`/generator
    declaration lexically nested inside *container_node*, scoped under
    *parent_nid*, and track its body so calls made from inside it resolve
    instead of dangling (#2653).

    Recurses through non-function children AND through the bodies of nested
    arrow / function expressions, so a `function` declared inside an arrow
    callback (`useEffect(() => { function h(){} })`) or inside an arrow-defined
    component (`const Panel = () => { function handleClick(){} }`, the React
    idiom that motivated #2653) is captured too. Anonymous closures themselves
    are not noded — they are attributed to the nearest enclosing named scope,
    which is *parent_nid*.
    """
    if container_node is None:
        return
    for child in container_node.children:
        if child.type in ("function_declaration", "generator_function_declaration"):
            name_node = child.child_by_field_name(config.name_field)
            if name_node is None:
                for c in child.children:
                    if c.type in config.name_fallback_child_types:
                        name_node = c
                        break
            func_name = _read_text(name_node, source) if name_node else None
            # A name that normalizes to nothing (e.g. minified `$`) would collapse
            # the nested id onto parent_nid and leak the scan path (#1899); skip it.
            if func_name and normalize_id(func_name):
                line = child.start_point[0] + 1
                nested_nid = _make_id(parent_nid, func_name)
                add_node(nested_nid, f"{func_name}()", line)
                add_edge(parent_nid, nested_nid, "contains", line)
                # Record the nesting so a call resolves to the nearest `inner`
                # in scope, not to whichever same-named function the file-wide
                # name map saw last (the Python #3405 scheme).
                if scope_parents is not None:
                    scope_parents[nested_nid] = parent_nid
                if lexical_nids_by_scope is not None:
                    lexical_nids_by_scope.setdefault(parent_nid, {})[func_name] = nested_nid
                    lexical_nids_by_scope.setdefault(nested_nid, {})[func_name] = nested_nid
                if callable_def_nids is not None:
                    callable_def_nids.add(nested_nid)
                if local_bound_names is not None:
                    local_bound_names[nested_nid] = _js_local_bound_names(child, source)
                nested_body = _find_body(child, config)
                if nested_body:
                    function_bodies.append((nested_nid, nested_body))
                    _scan_js_nested_function_declarations(
                        nested_body, nested_nid, source=source, config=config,
                        add_node=add_node, add_edge=add_edge,
                        callable_def_nids=callable_def_nids,
                        local_bound_names=local_bound_names,
                        function_bodies=function_bodies,
                        scope_parents=scope_parents,
                        lexical_nids_by_scope=lexical_nids_by_scope,
                    )
        elif child.type in _JS_FUNCTION_VALUE_TYPES:
            # An anonymous arrow/function expression is not itself a node, but a
            # `function` declared inside its body still belongs to the enclosing
            # named scope — descend into the body keeping the SAME parent_nid.
            _scan_js_nested_function_declarations(
                _find_body(child, config), parent_nid, source=source, config=config,
                add_node=add_node, add_edge=add_edge,
                callable_def_nids=callable_def_nids,
                local_bound_names=local_bound_names,
                function_bodies=function_bodies,
                scope_parents=scope_parents,
                lexical_nids_by_scope=lexical_nids_by_scope,
            )
        else:
            _scan_js_nested_function_declarations(
                child, parent_nid, source=source, config=config,
                add_node=add_node, add_edge=add_edge,
                callable_def_nids=callable_def_nids,
                local_bound_names=local_bound_names,
                function_bodies=function_bodies,
                scope_parents=scope_parents,
                lexical_nids_by_scope=lexical_nids_by_scope,
            )


def _scan_python_nested_function_declarations(
    container_node, parent_nid: str, *, source: bytes, config,
    add_node, add_edge, callable_def_nids: set | None,
    local_bound_names: dict | None, function_bodies: list,
    scope_parents: dict[str, str] | None = None,
    lexical_nids_by_scope: dict[str, dict[str, str]] | None = None,
) -> None:
    """Emit a node + `contains` edge for every function lexically nested inside
    *container_node*, scoped under *parent_nid*, track its body, and record lexical
    scope hierarchy so calls resolve to local definitions instead of falling through
    to corpus-wide resolution (#3405).

    Recurses through Python statements (including blocks, if/while/for/try/with),
    unwrapping `decorated_definition` when it wraps a `function_definition`.
    """
    if container_node is None:
        return
    for child in container_node.children:
        target = child
        if target.type == "decorated_definition":
            inner = target.child_by_field_name("definition")
            if inner is not None:
                target = inner
        if target.type == "function_definition":
            name_node = target.child_by_field_name(config.name_field)
            if name_node is None:
                for c in target.children:
                    if c.type in config.name_fallback_child_types:
                        name_node = c
                        break
            func_name = _read_text(name_node, source) if name_node else None
            if func_name and normalize_id(func_name):
                line = target.start_point[0] + 1
                nested_nid = _make_id(parent_nid, func_name)
                add_node(nested_nid, f"{func_name}()", line)
                add_edge(parent_nid, nested_nid, "contains", line)
                if callable_def_nids is not None:
                    callable_def_nids.add(nested_nid)
                if local_bound_names is not None:
                    local_bound_names[nested_nid] = _python_local_bound_names(target, source)
                if scope_parents is not None:
                    scope_parents[nested_nid] = parent_nid
                if lexical_nids_by_scope is not None:
                    lexical_nids_by_scope.setdefault(parent_nid, {})[func_name] = nested_nid
                    lexical_nids_by_scope.setdefault(nested_nid, {})[func_name] = nested_nid
                nested_body = _find_body(target, config)
                if nested_body:
                    function_bodies.append((nested_nid, nested_body))
                    _scan_python_nested_function_declarations(
                        nested_body, nested_nid, source=source, config=config,
                        add_node=add_node, add_edge=add_edge,
                        callable_def_nids=callable_def_nids,
                        local_bound_names=local_bound_names,
                        function_bodies=function_bodies,
                        scope_parents=scope_parents,
                        lexical_nids_by_scope=lexical_nids_by_scope,
                    )
        else:
            _scan_python_nested_function_declarations(
                child, parent_nid, source=source, config=config,
                add_node=add_node, add_edge=add_edge,
                callable_def_nids=callable_def_nids,
                local_bound_names=local_bound_names,
                function_bodies=function_bodies,
                scope_parents=scope_parents,
                lexical_nids_by_scope=lexical_nids_by_scope,
            )


def _js_topmost_closures(node, out: list) -> None:
    """Collect the TOPMOST closure nodes (arrow / function expressions) under
    ``node``, without descending into a found closure — its nested closures
    belong to it and are reached by the walk_calls closure descend (#1630)."""
    for c in node.children:
        if c.type in _JS_FUNCTION_VALUE_TYPES:
            out.append(c)
        else:
            _js_topmost_closures(c, out)


def _js_member_assignment_target(left, source: bytes):
    """Classify the symbol an `assignment_expression` LHS defines when its RHS
    is a function. Returns (kind, owner_name, member_name) or None.

      this.foo = fn            → ("this",      None,  "foo")
      exports.foo = fn         → ("exports",   None,  "foo")
      module.exports.foo = fn  → ("exports",   None,  "foo")
      Foo.prototype.bar = fn   → ("prototype", "Foo", "bar")

    An arbitrary identifier receiver is returned as ``("object", name, member)``.
    It is only materialized after the caller proves that the identifier is a
    direct object-literal binding in the enclosing function. Keeping that scope
    check at the caller avoids the bare-named / phantom-god-node failure mode
    that the module-level guard (#1077) prevents.
    """
    if left is None or left.type != "member_expression":
        return None
    prop = left.child_by_field_name("property")
    if prop is None:
        return None
    member_name = _read_text(prop, source)
    if not member_name:
        return None
    obj = left.child_by_field_name("object")
    if obj is None:
        return None
    if obj.type == "this":
        return ("this", None, member_name)
    if obj.type == "identifier":
        if _read_text(obj, source) == "exports":
            return ("exports", None, member_name)
        return ("object", _read_text(obj, source), member_name)
    if obj.type == "member_expression":
        # module.exports.X  or  Foo.prototype.X
        inner_obj = obj.child_by_field_name("object")
        inner_prop = obj.child_by_field_name("property")
        if inner_obj is None or inner_prop is None:
            return None
        inner_prop_name = _read_text(inner_prop, source)
        if inner_obj.type == "identifier":
            inner_obj_name = _read_text(inner_obj, source)
            if inner_obj_name == "module" and inner_prop_name == "exports":
                return ("exports", None, member_name)
            if inner_prop_name == "prototype":
                return ("prototype", inner_obj_name, member_name)
    return None


def _js_scan_member_assignments(
    body, this_owner_nid: str, source: bytes, *,
    this_as_method: bool, add_node_fn, add_edge_fn, function_bodies: list,
    closure_locals_by_body: dict | None = None,
) -> None:
    """Materialize callable members assigned in ``body`` (#1322/#3408).

    ``this.X = fn`` members attach to ``this_owner_nid`` — as ``method`` edges
    with a ``.X()`` label when the owner is a named function or class
    (``this_as_method``), and as ``contains`` edges with an ``X()`` label when
    the owner is the file node (the enclosing function is anonymous: an IIFE
    or a callback argument, e.g. an AngularJS ``.service(...)`` body).
    ``api.X = fn`` members attach to the object-literal binding declared in
    the same body, exactly as before — the scope proof that keeps the #1077
    phantom-god-node guard intact.
    """
    object_bindings: dict[str, object] = {}
    for stmt in body.children:
        if stmt.type not in ("lexical_declaration", "variable_declaration"):
            continue
        for declarator in stmt.children:
            if declarator.type != "variable_declarator":
                continue
            name = declarator.child_by_field_name("name")
            value = declarator.child_by_field_name("value")
            if name is not None and name.type == "identifier" \
                    and value is not None and value.type == "object":
                object_bindings[_read_text(name, source)] = declarator
    # A factory object gets one owner node and one `contains` edge no
    # matter how many methods hang off it. add_node dedups on id, but
    # add_edge does not, so without this guard N assigned methods would
    # emit N identical `contains` edges (the flood #1077 warns against).
    contained_owners: set[str] = set()
    for stmt in body.children:
        if stmt.type != "expression_statement":
            continue
        assign = next((c for c in stmt.children
                       if c.type == "assignment_expression"), None)
        if assign is None:
            continue
        val = assign.child_by_field_name("right")
        if val is None or val.type not in _JS_FUNCTION_VALUE_TYPES:
            continue
        tgt = _js_member_assignment_target(
            assign.child_by_field_name("left"), source)
        if tgt is None:
            continue
        as_method = True
        if tgt[0] == "this":
            owner_nid = this_owner_nid
            as_method = this_as_method
        elif tgt[0] == "object" and tgt[1] in object_bindings:
            object_name = tgt[1]
            owner_nid = _make_id(this_owner_nid, object_name)
            owner_line = object_bindings[object_name].start_point[0] + 1
            add_node_fn(owner_nid, object_name, owner_line)
            if owner_nid not in contained_owners:
                contained_owners.add(owner_nid)
                add_edge_fn(this_owner_nid, owner_nid, "contains", owner_line)
        else:
            continue
        m_name = tgt[2]
        m_line = stmt.start_point[0] + 1
        m_nid = _make_id(owner_nid, m_name)
        if as_method:
            add_node_fn(m_nid, f".{m_name}()", m_line)
            add_edge_fn(owner_nid, m_nid, "method", m_line)
        else:
            add_node_fn(m_nid, f"{m_name}()", m_line)
            add_edge_fn(owner_nid, m_nid, "contains", m_line)
        m_body = val.child_by_field_name("body")
        if m_body:
            # #5241: the member body is walked on its own, so record its params
            # and the names it captures from enclosing scopes as its locals.
            if closure_locals_by_body is not None:
                closure_locals_by_body[id(m_body)] = (
                    _js_local_bound_names(val, source)
                    | _js_enclosing_bound_names(val, source))
            function_bodies.append((m_nid, m_body))


def _js_find_exported_objects(program_node, source: bytes) -> set[str]:
    """Find names of identifiers exported from a JS module (CJS or ESM)."""
    if program_node is None or program_node.type != "program":
        return set()
    exported = set()
    for child in program_node.children:
        if child.type == "export_statement":
            for c in child.children:
                if c.type == "identifier":
                    exported.add(_read_text(c, source))
                elif c.type == "export_clause":
                    for sc in c.children:
                        if sc.type == "export_specifier":
                            name_node = sc.child_by_field_name("name")
                            if name_node:
                                exported.add(_read_text(name_node, source))
                elif c.type in ("variable_declaration", "lexical_declaration"):
                    for decl in c.children:
                        if decl.type == "variable_declarator":
                            name_node = decl.child_by_field_name("name")
                            if name_node and name_node.type == "identifier":
                                exported.add(_read_text(name_node, source))
        elif child.type in ("variable_declaration", "lexical_declaration"):
            for decl in child.children:
                if decl.type != "variable_declarator":
                    continue
                name_node = decl.child_by_field_name("name")
                val_node = decl.child_by_field_name("value")
                if name_node and name_node.type == "identifier" and val_node:
                    name_str = _read_text(name_node, source)
                    curr = val_node
                    while curr and curr.type == "assignment_expression":
                        left = curr.child_by_field_name("left")
                        if left:
                            left_str = _read_text(left, source)
                            if left_str in ("module.exports", "exports") or left_str.startswith(("module.exports.", "exports.")):
                                exported.add(name_str)
                                break
                        curr = curr.child_by_field_name("right")
                    if curr:
                        val_str = _read_text(curr, source)
                        if val_str in ("module.exports", "exports"):
                            exported.add(name_str)
        elif child.type == "expression_statement":
            assign = next((c for c in child.children if c.type == "assignment_expression"), None)
            if assign:
                left = assign.child_by_field_name("left")
                right = assign.child_by_field_name("right")
                if left:
                    left_str = _read_text(left, source)
                    if left_str in ("module.exports", "exports") or left_str.startswith(("module.exports.", "exports.")):
                        curr = right
                        while curr and curr.type == "assignment_expression":
                            l = curr.child_by_field_name("left")
                            if l and l.type == "identifier":
                                exported.add(_read_text(l, source))
                            curr = curr.child_by_field_name("right")
                        if curr and curr.type == "identifier":
                            exported.add(_read_text(curr, source))
                        elif curr and curr.type == "object":
                            for prop in curr.children:
                                if prop.type == "shorthand_property_identifier":
                                    exported.add(_read_text(prop, source))
                                elif prop.type == "pair":
                                    v = prop.child_by_field_name("value")
                                    if v and v.type == "identifier":
                                        exported.add(_read_text(v, source))
    return exported


def _js_extra_walk(node, source: bytes, file_nid: str, stem: str, str_path: str,
                   nodes: list, edges: list, seen_ids: set, function_bodies: list,
                   parent_class_nid: str | None, add_node_fn, add_edge_fn,
                   callable_def_nids: set | None = None,
                   local_bound_names: dict | None = None,
                   closure_locals_by_body: dict | None = None,
                   config=None, js_member_groups: dict | None = None,
                   scope_parents: dict | None = None,
                   lexical_nids_by_scope: dict | None = None,
                   decl_node_fn=None, decl_lookup_fn=None) -> bool:
    """Handle lexical_declaration (arrow functions, CJS requires, module-level const literals) for JS/TS. Returns True if handled."""
    def _decl(nid, name, kind, label, line):
        if decl_node_fn is not None:
            return decl_node_fn(nid, name, kind, label, line)
        add_node_fn(nid, label, line)
        return nid

    def _lookup(name):
        return decl_lookup_fn(name) if decl_lookup_fn is not None else None

    # CommonJS / prototype member assignments whose value is a function:
    #   exports.X = () => {}     → file-contained function  X()
    #   module.exports.X = fn    → file-contained function  X()
    #   Foo.prototype.bar = fn   → method bar() owned by Foo
    # (`this.X = fn` lives inside a function body, which is not recursed here;
    #  it is captured at the enclosing function — see the function branch.)
    if node.type == "expression_statement":
        # #3408: a module-level call statement whose argument (or IIFE callee)
        # is a closure — `callIt(function(){ this.X = fn })`, the AngularJS
        # `.service('name', function(){ this.X = fn })` registration shape,
        # `(function(){ this.X = fn })()` — never reaches the function branch,
        # so its `this.X` members vanished. Scan each TOPMOST closure body;
        # the members attach to the file node (the enclosing function is
        # anonymous, so there is no named owner), keeping ids file-qualified
        # (the #1077 guard's requirement).
        call_stmt = next((c for c in node.children
                          if c.type in ("call_expression", "new_expression")), None)
        if call_stmt is not None:
            _stmt_closures: list = []
            _js_topmost_closures(call_stmt, _stmt_closures)
            for closure in _stmt_closures:
                closure_body = closure.child_by_field_name("body")
                if closure_body is not None:
                    _js_scan_member_assignments(
                        closure_body, file_nid, source, this_as_method=False,
                        add_node_fn=add_node_fn, add_edge_fn=add_edge_fn,
                        function_bodies=function_bodies,
                        closure_locals_by_body=closure_locals_by_body,
                    )
                    # #3124: calls made directly inside this closure (not just
                    # `this.X = fn` member assignments) were dropped entirely,
                    # since walk_calls only ever runs on function_bodies
                    # entries and this closure has no named owner to seed one.
                    # `it("...", async () => { register(...) })` is exactly
                    # this shape: the nearest enclosing scope is anonymous, so
                    # #1740's "attribute to the enclosing function" fix never
                    # applies and nothing is emitted, not even to the file
                    # node #1740 itself named as the fallback. Attribute calls
                    # here to the file node instead, mirroring the member
                    # assignment attribution just above -- a nested member
                    # function's own body is appended with its own real id by
                    # `_js_scan_member_assignments`, so it lands in
                    # `_tracked_body_ids` and walk_calls' own boundary check
                    # skips re-descending into it from here.
                    # #4448: the walk runs under the file node, so the
                    # closure's own params/locals must ride along as this
                    # body's extra_locals (as in the #2568 branch); otherwise
                    # `forEach(function (value) { s.on(value) })` resolves the
                    # parameter `value` to any same-named function in the corpus.
                    # #5217: this branch also fires on a call statement nested
                    # inside another function, and the closure body is then
                    # walked from here rather than from the enclosing body, so
                    # the enclosing scopes' bindings must ride along too.
                    if closure_locals_by_body is not None:
                        closure_locals_by_body[id(closure_body)] = (
                            _js_local_bound_names(closure, source)
                            | _js_enclosing_bound_names(closure, source))
                    function_bodies.append((file_nid, closure_body))
        assign = next((c for c in node.children
                       if c.type == "assignment_expression"), None)
        if assign is not None:
            value = assign.child_by_field_name("right")
            if value is not None:
                target = _js_member_assignment_target(
                    assign.child_by_field_name("left"), source)
                if target is not None:
                    kind, owner_name, member_name = target
                    line = node.start_point[0] + 1
                    if value.type in _JS_FUNCTION_VALUE_TYPES:
                        handled = False
                        if kind == "exports":
                            nid = _decl(_make_id(stem, member_name), member_name,
                                        "fn", f"{member_name}()", line)
                            add_edge_fn(file_nid, nid, "contains", line)
                            handled = True
                        elif kind == "prototype":
                            owner_nid = _lookup(owner_name) or _make_id(stem, owner_name)
                            nid = _make_id(owner_nid, member_name)
                            add_node_fn(nid, f".{member_name}()", line)
                            add_edge_fn(owner_nid, nid, "method", line)
                            handled = True
                        elif kind == "object":
                            is_exported = False
                            if node.parent is not None and node.parent.type == "program":
                                exported_names = _js_find_exported_objects(node.parent, source)
                                is_exported = owner_name in exported_names
                            if is_exported:
                                owner_nid = (_lookup(owner_name)
                                             or _make_id(stem, owner_name))
                                _owner_new = owner_nid not in seen_ids
                                nid = _make_id(owner_nid, member_name)
                                if _owner_new:
                                    add_node_fn(owner_nid, owner_name, line)
                                    add_edge_fn(file_nid, owner_nid, "contains", line)
                                add_node_fn(nid, f".{member_name}()", line)
                                add_edge_fn(owner_nid, nid, "method", line)
                                handled = True
                        if handled:
                            if callable_def_nids is not None:
                                callable_def_nids.add(nid)  # CJS/prototype fn is callable
                            if local_bound_names is not None:
                                local_bound_names[nid] = _js_local_bound_names(value, source)
                            body = value.child_by_field_name("body")
                            if body:
                                function_bodies.append((nid, body))
                            return True
                    elif kind == "exports":
                        # #3035: `exports.handler = wrapper(async (req) => …)` or `module.exports.handler = wrapper(…)`
                        inner = value
                        while inner is not None and inner.type in (
                                "as_expression", "satisfies_expression"):
                            inner = (inner.named_children[0]
                                     if inner.named_children else None)
                        if inner is not None and inner.type in (
                                "call_expression", "new_expression"):
                            closures: list = []
                            _js_topmost_closures(inner, closures)
                            if closures:
                                nid = _decl(_make_id(stem, member_name), member_name,
                                            "fn", f"{member_name}()", line)
                                add_edge_fn(file_nid, nid, "contains", line)
                                if callable_def_nids is not None:
                                    callable_def_nids.add(nid)  # exported HOF is callable
                                for closure in closures:
                                    body = closure.child_by_field_name("body")
                                    if body:
                                        if closure_locals_by_body is not None:
                                            closure_locals_by_body[id(body)] = (
                                                _js_local_bound_names(closure, source))
                                        function_bodies.append((nid, body))
                                return True

    # Class fields whose value is a function:
    #   class C { handler = () => {} }   → method handler() owned by C
    # Reaches here with parent_class_nid set because class bodies are recursed
    # with the class nid as parent.
    if parent_class_nid and node.type in ("field_definition", "public_field_definition"):
        prop = node.child_by_field_name("property") or node.child_by_field_name("name")
        value = node.child_by_field_name("value")
        if (prop is not None and value is not None
                and value.type in _JS_FUNCTION_VALUE_TYPES):
            field_name = _read_text(prop, source)
            if field_name:
                line = node.start_point[0] + 1
                nid = _js_member_nid(parent_class_nid, node, field_name, source,
                                     js_member_groups if js_member_groups is not None else {})
                add_node_fn(nid, f".{field_name}()", line)
                add_edge_fn(parent_class_nid, nid, "method", line)
                if callable_def_nids is not None:
                    callable_def_nids.add(nid)  # arrow class-field is callable
                if local_bound_names is not None:
                    local_bound_names[nid] = _js_local_bound_names(value, source)
                body = value.child_by_field_name("body")
                if body:
                    function_bodies.append((nid, body))
                return True

    if node.type in ("lexical_declaration", "variable_declaration"):
        # CJS require imports — emit edges, do not block other lexical_declaration handling
        require_found = _require_imports_js(node, source, file_nid, stem, edges, str_path)

        # Scope guard (#1077): only emit nodes for module-level declarations.
        # Without this, `const x = ...` inside an arrow callback (e.g. inside
        # `describe(() => { const set = new Set(...) })`) emits a bare-named
        # node, and the same name collides across unrelated files producing
        # phantom god-nodes. Bodies of arrow functions are walked separately
        # via function_bodies, so we never need to emit nodes for locals here.
        parent = node.parent
        is_exported = parent is not None and parent.type == "export_statement"
        is_module_level = parent is not None and (
            parent.type == "program"
            or (is_exported
                and parent.parent is not None
                and parent.parent.type == "program")
        )

        # Arrow function declarations and module-level const literals (lexical_declaration only)
        arrow_found = False
        const_found = False
        if node.type == "lexical_declaration" and is_module_level:
            for child in node.children:
                if child.type == "variable_declarator":
                    value = child.child_by_field_name("value")
                    name_node = child.child_by_field_name("name")
                    is_exported_scalar_binding = (
                        is_exported
                        and name_node is not None
                        and name_node.type == "identifier"
                        and bool(normalize_id(_read_text(name_node, source)))
                    )
                    if value and value.type in _JS_FUNCTION_VALUE_TYPES:
                        # `const f = () => {}` and `const f = function(){}`
                        if name_node:
                            func_name = _read_text(name_node, source)
                            line = child.start_point[0] + 1
                            # A name that normalizes to nothing (e.g. minified `$`)
                            # would collapse the id to the absolute file-stem and
                            # leak the scan path (#1899); skip it (no graph signal).
                            if not normalize_id(func_name):
                                continue
                            func_nid = _decl(_make_id(stem, func_name), func_name,
                                             "fn", f"{func_name}()", line)
                            add_edge_fn(file_nid, func_nid, "contains", line)
                            if callable_def_nids is not None:
                                callable_def_nids.add(func_nid)  # `const f = () =>` is callable
                            if local_bound_names is not None:
                                local_bound_names[func_nid] = _js_local_bound_names(value, source)
                            body = value.child_by_field_name("body")
                            if body:
                                function_bodies.append((func_nid, body))
                                # #2653: a `function` declared inside an arrow-defined
                                # component (`const Panel = () => { function h(){} }`)
                                # is otherwise never seen — the main walk does not
                                # recurse into arrow bodies. Scan it here so the
                                # nested declaration is noded and its calls resolve.
                                _scan_js_nested_function_declarations(
                                    body, func_nid, source=source, config=config,
                                    add_node=add_node_fn, add_edge=add_edge_fn,
                                    callable_def_nids=callable_def_nids,
                                    local_bound_names=local_bound_names,
                                    function_bodies=function_bodies,
                                    scope_parents=scope_parents,
                                    lexical_nids_by_scope=lexical_nids_by_scope,
                                )
                                # #3408: `this.X = fn` members were captured only
                                # when the enclosing function was a DECLARATION;
                                # `const F = function(){ this.X = fn }` (and the
                                # arrow form) silently dropped them.
                                _js_scan_member_assignments(
                                    body, func_nid, source, this_as_method=True,
                                    add_node_fn=add_node_fn, add_edge_fn=add_edge_fn,
                                    function_bodies=function_bodies,
                                    closure_locals_by_body=closure_locals_by_body,
                                )
                            arrow_found = True
                    elif (
                        value
                        # A `const X = require('./m')` binding is an import, not
                        # a module-scope data binding. A node for it in this file
                        # shadowed the class the required file exports, so
                        # `new X()` bound to the local node instead of the
                        # required one (#4621). `var` never produced one either.
                        # Only suppress it when the specifier actually resolves
                        # to a file in the corpus -- a require of an external
                        # package has no required class to redirect to, so
                        # suppressing it there just drops the use entirely (#4688).
                        and not (
                            _js_value_is_require(value, source)
                            and _js_require_resolves_locally(value, source, str_path)
                        )
                        and (
                            is_exported_scalar_binding
                            or value.type in (
                                "object", "array", "as_expression",
                                "satisfies_expression", "call_expression",
                                "new_expression",
                            )
                        )
                    ):
                        # Simple exported identifiers are part of the module API
                        # regardless of initializer shape. Keep other scalar noise suppressed.
                        if name_node is not None and name_node.type == "object_pattern" and is_exported:
                            # #2604 Class 2: `export const { auth, handlers } =
                            # NextAuth(config)` (NextAuth v5's own documented
                            # boilerplate; next-intl's createNavigation() is the
                            # same shape) used to fall through to the generic
                            # branch below, which reads the WHOLE pattern as one
                            # combined node -- id `..._auth_handlers`, label
                            # "{ auth, handlers }". A single-name import
                            # (`import { auth } from './auth'`) looks for a node
                            # named `auth` alone, which never exists, so the
                            # import edge dangles. Emit one node per exported
                            # name instead, all sharing this statement's line, so
                            # each import resolves to its own node the way it
                            # would if the export had been written as N separate
                            # `export const auth = ...` statements.
                            #
                            # Gated on `is_exported`: an UN-exported destructure
                            # of the same shape (`const { doWork } = require(...)`)
                            # is a LOCAL import binding, not a module export. The
                            # old combined-node label ("{ doWork }") never matched
                            # the bare-name index cross-file resolution builds, so
                            # it was silently inert; giving it a bare-name node
                            # here (id `caller_dowork`, label "doWork") would make
                            # it collide with the real `doWork` definition it is
                            # ONLY importing, turning a clean single-candidate
                            # resolution into a false "ambiguous name" and losing
                            # the real calls edge (caught by
                            # test_cross_file_call_promoted_to_extracted_with_import_evidence).
                            line = child.start_point[0] + 1
                            for prop in name_node.named_children:
                                if prop.type == "shorthand_property_identifier_pattern":
                                    export_name = _read_text(prop, source)
                                elif prop.type == "pair_pattern":
                                    # `handlers: h` exports as `handlers` (the
                                    # key) -- `import { handlers }` binds by the
                                    # property name, never by the local alias.
                                    key_node = prop.child_by_field_name("key")
                                    export_name = _read_text(key_node, source) if key_node else None
                                else:
                                    # `...rest` and default-valued patterns
                                    # (`{ auth = fallback }`) don't correspond to
                                    # one discrete exported name; skip rather
                                    # than guess.
                                    export_name = None
                                if not export_name or not normalize_id(export_name):
                                    continue
                                prop_nid = _decl(_make_id(stem, export_name),
                                                 export_name, "var", export_name, line)
                                add_edge_fn(file_nid, prop_nid, "contains", line)
                            const_found = True
                        elif name_node:
                            const_name = _read_text(name_node, source)
                            line = child.start_point[0] + 1
                            const_nid = _decl(_make_id(stem, const_name), const_name,
                                              "var", const_name, line)
                            add_edge_fn(file_nid, const_nid, "contains", line)
                            const_found = True
                            # #2552: `const handler = wrapper(async (req) => …)`
                            # created the const node above but, unlike the arrow
                            # branch, never tracked the callback's body — so
                            # walk_calls never descended into it and its calls
                            # were dropped. Track each TOPMOST closure in the
                            # initializer under the const's nid; nested closures
                            # are reached by the #1630 closure descend with the
                            # same caller, so appending them too would
                            # double-walk. `_tracked_body_ids` picks these up,
                            # so the descend skips them (no double-count).
                            inner = value
                            while inner is not None and inner.type in (
                                    "as_expression", "satisfies_expression"):
                                inner = (inner.named_children[0]
                                         if inner.named_children else None)
                            if inner is not None and inner.type in (
                                    "call_expression", "new_expression"):
                                closures: list = []
                                _js_topmost_closures(inner, closures)
                                for closure in closures:
                                    # #2568: keep each sibling closure's
                                    # params/locals scoped to its OWN body
                                    # (keyed by id(body), fed to walk_calls as
                                    # extra_locals) instead of unioning them
                                    # under const_nid — the union let closure
                                    # A's param suppress a real indirect_call
                                    # to the same name in sibling closure B.
                                    body = closure.child_by_field_name("body")
                                    if body:
                                        if closure_locals_by_body is not None:
                                            closure_locals_by_body[id(body)] = (
                                                _js_local_bound_names(closure, source))
                                        function_bodies.append((const_nid, body))
        if arrow_found:
            return True
        if const_found:
            return True
        if require_found:
            return True
    return False


def _ts_extra_walk(node, source: bytes, file_nid: str, stem: str, str_path: str,
                   nodes: list, edges: list, seen_ids: set, function_bodies: list,
                   parent_class_nid: str | None, add_node_fn, add_edge_fn,
                   walk_fn, decl_node_fn=None, namespace_stack: list[str] | None = None) -> bool:
    """Emit enum member nodes, and a container node for a TS `namespace`/`module`.

    `namespace Foo {}` parses as `internal_module` (with `name`/`body` fields);
    `module Bar {}` and ambient `declare module "pkg" {}` parse as a named
    `module` node that exposes no fields, so its name and body are found
    positionally. Without this the container was never a node — its members were
    still reached by the default recurse but lost their namespace context. The
    members stay file-contained (parity with C#'s `_csharp_extra_walk`); the
    namespace becomes a sibling marker node so it is queryable. Returns True if
    handled.

    The guard requires `is_named` because the anonymous `module` keyword token
    shares the `module` type string and would otherwise match here.
    """
    def _decl(nid, name, kind, label, line):
        if decl_node_fn is not None:
            return decl_node_fn(nid, name, kind, label, line)
        add_node_fn(nid, label, line)
        return nid

    if (parent_class_nid
            and node.parent is not None
            and node.parent.type == "enum_body"
            and node.type in ("property_identifier", "enum_assignment")):
        # `enum_declaration` is in TS's class_types "parity with Java/C#", so the
        # enum type is a node while its members were not, leaving the type a leaf.
        # Java emits a node per `enum_constant` with a `case_of` edge (#1719),
        # Kotlin per `enum_entry` (#1738), Swift the same; this is that shape.
        #
        # Two member spellings: a bare `Red` is a `property_identifier`, while
        # `Green = 5` is an `enum_assignment` whose `name` is either a
        # `property_identifier` or, for a quoted member, a `string`. The parent
        # check is what keeps this off the `property_identifier` nodes that
        # appear all over a TS file.
        name_node = node if node.type == "property_identifier" else node.child_by_field_name("name")
        member_name = ""
        if name_node is not None:
            member_name = _read_text(name_node, source)
            if name_node.type == "string":
                # `"Odd Name" = 7`: the label is the member name, not the quoted
                # literal. Unquote the whole text the way the namespace handler
                # below does rather than reading a `string_fragment`, because an
                # escape splits the string into several fragments and the first
                # one alone truncates the name (`"A\tB"` would become `A`).
                member_name = member_name.strip("'\"`")
        if member_name:
            line = node.start_point[0] + 1
            member_nid = _make_id(parent_class_nid, member_name)
            # TS is case-sensitive while the id recipe casefolds, so `enum E {
            # Value, value }` puts two legal members on one id. The first
            # declaration keeps the node rather than a second edge on it.
            if member_nid not in seen_ids:
                add_node_fn(member_nid, member_name, line)
                add_edge_fn(parent_class_nid, member_nid, "case_of", line)
        if node.type == "enum_assignment":
            # Claiming the member must not swallow its initializer. An enum value
            # can hold a whole expression, and `A = class Inner { m() {} }.name`
            # loses Inner's method node if the walk stops here. Descend into the
            # `value` only: the `name` is already read above, and walking it
            # again would put the member through the default recurse as well.
            value_node = node.child_by_field_name("value")
            if value_node is not None:
                walk_fn(value_node, parent_class_nid)
        return True
    if node.is_named and node.type in ("internal_module", "module"):
        name_node = node.child_by_field_name("name")
        if name_node is None:
            for child in node.children:
                if child.is_named and child.type in (
                        "identifier", "nested_identifier", "string"):
                    name_node = child
                    break
        body = node.child_by_field_name("body")
        if body is None:
            for child in node.children:
                if child.type == "statement_block":
                    body = child
                    break
        if name_node is not None:
            ns_name = _read_text(name_node, source)
            if name_node.type == "string":
                ns_name = ns_name.strip("'\"`")
            if ns_name:
                line = node.start_point[0] + 1
                ns_nid = _decl(_make_id(stem, ".".join(namespace_stack or []), ns_name),
                               ns_name, "ns", ns_name, line)
                add_edge_fn(file_nid, ns_nid, "contains", line)
        if namespace_stack is not None and name_node is not None and ns_name:
            namespace_stack.append(ns_name)
            try:
                if body is not None:
                    for child in body.children:
                        walk_fn(child, parent_class_nid)
            finally:
                namespace_stack.pop()
        elif body is not None:
            for child in body.children:
                walk_fn(child, parent_class_nid)
        return True
    return False


def _first_parse_error_line(root) -> int:
    """1-based line of the first ERROR/MISSING node under ``root`` (#2551).

    Descends the first erroring child at each level (document order), so it
    lands on the earliest error region. Some recoveries set ``has_error``
    without materializing an ERROR/MISSING child (zero-width recovery); the
    deepest still-erroring node's line is reported for those.
    """
    node = root
    while True:
        if node.type == "ERROR" or node.is_missing:
            return node.start_point[0] + 1
        child = next((c for c in node.children if c.has_error), None)
        if child is None:
            return node.start_point[0] + 1
        node = child


def _first_multiline_error_line(root) -> int:
    """1-based line of the first ERROR that spans more than one line.

    The #2551 warning gate selects on a multiline region (or a total loss), so
    that region is the actionable location. Earlier single-line recoveries can
    sit far above it: in a decorator-heavy TS file, `@(Link().toMany())` errors
    on line 14 but keeps every symbol, while the multiline chain on line 33 is
    the one the reader needs (#4711).
    """
    best = None
    stack = [root]
    while stack:
        n = stack.pop()
        if n.type == "ERROR" and n.end_point[0] > n.start_point[0]:
            if best is None or n.start_byte < best.start_byte:
                best = n
        stack.extend(c for c in n.children if c.has_error)
    if best is None:
        return _first_parse_error_line(root)
    return best.start_point[0] + 1


def _has_multiline_error(root) -> bool:
    """True if any materialized ERROR node spans more than one line (a
    recovery region large enough to plausibly drop symbols, vs a tiny
    single-line recovery that extracts completely)."""
    stack = [root]
    while stack:
        n = stack.pop()
        if n.type == "ERROR" and n.end_point[0] > n.start_point[0]:
            return True
        stack.extend(c for c in n.children if c.has_error)
    return False


def _read_csharp_type_name(node, source: bytes) -> tuple[str, bool, str] | None:
    """Resolve a C# type name, whether it was qualified, and its qualifier prefix."""
    if node is None:
        return None
    if node.type in ("identifier", "predefined_type"):
        return (_read_text(node, source), False, "")
    if node.type == "qualified_name":
        prefix, _, tail = _read_text(node, source).rpartition(".")
        tail = tail.split("<", 1)[0]
        return (tail, True, prefix)
    if node.type == "generic_name":
        name_node = node.child_by_field_name("name")
        if name_node is not None:
            qualified = name_node.type == "qualified_name"
            prefix, _, tail = _read_text(name_node, source).rpartition(".")
            return (tail, qualified, prefix if qualified else "")
    for child in node.children:
        if not child.is_named:
            continue
        result = _read_csharp_type_name(child, source)
        if result:
            return result
    return None


def _python_class_ref(node, source: bytes) -> str | None:
    """The single class a Python annotation or constructor callee names, else None.

    ``Request``, ``httpx.Request``, ``"Request"``, ``Optional[Request]`` and
    ``Request | None`` all name ``Request``. A container (``list[Request]``), a
    union of two classes, or a lowercase callee (``make_client``,
    ``Client.from_url``) names no single class, so it stays untyped.
    """
    if node is None:
        return None
    kind = node.type
    if kind == "type":
        named = [c for c in node.children if c.is_named]
        return _python_class_ref(named[0], source) if len(named) == 1 else None
    if kind == "identifier":
        name = _read_text(node, source)
        return name if name[:1].isupper() else None
    if kind == "attribute":
        return _python_class_ref(node.child_by_field_name("attribute"), source)
    if kind == "string":
        name = _read_text(node, source).strip("\"'").split(".")[-1].strip()
        return name if name.isidentifier() and name[:1].isupper() else None
    if kind == "subscript":  # typing.Optional[X]
        value = node.child_by_field_name("value")
        subs = node.children_by_field_name("subscript")
        if value is not None and _read_text(value, source).split(".")[-1] == "Optional" and len(subs) == 1:
            return _python_class_ref(subs[0], source)
        return None
    if kind == "generic_type":  # Optional[X]
        named = [c for c in node.children if c.is_named]
        if (
            len(named) == 2
            and named[0].type == "identifier"
            and _read_text(named[0], source) == "Optional"
            and named[1].type == "type_parameter"
        ):
            inner = [c for c in named[1].children if c.is_named]
            return _python_class_ref(inner[0], source) if len(inner) == 1 else None
        return None
    if kind == "binary_operator":
        left, right = node.child_by_field_name("left"), node.child_by_field_name("right")
        if right is not None and right.type == "none":
            return _python_class_ref(left, source)
        if left is not None and left.type == "none":
            return _python_class_ref(right, source)
    return None


def _python_local_class_bindings(
    body_node, source: bytes, *, factory_bindings: dict[str, list[int]] | None = None,
) -> dict[str, str | None]:
    """Map ``name -> ClassName`` for the parameters and locals of one Python function.

    Typed from a class annotation on a parameter or local (``request: Request``,
    ``x: Client = ...``), a constructor call (``client = Client(...)``) or a
    context manager (``with Client(...) as client``). Same 100%-confidence
    contract as the Ruby table: the table is flow-insensitive, so a name bound
    to anything that is not one class -- an untyped parameter, a factory call, a
    loop target, a second class, tuple unpacking, a lambda parameter, a ``match``
    capture, an import -- maps to ``None`` for the whole function and is never
    resolved. Nested functions are their own caller and are not entered. Calls
    inside a lambda or a nested class body are attributed to this function, so
    every name those bind is poisoned rather than typed.
    """
    # A member-call result is not a known class in this file. Keep only its exact
    # AST call span for the corpus resolver; the same poison rules apply to it.
    bindings: dict[str, str | tuple[int, int] | None] = {}
    poison_only = False

    def bind(name: str, cls: str | tuple[int, int] | None) -> None:
        if poison_only or cls is None or bindings.get(name, cls) != cls:
            bindings[name] = None
        elif name not in bindings:
            bindings[name] = cls

    def poison(target) -> None:
        names: set[str] = set()
        _python_collect_assignment_targets(target, source, names)
        for name in names:
            bindings[name] = None

    def poison_identifiers(node) -> None:
        stack = [node]
        while stack:
            cur = stack.pop()
            if cur.type == "identifier":
                bindings[_read_text(cur, source)] = None
            stack.extend(cur.children)

    func = body_node.parent
    params = func.child_by_field_name("parameters") if func is not None and func.type == "function_definition" else None
    for name in _python_param_names(params, source):
        bindings[name] = None  # an untyped parameter: unknown, and a later assignment must not type it
    if params is not None:
        for child in params.children:
            if child.type in ("typed_parameter", "typed_default_parameter"):
                name_n = child.child_by_field_name("name") or next(
                    (c for c in child.children if c.type == "identifier"), None
                )
                if name_n is not None:
                    name = _read_text(name_n, source)
                    bindings.pop(name, None)
                    bind(name, _python_class_ref(child.child_by_field_name("type"), source))

    def visit(n) -> None:
        nonlocal poison_only
        for child in n.children:
            if child.type == "function_definition":
                # Its own caller, but `nonlocal c` inside it can rebind this function's `c`.
                stack = [child]
                while stack:
                    cur = stack.pop()
                    if cur.type == "nonlocal_statement":
                        poison_identifiers(cur)
                    stack.extend(cur.children)
                continue
            if child.type in ("lambda", "class_definition"):
                # Their own scope, but their calls are still this function's: a name
                # they bind (`lambda c: c.send()`, `class K: c = Cache()`) must not
                # keep the outer type, and must not gain one either.
                params = child.child_by_field_name("parameters")
                if child.type == "lambda" and params is not None:
                    poison_identifiers(params)
                outer, poison_only = poison_only, True
                visit(child)
                poison_only = outer
                continue
            if child.type in ("case_pattern", "import_statement", "import_from_statement"):
                poison_identifiers(child)  # `case c:` / `import c` rebind the name
                continue
            if child.type == "assignment":
                left = child.child_by_field_name("left")
                if left is not None and left.type == "identifier":
                    name = _read_text(left, source)
                    annotation = child.child_by_field_name("type")
                    right = child.child_by_field_name("right")
                    if annotation is not None:
                        bind(name, _python_class_ref(annotation, source))
                    elif right is not None and right.type == "call":
                        fn = right.child_by_field_name("function")
                        cls = _python_class_ref(fn, source)
                        if cls is None and factory_bindings is not None and fn is not None and fn.type == "attribute":
                            bind(name, (right.start_byte, right.end_byte))
                        else:
                            bind(name, cls)
                    else:
                        bindings[name] = None
                else:
                    poison(left)
            elif child.type == "augmented_assignment":
                poison(child.child_by_field_name("left"))
            elif child.type == "as_pattern":
                alias = child.child_by_field_name("alias")
                target = next((c for c in alias.children if c.type == "identifier"), None) if alias is not None else None
                value = next((c for c in child.children if c.is_named), None)
                if target is not None:
                    name = _read_text(target, source)
                    if child.parent is not None and child.parent.type == "with_item" and value is not None and value.type == "call":
                        bind(name, _python_class_ref(value.child_by_field_name("function"), source))
                    else:
                        bindings[name] = None  # `except E as e`, other patterns: not a constructor result
                elif alias is not None:
                    poison_identifiers(alias)  # `with A() as (x, y)`
            elif child.type in ("for_statement", "for_in_clause"):
                poison(child.child_by_field_name("left"))
            elif child.type == "named_expression":
                poison(child.child_by_field_name("name"))
            elif child.type in ("global_statement", "nonlocal_statement"):
                for c in child.children:
                    if c.type == "identifier":
                        bindings[_read_text(c, source)] = None
            visit(child)

    visit(body_node)
    if factory_bindings is not None:
        factory_bindings.update({name: list(value) for name, value in bindings.items()
                                 if isinstance(value, tuple)})
    return {name: value if isinstance(value, str) else None for name, value in bindings.items()}


# Thread-local cache of a built tree-sitter Parser per language module. Building
# Language(lang_fn()) and Parser(language) is non-trivial and was repeated for
# every file; a Parser is reusable across parse() calls, so one per language per
# worker suffices. Thread-local, NOT a plain global/lru_cache: Parser.parse is not
# thread-safe, and extraction can run multithreaded in one process (tests
# monkeypatch ProcessPoolExecutor to ThreadPoolExecutor; production uses separate
# worker processes, each single-threaded). Giving every thread its own Parser
# keeps reuse safe in both. Keyed by (ts_module, ts_language_fn); the value is
# (parser, None) on success or (None, error_message) so a failing grammar is not
# retried per file.
_parser_tls = threading.local()


def _get_parser(ts_module: str, ts_language_fn: str):
    cache = getattr(_parser_tls, "parsers", None)
    if cache is None:
        cache = {}
        _parser_tls.parsers = cache
    key = (ts_module, ts_language_fn)
    entry = cache.get(key)
    if entry is None:
        entry = _build_parser(ts_module, ts_language_fn)
        cache[key] = entry
    return entry


def _build_parser(ts_module: str, ts_language_fn: str):
    try:
        mod = importlib.import_module(ts_module)
        from tree_sitter import Language, Parser
        lang_fn = getattr(mod, ts_language_fn, None)
        if lang_fn is None:
            # Fallback for PHP: try "language_php" then "language"
            lang_fn = getattr(mod, "language", None)
        if lang_fn is None:
            return None, f"No language function in {ts_module}"
        language = Language(lang_fn())
        return Parser(language), None
    except ImportError:
        return None, f"{ts_module} not installed"
    except TypeError as e:
        # tree-sitter version mismatch: old Language() expects (lib_path),
        # new Language() expects (language_capsule, name). Surface a hint
        # so users see the upgrade path instead of a bare TypeError.
        return None, (
            f"tree-sitter version mismatch for {ts_module}: {e}. "
            "Try: pip install --upgrade tree-sitter tree-sitter-languages"
        )
    except Exception as e:
        return None, str(e)


def _extract_generic(
    path: Path, config: LanguageConfig, *, source_override: bytes | None = None,
    scan_root: Path | None = None,
    preserve_call_sites: bool = False,
) -> dict:
    """Generic AST extractor driven by LanguageConfig.

    ``source_override`` parses the given bytes instead of reading ``path``, while
    still keying nodes/edges off ``path``. Lets container formats (e.g. Vue SFCs)
    mask the wrapper and parse just the embedded ``<script>``.
    """
    parser, parser_error = _get_parser(config.ts_module, config.ts_language_fn)
    if parser_error is not None:
        return {"nodes": [], "edges": [], "error": parser_error}

    try:
        source = _read_source_bytes(path) if source_override is None else source_override
        # In C and C++, if the .h file does not end with a newline '\n' an error
        # is throwed even if the file is valid. In order to avoid this, a new line
        # char is added only if the original file does not end with it.
        if source and not source.endswith(b"\n"):
            source = source + b"\n"
        tree = parser.parse(source)
        root = tree.root_node
    except Exception as e:
        return {"nodes": [], "edges": [], "error": str(e)}

    stem = _file_stem(path)
    str_path = str(path)
    # GPU C++ dialects (Metal .metal, CUDA .cu/.cuh) route through the C++
    # extractor, but their address-space/execution-space/function qualifiers are
    # not C++ keywords, so tree-sitter-cpp misparses a leading `kernel` /
    # `__global__` as the declaration type. Suppress them for those extensions
    # only; they are valid identifiers in plain C++.
    dialect_type_quals: frozenset[str] = _CPP_DIALECT_TYPE_QUALIFIERS.get(
        path.suffix.lower(), frozenset()
    )
    # Names bound by an import of a module outside the corpus. Module-scoped, so it
    # is computed once per file and consulted from every scope — see
    # `_js_external_import_names`.
    js_external_imports: set[str] = (
        _js_external_import_names(root, source, str_path)
        if config.ts_module in ("tree_sitter_javascript", "tree_sitter_typescript")
        else set()
    )
    python_receiver_shadowed = (
        _python_receiver_shadow_checker(root, source)
        if config.ts_module == "tree_sitter_python" else None
    )
    python_param_shadowed = (
        _python_param_shadow_checker(source)
        if config.ts_module == "tree_sitter_python" else None
    )
    python_module_instances = (
        _python_module_instance_types(root, source)
        if config.ts_module == "tree_sitter_python" else {}
    )
    nodes: list[dict] = []
    edges: list[dict] = []
    seen_ids: set[str] = set()
    namespace_stack: list[str] = []
    # Ruby only: enclosing module/class segments, so `module Foo::Bar` (compact)
    # and `module Foo; module Bar` (nested) label the same node `Foo::Bar` and
    # `include Foo::Bar` resolves for both spellings (#2302). Kept separate from
    # namespace_stack so Ruby method ids/labels are unchanged.
    ruby_namespace: list[str] = []
    # Exact Ruby Module.nesting frames. Compact `module A::B` contributes one
    # frame, unlike nested `module A; module B`, which contributes two.
    ruby_lexical_scopes: list[str] = []
    scope_stack: list[str] = []
    function_bodies: list[tuple[str, object]] = []
    # nids of function / method / class definitions in this file. The indirect-
    # dispatch guard (Python) resolves a call-argument identifier to an edge only
    # when it names one of these callable defs — never an arbitrary same-named
    # node — so `process(config)` can't manufacture an edge to a non-callable.
    callable_def_nids: set[str] = set()
    # Subset of callable_def_nids that are CLASS defs (callable only via their
    # constructor). Classes are frequently passed as descriptive values, not for
    # invocation (`select(Model)`, exception tuples), so the cross-file indirect_call
    # guard excludes them to avoid false edges (#2137).
    callable_class_nids: set[str] = set()
    cpp_qualified_names: dict[str, str] = {}
    cpp_classes: dict[str, list] = {}
    # Python only: per-function set of locally-bound names (params + local
    # assignment / for / with-as / comprehension targets). The indirect-dispatch
    # guard skips any call-argument identifier in the enclosing function's set,
    # so a param/local that shadows a module function name yields no edge.
    local_bound_names: dict[str, set[str]] = {}
    # Python nested-function lexical scope tracking (#3405): maps child_nid -> parent_scope_nid
    scope_parents: dict[str, str] = {}
    # maps scope_nid -> {bare_func_name -> nested_func_nid}
    lexical_nids_by_scope: dict[str, dict[str, str]] = {}
    # JS/TS only (#2568): per-BODY locals for sibling closures tracked under a
    # single const nid by the #2552 branch (`const h = wrapper(cb1, cb2)`).
    # Keyed by id(body) — like receiver_types_by_body — and fed to the per-body
    # walk_calls as extra_locals, so each closure sees only its own
    # params/locals instead of a shared union that over-suppresses siblings.
    closure_locals_by_body: dict[int, set[str]] = {}
    js_receiver_bindings: dict = {}
    ts_property_receiver_bindings: dict = {}
    ts_property_receiver_types: dict[tuple[Node, str], tuple[int, str, bool] | None] = {}
    # PHP only: ordinal counter for anonymous closures, keyed by scope id
    # (parent_class_nid or stem). Stable across line-only edits (#3409).
    php_closure_counts: dict[str, int] = {}
    pending_listen_edges: list[tuple[str, str, int]] = []

    # tree-sitter-swift parses both `class Foo` and `extension Foo` as
    # `class_declaration`. Same-file pairs collapse via seen_ids, but cross-file
    # extensions don't (file stem is part of the id), so they're collected here
    # for a corpus-level merge after every file has been parsed.
    swift_extensions: list[dict] = []
    # #1356: call expressions in property/field initializers (e.g.
    # `let vm = VM()`) live outside function bodies, so the call-walk never
    # reaches them. Collect (owner_nid, call_node) here and walk them too.
    initializer_nodes: list[tuple[str, object]] = []
    # Ruby include/extend/prepend mixins collected during the node walk (#1668),
    # merged into raw_calls after the call-walk populates it (raw_calls does not
    # exist yet while walk() runs). Resolved cross-file by the Ruby resolver.
    _ruby_mixin_calls: list[dict] = []
    # Ruby method declarations share one graph shape, even though instance and
    # singleton dispatch are distinct. Persist the parser-known kind so the
    # corpus resolver can fail closed instead of guessing across that boundary.
    ruby_singleton_context_depth = 0
    ruby_method_kinds: dict[str, set[str]] = {}
    ruby_method_counts: dict[str, int] = {}
    # #1356: per-file map of local name -> declared type (properties + params),
    # threaded out as `swift_type_table` so member calls (`vm.update()`) can be
    # resolved to the receiver's real definition in _resolve_swift_member_calls.
    type_table: dict[str, str] = {}
    # #2561: pending factory bindings (`let x = Factory.make()`), name ->
    # (FactoryType, method). Label-only (no nids, so the per-file AST cache
    # stays valid); resolved corpus-side in _resolve_swift_member_calls against
    # the factory method's marked plain return type.
    swift_factory_bindings: dict[str, tuple[str, str]] = {}
    # Java receiver typing is method-scoped: current-class fields are shared,
    # while parameters and locals belong only to their declaring method.
    java_field_types: dict[str, dict[str, str]] = {}
    java_static_field_types: dict[str, dict[str, str]] = {}
    java_field_names: dict[str, set[str]] = {}
    java_return_types: dict[str, str] = {}
    java_method_scopes: dict[int, tuple[object, str]] = {}
    type_paths: dict[str, str] = {}
    java_package = ""
    java_imports: list[str] = []
    # C# receiver typing is method-scoped too (#2299): class fields/properties
    # are shared, parameters and locals belong only to their declaring method —
    # the old file-wide table let one method's untypable rebinding poison a
    # same-named, explicitly typed receiver in a different method.
    csharp_field_types: dict[str, dict[str, str]] = {}
    csharp_method_scopes: dict[int, tuple[object, str]] = {}
    # class nid -> method name -> one [return type, type-param count] per
    # overload, for typing `var v = R.M<A>()` cross-file (#4266).
    csharp_method_returns: dict[str, dict[str, list]] = {}
    # plain method nid -> {signature: node} for the overloads of one name on
    # one type, in declaration order (#4584).
    csharp_overloads: dict[str, dict[str, dict]] = {}

    csharp_interface_names: set[str] = set()
    csharp_type_groups: dict[str, set[str]] = {}
    csharp_member_groups: dict[str, set[str]] = {}
    csharp_member_ids: set[str] = set()
    # plain constructor nid -> {signature: node}, like csharp_overloads.
    csharp_ctor_overloads: dict[str, dict[str, dict]] = {}
    # plain indexer nid -> {signature: node}, like csharp_overloads.
    csharp_indexer_overloads: dict[str, dict[str, dict]] = {}

    swift_protocol_names: set[str] = set()
    swift_class_names: set[str] = set()

    # JS/TS class body -> member collision groups, filled lazily (#4475).
    js_member_groups: dict = {}
    # PHP class/trait/interface/enum body -> method collision groups (#2810).
    php_member_groups: dict = {}
    # Java class body -> method/constructor collision groups, filled lazily.
    java_member_groups: dict = {}
    # plain method nid -> {signature: node}, the Java twin of csharp_overloads (#5251).
    java_overloads: dict[str, dict[str, dict]] = {}
    # Kotlin class body (with its companion object) -> method collision groups.
    kotlin_member_groups: dict = {}
    # Swift type (class body and same-file extensions) -> method collision groups.
    swift_member_groups: dict = {}
    # C++ class body -> member-function collision groups, filled lazily.
    cpp_member_groups: dict = {}
    # Ruby class/module body -> method collision groups, filled lazily.
    ruby_member_groups: dict = {}
    # Scala type (with its companions) -> method collision groups, filled lazily.
    scala_member_groups: dict = {}

    python_underscore_groups: dict[str, set[str]] = {}
    if config.ts_module == "tree_sitter_python":
        python_underscore_groups = _python_pre_scan_underscore_collisions(root, source, stem)
    lua_field_groups: dict[str, set[str]] = {}

    def add_node(nid: str, label: str, line: int, *, node_type: str | None = None,
                 metadata: dict | None = None) -> None:
        if nid in seen_ids:
            return
        seen_ids.add(nid)
        merged = dict(metadata or {})
        if namespace_stack:
            merged.setdefault("namespace", ".".join(namespace_stack))
        if scope_stack and node_type != "namespace":
            merged.setdefault("scope_chain", list(scope_stack))
        node = {
            "id": nid,
            "label": label,
            "file_type": "code",
            "source_file": str_path,
            "source_location": f"L{line}",
        }
        if node_type:
            node["type"] = node_type
        if merged:
            node["metadata"] = sanitize_metadata(merged)
        nodes.append(node)

    def add_edge(src: str, tgt: str, relation: str, line: int,
                 confidence: str = "EXTRACTED", weight: float = 1.0,
                 context: str | None = None,
                 metadata: dict | None = None) -> None:
        edge = {
            "source": src,
            "target": tgt,
            "relation": relation,
            "confidence": confidence,
            "source_file": str_path,
            "source_location": f"L{line}",
            "weight": weight,
        }
        if context:
            edge["context"] = context
        if metadata:
            edge["metadata"] = sanitize_metadata(metadata)
        edges.append(edge)

    def ensure_named_node(name: str, line: int) -> str:
        if isinstance(name, _CppStdName):
            # A `std::`-qualified C++ type is the standard library's, not a name
            # this file or the corpus declares: its own stub, which the rewire
            # skips, so a project `seconds` never captures `std::chrono::seconds`
            # (#5219). The label stays the tail.
            std_nid = _make_id("std", str(name))
            if std_nid not in seen_ids:
                seen_ids.add(std_nid)
                nodes.append({
                    "id": std_nid,
                    "label": str(name),
                    "file_type": "code",
                    "source_file": "",
                    "source_location": "",
                    "origin_file": str_path,
                    "_cpp_std": True,
                })
            return std_nid
        declared = decl_registry.lookup(name)
        if declared is not None:
            return declared
        nid = _make_id(stem, ".".join(namespace_stack), name)
        if config.ts_module == "tree_sitter_python":
            nid = _underscore_salted_nid(nid, name, python_underscore_groups)
        if nid in seen_ids and nid != file_nid:
            return nid
        nid = _make_id(name)
        if nid == _make_id(path.stem):
            # #4334: `Widget` in widget.py slugs to the file-stem id, so the stub
            # can swallow the file node. Decide after the walk (see below).
            stem_forward_refs[nid] = _make_id(stem, name)
        if nid not in seen_ids:
            # The name isn't defined in this file, so this is a cross-file reference
            # (e.g. a `Thing` type annotation imported from another module). Emit a
            # SOURCELESS stub — like the inheritance-base path below — so the
            # corpus-level rewire can collapse it onto the real definition. A sourced
            # stub here makes _disambiguate_colliding_node_ids bake the referencing
            # file's path (with extension) into the id and blocks the rewire, which is
            # the phantom-duplicate-node bug (#1402).
            seen_ids.add(nid)
            nodes.append({
                "id": nid,
                "label": name,
                "file_type": "code",
                "source_file": "",
                "source_location": "",
                "origin_file": str_path,
            })
        return nid

    stem_forward_refs: dict[str, str] = {}
    file_nid = _make_id(str(path))
    add_node(file_nid, path.name, 1)

    decl_registry = DeclIdRegistry(reserved_ids=(file_nid,))


    def decl_node(nid: str, name: str, kind: str, label: str, line: int,
                  **kwargs) -> str:
        resolved = decl_registry.resolve(nid, name, kind, seen_ids)
        add_node(resolved, label, line, **kwargs)
        return resolved
    if not source:
        # #4041: a zero-byte file has no line 1. Keep the node (an empty
        # __init__.py is still a module others import) but leave it unanchored.
        next(n for n in nodes if n["id"] == file_nid)["source_location"] = None

    # C# `new X(...)` sites and `: base(...)` / `: this(...)` initializers.
    # They join raw_calls after the call walk, with no `callee`, so every
    # name-keyed consumer skips them and only the constructor pass reads them.
    csharp_ctor_records: list[dict] = []



    ts_readonly_bindings: tuple[set[Node], set[_TsNamespaceScope]] | None = None
    ts_declaration_file = str_path.endswith((".d.ts", ".d.mts", ".d.cts"))

    def ts_object_literal_type(value):
        nonlocal ts_readonly_bindings
        body = _ts_object_literal_type(value, source)
        if body is not None and body.parent is not None and body.parent.type == "type_arguments":
            if ts_readonly_bindings is None:
                ts_readonly_bindings = _ts_readonly_binding_scopes(root, source, config, ts_declaration_file)
            if _ts_has_readonly_binding(body, source, ts_declaration_file, *ts_readonly_bindings):
                return None
        return body

    def ts_property_receiver_at(ident, name: str) -> tuple[str, bool] | None:
        block = _js_receiver_binding_scope(ident, name, source, js_receiver_bindings)
        if block is None or block.type != "statement_block":
            return None
        block = _js_receiver_binding_scope(
            ident, name, source, ts_property_receiver_bindings, for_property_alias=True,
        )
        if block is None or block.type != "statement_block":
            return None
        key = (block, name)
        if key not in ts_property_receiver_types:
            ts_property_receiver_types[key] = _ts_property_receiver_type(
                block, name, source, ts_property_receiver_bindings, ts_object_literal_type, config,
            )
        hit = ts_property_receiver_types[key]
        if hit is None:
            return None
        end_byte, type_name, imported = hit
        if ident.start_byte < end_byte or type_name in js_external_imports:
            return None
        return type_name, imported

    def walk(node, parent_class_nid: str | None = None) -> None:
        nonlocal ruby_singleton_context_depth
        t = node.type

        # Lua: `require("mod")` used as a bare statement (no assignment) is
        # the dominant idiom in Neovim configs, but it doesn't fit any
        # *_declaration node type — it is just a function_call. Adding
        # function_call wholesale to import_types would swallow every plain
        # call (e.g. `vim.keymap.set(.., function() ... end)`), skipping the
        # walker's recursion into its callback and losing whatever is
        # declared inside. So this only fires for a call that IS require,
        # checked ahead of (and independently from) the import_types dispatch
        # below (#3320).

        # Import types
        if t in config.import_types:
            if config.import_handler:
                if config.ts_module == "tree_sitter_python":
                    imported_modules = config.import_handler(
                        node, source, file_nid, stem, edges, str_path, scope_stack, scan_root
                    )
                else:
                    imported_modules = config.import_handler(
                        node, source, file_nid, stem, edges, str_path, scope_stack
                    )
                # Module-level import handlers (Swift) name a module, not a file
                # path, so there is no pre-existing node to anchor the edge to.
                # They return (id, label) pairs for which we materialize a
                # `type=module` node; otherwise build_from_json prunes every such
                # import edge as a dangling/external reference. The same module
                # imported from N files shares one id (file_type=code keeps
                # build.py validation happy; `type=module` exempts it from
                # id-disambiguation) so it collapses to one shared node (#1327).
                if imported_modules:
                    line = node.start_point[0] + 1
                    for mod_nid, mod_label in imported_modules:
                        if mod_nid not in seen_ids:
                            seen_ids.add(mod_nid)
                            nodes.append({
                                "id": mod_nid,
                                "label": mod_label,
                                "file_type": "code",
                                "type": "module",
                                "source_file": str_path,
                                "source_location": f"L{line}",
                            })
            # For export_statement: only return (skip children) if it's a re-export
            # (has a `from` source). Otherwise fall through to walk children which may
            # contain function_declaration, class_declaration, etc.
            if t == "export_statement":
                has_source = any(c.type == "string" for c in node.children)
                if not has_source:
                    for child in node.children:
                        walk(child, parent_class_nid)
            return

        # Class types
        if t in config.class_types:
            # Resolve class name
            name_node = node.child_by_field_name(config.name_field)
            if name_node is None:
                for child in node.children:
                    if child.type in config.name_fallback_child_types:
                        name_node = child
                        break
            synthetic_name = None
            if not name_node:
                # A Scala 3 anonymous given (`given Show[Int] with`) has no
                # identifier child. Synthesize a stable name from the implemented
                # type so its members stay scoped to the given instead of being
                # dropped (or leaking to file scope) (#4130).
                if not synthetic_name:
                    return
            class_name = synthetic_name if synthetic_name else _read_text(name_node, source)
            ruby_absolute_declaration = (
                False
            )
            # Ruby: fully qualify the module/class label with its enclosing
            # scope, splitting compact `Foo::Bar` names into segments so both
            # declaration styles converge on one `Foo::Bar` label (#2302).
            ruby_segments: list[str] = []
            class_name_for_id = class_name
            class_nid = _make_id(stem, ".".join(namespace_stack), class_name_for_id)
            if parent_class_nid and config.ts_module != "tree_sitter_ruby":
                class_nid = _make_id(parent_class_nid, class_name_for_id)
            if config.ts_module == "tree_sitter_python" and not parent_class_nid:
                # `Session` / `session()`, `Foo` / `FOO` in one module (#2810).
                class_nid = _underscore_salted_nid(class_nid, class_name, python_underscore_groups)
            line = node.start_point[0] + 1
            metadata = None
            ruby_reopened = (
                False
            )
            if config.ts_module == "tree_sitter_python":
                # Only a bare or parameterized name base (`Base`, `Base[T]`) becomes
                # an `inherits` edge (below). A base the edge list cannot show
                # (`mod.Base`, a call) still sits in the MRO, so the cross-file
                # inherited-method walk must not read this class's edges as its
                # complete base list.
                _py_bases = node.child_by_field_name("superclasses")
                if _py_bases is not None and any(
                    c.is_named and c.type not in ("keyword_argument", "comment")
                    and _python_base_name_node(c) is None
                    for c in _py_bases.children
                ):
                    metadata = dict(metadata or {})
                    metadata["python_opaque_bases"] = True
            class_nid = decl_node(class_nid, class_name, "type", class_name, line,
                                  metadata=metadata)
            parent_path = type_paths.get(parent_class_nid or "")
            type_path = (
                f"{parent_path}.{class_name_for_id}"
                if parent_path and not ruby_segments else class_name_for_id
            )
            type_paths[class_nid] = type_path
            class_node = next(n for n in nodes if n["id"] == class_nid)
            class_node["metadata"] = sanitize_metadata({
                **class_node.get("metadata", {}), "type_path": type_path,
            })
            callable_def_nids.add(class_nid)  # a class is callable (constructor)
            callable_class_nids.add(class_nid)  # ...but only via its constructor (#2137)
            # A nested class/object/trait is contained by its ENCLOSING type, not
            # the file (#2040). parent_class_nid is threaded down the walk for
            # every language and is always a real class-like node (never a
            # namespace — namespace handlers pass it through unchanged), so it is
            # a valid edge source. The `!= class_nid` guard avoids a self-loop
            # when same-name nesting (`class Foo: class Foo`) collides ids in
            # languages whose class ids omit the enclosing type. Top-level types (parent
            # None) still source from the file, keeping the containment tree
            # connected: file -> Outer -> Inner.
            if parent_class_nid and parent_class_nid != class_nid:
                add_edge(parent_class_nid, class_nid, "contains", line)
            else:
                add_edge(file_nid, class_nid, "contains", line)

            # TS/JS decorators on the class and its members (@Component, @Injectable,
            # @Input, @Inject, @Entity, …). Decorators live only in class subtrees.
            if config.ts_module in ("tree_sitter_javascript", "tree_sitter_typescript"):
                _ts_emit_decorator_edges(node, class_nid, stem, source,
                                         ensure_named_node, add_edge)


            # Python-specific: inheritance
            if config.ts_module == "tree_sitter_python":
                args = node.child_by_field_name("superclasses")
                if args:
                    for arg in args.children:
                        base_node = _python_base_name_node(arg)
                        if base_node is not None:
                            base = _read_text(base_node, source)
                            base_nid = ensure_named_node(base, line)
                            add_edge(class_nid, base_nid, "inherits", line)

            # Swift-specific: conformance / inheritance

            # PHP-specific: extends → inherits, implements → implements, use → mixes_in

            # Kotlin-specific: delegation_specifiers → inherits (constructor_invocation) / implements (user_type)

            # Ruby: `class Dog < Animal` puts the base class in the `superclass`
            # field (a `<` token followed by a constant or scope_resolution).
            # There was no Ruby branch, so every Ruby inherits edge was dropped.

            # C#-specific: inheritance / interface implementation via base_list

            # Java-specific: extends (superclass) / implements (interfaces) / interface-extends

            # Scala: extends_clause carries `extends Base with Trait1 with Trait2`.
            # The first base after `extends` is `inherits`; each subsequent
            # type after `with` is `mixes_in`. Also walk class_parameters for
            # constructor-as-field type references.

            # C#: a primary constructor (`class Foo(IBar bar)`, C# 12+) declares
            # its dependencies on the type declaration itself rather than in a
            # field or property, so neither the field_declaration nor the
            # property_declaration handler ever sees them — the parameter type
            # got no references edge, and because the name was never registered
            # in csharp_field_types, _csharp_method_receiver_types could not type
            # the receiver either, so calls through it (`bar.Baz()`) lost their
            # calls edge as well. The Scala class_parameters branch directly
            # above is the analogue; Kotlin's is #2063. Grammar note: the list is
            # an UNNAMED child of the declaration, so child_by_field_name(
            # "parameters") returns None and the children must be scanned.

            # C++-specific: inheritance via base_class_clause (class and struct).
            # tree-sitter-cpp shape:
            #   class_specifier / struct_specifier
            #     base_class_clause
            #       access_specifier? ("public"/"protected"/"private")  -- skip
            #       "virtual"?                                          -- skip
            #       type_identifier                                     -- "Base"
            #       qualified_identifier                                -- "ns::Base"
            #       template_type                                       -- "Vec<int>"
            # Multiple bases are siblings separated by ',' tokens.

            if config.ts_module == "tree_sitter_typescript" and t == "type_alias_declaration":
                body = ts_object_literal_type(node.child_by_field_name("value"))
                if body is None:
                    return
                # Only direct callable members belong to the alias (direct method
                # signatures and function-typed properties); nested object
                # properties and other type expressions are left alone. The
                # Readonly-shadow check is handled inside ts_object_literal_type.
                for member in body.named_children:
                    if member.type != "method_signature" and not _ts_function_property(member):
                        continue
                    member_name = member.child_by_field_name("name")
                    name = _read_text(member_name, source) if member_name is not None else ""
                    if not normalize_id(name):
                        continue
                    member_nid = _js_member_nid(
                        class_nid, member, name, source, js_member_groups,
                        include_function_properties=True,
                    )
                    member_line = member.start_point[0] + 1
                    add_node(member_nid, f".{name}()", member_line,
                             metadata={"kind": "type_alias_method"})
                    add_edge(class_nid, member_nid, "method", member_line)
                return

            # Find body and recurse. Ruby pushes its scope segments so nested
            # declarations qualify against the enclosing module/class (#2302);
            # ruby_segments is empty for every other language.
            body = _find_body(node, config)
            if body:
                ruby_namespace.extend(ruby_segments)
                previous_singleton_depth = ruby_singleton_context_depth
                try:
                    for child in body.children:
                        walk(child, parent_class_nid=class_nid)
                finally:
                    ruby_singleton_context_depth = previous_singleton_depth
                    if ruby_segments:
                        del ruby_namespace[-len(ruby_segments):]
            return

        # Event listener property arrays: $listen = [Event::class => [Listener::class]]
        if (t == "property_declaration"
                and parent_class_nid
                and config.event_listener_properties):
            handled_event_listener = False
            for element in node.children:
                if element.type != "property_element":
                    continue
                prop_name: str | None = None
                array_node = None
                for c in element.children:
                    if c.type == "variable_name":
                        for sc in c.children:
                            if sc.type == "name":
                                prop_name = _read_text(sc, source)
                                break
                    elif c.type == "array_creation_expression":
                        array_node = c
                if (prop_name is None
                        or prop_name not in config.event_listener_properties
                        or array_node is None):
                    continue
                handled_event_listener = True
                for entry in array_node.children:
                    if entry.type != "array_element_initializer":
                        continue
                    event_cls: str | None = None
                    listener_arr = None
                    for sub in entry.children:
                        if sub.type == "class_constant_access_expression" and event_cls is None:
                            for sc in sub.children:
                                if sc.is_named and sc.type in ("name", "qualified_name"):
                                    event_cls = _read_text(sc, source)
                                    break
                        elif sub.type == "array_creation_expression":
                            listener_arr = sub
                    if not event_cls or listener_arr is None:
                        continue
                    for listener_entry in listener_arr.children:
                        if listener_entry.type != "array_element_initializer":
                            continue
                        for item in listener_entry.children:
                            if item.type != "class_constant_access_expression":
                                continue
                            for sc in item.children:
                                if sc.is_named and sc.type in ("name", "qualified_name"):
                                    listener_cls = _read_text(sc, source)
                                    line_no = item.start_point[0] + 1
                                    pending_listen_edges.append((event_cls, listener_cls, line_no))
                                    break
                            break
            if handled_event_listener:
                return













            # fall through so any call expressions in the initializer get walked

        # Scala: `self: Logging with Database =>` (or `this: T =>`) declares a
        # structural precondition on the enclosing type, not a mixin/reference.
        # self_type carries no field names, so the type node is found
        # positionally: the binder identifier is named[0], the type (when
        # present) is named[1]. `self =>` binds a name with no type at all, so
        # len(named) < 2 correctly yields no type node rather than misreading
        # the binder as a type. _scala_collect_type_refs already handles every
        # shape a self-type's type position can take (type_identifier,
        # compound_type for `with`, refinement bodies via compound_type) --
        # reused unchanged.


        # Ruby's `class << self` contains ordinary `method` nodes. Keep them
        # attached to the lexical class and record singleton dispatch kind.

        # Function types
        if t in config.function_types:
            # Swift deinit/subscript have no name field — resolve before generic fallback
            if t == "deinit_declaration":
                func_name: str | None = "deinit"
            elif t == "subscript_declaration":
                func_name = "subscript"
            elif config.resolve_function_name_fn is not None:
                # C/C++ style: use declarator
                declarator = node.child_by_field_name("declarator")
                func_name = None
                if declarator:
                    func_name = config.resolve_function_name_fn(declarator, source)
            else:
                name_node = node.child_by_field_name(config.name_field)
                if name_node is None:
                    for child in node.children:
                        if child.type in config.name_fallback_child_types:
                            name_node = child
                            break
                func_name = _read_text(name_node, source) if name_node else None

            if not func_name:
                return
            sanitized_name = (
                config.sanitize_symbol_name_fn(func_name)
                if config.sanitize_symbol_name_fn is not None
                else func_name
            )
            # A name that normalizes to nothing collapses `_make_id(prefix, name)`
            # onto the (absolute-path-derived) prefix, leaking the scan path and
            # colliding with the file/class node (#1899). No graph signal; skip.
            if not normalize_id(sanitized_name):
                return

            line = node.start_point[0] + 1
            ruby_method_kind = None
            if parent_class_nid:
                func_nid = _make_id(parent_class_nid, sanitized_name)
                if config.ts_module == "tree_sitter_python":
                    func_nid = _underscore_salted_nid(
                        func_nid, sanitized_name, python_underscore_groups
                    )
                elif (config.ts_module in ("tree_sitter_javascript", "tree_sitter_typescript")
                      and t in _JS_MEMBER_METHOD_TYPES):
                    func_nid = _js_member_nid(
                        parent_class_nid, node, sanitized_name, source, js_member_groups
                    )
                ruby_method_metadata = None
                if ruby_method_kind is not None:
                    kinds = ruby_method_kinds.setdefault(func_nid, set())
                    kinds.add(ruby_method_kind)
                    ruby_method_counts[func_nid] = ruby_method_counts.get(func_nid, 0) + 1
                    stored_kind = (
                        next(iter(kinds))
                        if len(kinds) == 1
                        and ruby_method_counts[func_nid] == 1
                        and next(iter(kinds)) in {"instance", "singleton"}
                        else "ambiguous"
                    )
                    ruby_method_metadata = {"ruby_method_kind": stored_kind}
                    existing_method = next(
                        (n for n in nodes if n["id"] == func_nid), None
                    )
                    if existing_method is not None:
                        existing_metadata = dict(existing_method.get("metadata") or {})
                        existing_metadata.update(ruby_method_metadata)
                        existing_method["metadata"] = sanitize_metadata(existing_metadata)
                method_metadata = ruby_method_metadata
                add_node(
                    func_nid,
                    f".{func_name}()",
                    line,
                    metadata=method_metadata,
                )
                # An explicit implementation is never a peer of the ordinary
                # overloads, and kept out of the group it cannot push a later
                # ordinary method of the same signature onto a salted id.
                add_edge(parent_class_nid, func_nid, "method", line)
            else:
                func_nid = _make_id(stem, sanitized_name)
                if config.ts_module == "tree_sitter_python":
                    func_nid = _underscore_salted_nid(
                        func_nid, sanitized_name, python_underscore_groups
                    )
                elif lua_field_groups and func_nid in lua_field_groups:
                    # `M._load` / `M.load`: the one public field keeps the plain
                    # id, every other spelling is salted (#3302's rule).
                    func_nid = _underscore_salted_nid(
                        func_nid, _lua_field_name(sanitized_name), lua_field_groups,
                        leaf=_lua_field_leaf,
                    )
                func_nid = decl_node(func_nid, sanitized_name, "fn",
                                     f"{func_name}()", line)
                add_edge(file_nid, func_nid, "contains", line)
            callable_def_nids.add(func_nid)  # function / method def is callable
            if config.ts_module == "tree_sitter_python":
                local_bound_names[func_nid] = _python_local_bound_names(node, source)
            elif config.ts_module in ("tree_sitter_javascript", "tree_sitter_typescript"):
                local_bound_names[func_nid] = _js_local_bound_names(node, source)

            if config.ts_module == "tree_sitter_python":
                params_node = node.child_by_field_name("parameters")
                for ref_name, role in _python_collect_param_refs(params_node, source):
                    ctx = "generic_arg" if role == "generic_arg" else "parameter_type"
                    target_nid = ensure_named_node(ref_name, line)
                    if target_nid != func_nid:
                        edges.append(
                            _semantic_reference_edge(func_nid, target_nid, ctx, str_path, line)
                        )
                return_type_node = node.child_by_field_name("return_type")
                if return_type_node is not None:
                    return_refs: list[tuple[str, str]] = []
                    _python_collect_type_refs(return_type_node, source, False, return_refs)
                    for ref_name, role in return_refs:
                        ctx = "generic_arg" if role == "generic_arg" else "return_type"
                        target_nid = ensure_named_node(ref_name, line)
                        if target_nid != func_nid:
                            edges.append(
                                _semantic_reference_edge(func_nid, target_nid, ctx, str_path, line)
                            )






            if (config.ts_module in ("tree_sitter_javascript", "tree_sitter_typescript")
                    and func_name == "constructor"):
                params_node = node.child_by_field_name("parameters")
                if params_node is not None:
                    for p in params_node.children:
                        if p.type != "required_parameter":
                            continue
                        has_modifier = any(
                            c.type in ("accessibility_modifier", "readonly")
                            for c in p.children
                        )
                        if not has_modifier:
                            continue
                        name_n = p.child_by_field_name("pattern")
                        type_n = p.child_by_field_name("type")
                        if name_n is None or type_n is None:
                            continue
                        pname = _read_text(name_n, source)
                        for tc in type_n.children:
                            if tc.type == "type_identifier":
                                ptype = _read_text(tc, source)
                                if pname and ptype:
                                    type_table[pname] = ptype
                                break




            body = _find_body(node, config)
            # JS/TS: capture callable members assigned directly in a function
            # body. Besides constructor-style `this.X = fn`, factories commonly
            # create an object literal and assign its public surface with
            # `api.X = fn`. These statements otherwise live only in a body that
            # is walked for calls, so their symbols vanish from the graph.
            if body is not None and config.ts_module in (
                "tree_sitter_javascript", "tree_sitter_typescript"
            ):
                function_owner_nid = parent_class_nid if parent_class_nid else func_nid
                _js_scan_member_assignments(
                    body, function_owner_nid, source, this_as_method=True,
                    add_node_fn=add_node, add_edge_fn=add_edge,
                    function_bodies=function_bodies,
                    closure_locals_by_body=closure_locals_by_body,
                )
            if body:
                function_bodies.append((func_nid, body))
                if config.ts_module in (
                    "tree_sitter_javascript", "tree_sitter_typescript"
                ):
                    _scan_js_nested_function_declarations(
                        body, func_nid, source=source, config=config,
                        add_node=add_node, add_edge=add_edge,
                        callable_def_nids=callable_def_nids,
                        local_bound_names=local_bound_names,
                        function_bodies=function_bodies,
                        scope_parents=scope_parents,
                        lexical_nids_by_scope=lexical_nids_by_scope,
                    )
                if config.ts_module == "tree_sitter_python":
                    _scan_python_nested_function_declarations(
                        body, func_nid, source=source, config=config,
                        add_node=add_node, add_edge=add_edge,
                        callable_def_nids=callable_def_nids,
                        local_bound_names=local_bound_names,
                        function_bodies=function_bodies,
                        scope_parents=scope_parents,
                        lexical_nids_by_scope=lexical_nids_by_scope,
                    )
            return

        # JS/TS arrow functions and C# namespaces — language-specific extra handling
        if config.ts_module in ("tree_sitter_javascript", "tree_sitter_typescript"):
            if _js_extra_walk(node, source, file_nid, stem, str_path,
                              nodes, edges, seen_ids, function_bodies,
                              parent_class_nid, add_node, add_edge,
                              callable_def_nids, local_bound_names,
                              closure_locals_by_body, config=config,
                              decl_node_fn=decl_node,
                              decl_lookup_fn=decl_registry.lookup,
                              js_member_groups=js_member_groups,
                              scope_parents=scope_parents,
                              lexical_nids_by_scope=lexical_nids_by_scope):
                return

        # TS enum members, and namespace / module containers
        if config.ts_module == "tree_sitter_typescript":
            if _ts_extra_walk(node, source, file_nid, stem, str_path,
                              nodes, edges, seen_ids, function_bodies,
                              parent_class_nid, add_node, add_edge, walk,
                              decl_node_fn=decl_node, namespace_stack=namespace_stack):
                return



        # Groovy shares Java's `enum_constant` node shape (name field + optional
        # class_body), so it reuses the Java enum-constant handler to emit a node
        # per member with a `case_of` edge instead of leaving the enum a leaf.


        # PHP 8.1 enum cases (`case Hearts = 'H';`) inside an enum body.

        # Scala 3 enum cases (`case Red`, `case Add(x: Int)`) nest under an
        # `enum_case_definitions` wrapper; emit a node + case_of edge per case.

        # C++ enumerators (`Red`, `Green = 2`) inside an enum / enum class body.


        # An explicit module-level type alias declares a type name: give it a
        # node so annotations using it reference it instead of minting a
        # sourceless stub. The statement is then walked as usual.
        if (t in ("type_alias_statement", "expression_statement")
                and config.ts_module == "tree_sitter_python" and parent_class_nid is None
                and node.parent is not None and node.parent.type == "module"):
            alias_name = _python_alias_name(node, source)
            if alias_name:
                alias_line = node.start_point[0] + 1
                alias_nid = _underscore_salted_nid(
                    _make_id(stem, alias_name), alias_name, python_underscore_groups
                )
                add_node(alias_nid, alias_name, alias_line)
                add_edge(file_nid, alias_nid, "contains", alias_line)

        # Python's `@property` / `@staticmethod` / `@classmethod` wrap the
        # inner function_definition in a `decorated_definition` node. The
        # default recurse below clears parent_class_nid, which would cause the
        # inner method to be emitted with a class-unqualified node id (e.g.
        # `file_baz` instead of `file_bar_baz`). That diverges from the
        # class-qualified id the rationale walker uses for the same method's
        # docstring, leaving the rationale edge dangling and the docstring
        # node orphaned (#1050). Treat decorated_definition as a transparent
        # wrapper so parent_class_nid propagates to the real function node.
        if t == "decorated_definition":
            # Applying a decorator emitted no edge to the decorator symbol, so
            # `affected <decorator>` reported nothing for the functions it wraps
            # (#2154). Emit the same shape TS/JS already emits in
            # `_ts_emit_decorator_edges`: a `references` edge (context=
            # "decorator") from the decorated function/class to each decorator,
            # resolved via ensure_named_node so an imported decorator becomes a
            # sourceless stub the corpus rewire collapses onto its definition.
            # The owner ids mirror the definition branches below/above verbatim,
            # so the edge lands on the node the walk is about to create.
            if config.ts_module == "tree_sitter_python":
                inner = node.child_by_field_name("definition")
                inner_name = None
                if inner is not None:
                    name_node = inner.child_by_field_name("name")
                    inner_name = _read_text(name_node, source) if name_node else None
                # A name that normalizes to nothing is skipped by the definition
                # branches (#1899), so an edge to it would dangle.
                if inner_name and normalize_id(inner_name):
                    if inner.type in config.class_types:
                        owner_nid = _make_id(stem, ".".join(namespace_stack), inner_name)
                        if config.ts_module == "tree_sitter_python" and parent_class_nid:
                            owner_nid = _make_id(parent_class_nid, inner_name)
                    elif parent_class_nid:
                        owner_nid = _make_id(parent_class_nid, inner_name)
                    else:
                        owner_nid = _make_id(stem, inner_name)
                    for child in node.children:
                        if child.type != "decorator":
                            continue
                        # `@x.setter` / `@x.getter` / `@x.deleter` is the
                        # property-descriptor protocol, not a reference to a
                        # corpus symbol; emitting an edge mints a sourceless
                        # stub (and a `deleter`/`getter` god node).
                        deco_expr = next(iter(child.named_children), None)
                        deco_text = _read_text(deco_expr, source) if deco_expr is not None else ""
                        if deco_text.endswith(_PYTHON_PROPERTY_ACCESSOR_SUFFIXES):
                            continue
                        deco_name = _python_decorator_name(child, source)
                        # Builtin/stdlib decorators are noise: no stub nodes,
                        # no false rewires onto same-named local definitions.
                        if not deco_name or deco_name in _PYTHON_DECORATOR_NOISE:
                            continue
                        deco_line = child.start_point[0] + 1
                        target = ensure_named_node(deco_name, deco_line)
                        if target != owner_nid:
                            add_edge(owner_nid, target, "references", deco_line,
                                     context="decorator")
            for child in node.children:
                walk(child, parent_class_nid=parent_class_nid)
            return

        # #2565: a `companion object` is not an attribution scope of its own —
        # its members belong to the enclosing class in Kotlin. The default
        # recurse below would strip parent_class_nid, orphaning companion
        # property initializers (and leaving companion `fun`s file-level).
        # Recurse transparently, entering the class_body's children directly
        # since a bare class_body would itself default-recurse and drop the
        # parent link. Companion `fun`s thereby become class-attributed methods.

        # A Java enum wraps its fields, constructors and methods in an
        # `enum_body_declarations` node, nested under `enum_body` after the
        # constant list. The default recurse below drops parent_class_nid (an
        # unknown wrapper usually IS a scope boundary), which orphaned every
        # enum method, field and constructor onto the file instead of the enum.
        # It is not a scope of its own — its members belong to the enum — so
        # recurse transparently, keeping the enum linkage (mirrors the Kotlin
        # companion_object handling above).
        if t == "enum_body_declarations":
            for child in node.children:
                walk(child, parent_class_nid=parent_class_nid)
            return

        # #2551: tree-sitter ERROR recovery can wrap declarations that plainly
        # sit inside a class body (e.g. the Kotlin grammar choking on a one-line
        # sibling member). The default recurse below deliberately drops
        # parent_class_nid (an unknown wrapper usually IS a scope boundary), but
        # an ERROR node is a parse artifact, not a scope — keep the enclosing
        # class linkage for whatever declarations were recovered inside it.
        if t == "ERROR":
            for child in node.children:
                walk(child, parent_class_nid=parent_class_nid)
            return

        # A C++ template wraps its declaration without introducing a class scope.

        # Ruby `private def x` / `private_class_method def self.x` pass the
        # definition as a call argument. It is still a member of the class
        # body it sits in, so keep the class link for those arguments only.

        # Default: recurse
        for child in node.children:
            walk(child, parent_class_nid=None)

    walk(root)

    # #4334: a forward reference to a same-named class defined later in this
    # file resolves to that class. Anything else (an imported name, a function
    # with the same id) keeps the sourceless stub for the cross-file rewire.
    for stub_nid, local_nid in stem_forward_refs.items():
        if local_nid not in callable_class_nids:
            continue
        for edge in edges:
            if edge["target"] == stub_nid:
                edge["target"] = local_nid
        nodes[:] = [n for n in nodes if not (n["id"] == stub_nid and not n["source_file"])]
        seen_ids.discard(stub_nid)

    # ── Call-graph pass ───────────────────────────────────────────────────────
    label_to_nid: dict[str, str] = {}     # case-sensitive (Ruby, C#, Java, Kotlin, etc.)
    label_to_nid_ci: dict[str, str] = {}  # case-insensitive (PHP functions/classes)
    # nid -> source_file, so the indirect-dispatch guard can tell a genuine local
    # non-callable (reject) from an import-resolved foreign symbol whose definition
    # lives in another file (defer to the cross-file resolver). JS/TS named imports
    # surface the imported symbol's REAL node into this file's label map.
    nid_to_sf: dict[str, str] = {}
    # Lua: method nid -> the table it is attached to (`Animal` for `Animal:speak`),
    # so a `self:other()` call in its body can be rewritten to the sibling method's
    # table-qualified label and resolved (#3991).
    lua_self_table: dict[str, str] = {}
    # An enum member can never be the target of a call in any language that
    # reaches this shared map (Java/Kotlin/Swift/C#/Scala/C++/PHP all emit a
    # node per case with a `case_of` edge). Mirrors the exclusion
    # _build_csharp_type_def_index already applies for TYPE lookup (#3795);
    # without it here too, a bare call whose name happens to match a
    # same-named enum case (`Delegate(t)` invoking a delegate-typed field
    # next to `enum Kind { ..., Delegate }`) silently bound to the case
    # instead of getting no edge (#4245).
    _case_of_targets = {
        e.get("target") for e in edges if e.get("relation") == "case_of"
    }
    # Python: a bare `f()` in a method body never names a method (those are only
    # reachable through self/cls/the class); it reads locals, enclosing
    # functions, then module globals. The file-wide map lets a method shadow a
    # same-named module function or import, so the call walk falls back to this
    # method-free map instead.
    python_free_label_to_nid: dict[str, str] = {}
    _python_method_nids = (
        {e["target"] for e in edges if e.get("relation") == "method"}
        if config.ts_module == "tree_sitter_python" else set()
    )
    for n in nodes:
        nid_to_sf[n["id"]] = str(n.get("source_file") or "")
        if n.get("type") == "namespace":
            continue
        # Alias signatures are reachable through a typed receiver, not by bare name.
        if (n.get("metadata") or {}).get("kind") == "type_alias_method":
            continue
        if n["id"] in _case_of_targets:
            continue
        # A C# constructor shares its type's name; it is reached through `new`
        # or an initializer, never a bare call, and must not shadow the type.
        # An explicit interface implementation (`int IA.Get()`) is called only
        # through the interface, never by its name on the class.
        raw = n["label"]
        normalised = raw.strip("()").lstrip(".")
        # For languages with lexical nesting (Python), nested functions should not overwrite
        # module-level definitions in the module/file-level label_to_nid map (#3405).
        if n["id"] not in scope_parents:
            label_to_nid[normalised] = n["id"]
            label_to_nid_ci[normalised.lower()] = n["id"]
            if config.ts_module == "tree_sitter_python" and n["id"] not in _python_method_nids:
                python_free_label_to_nid[normalised] = n["id"]
        elif config.ts_module in ("tree_sitter_javascript", "tree_sitter_typescript"):
            # A JS/TS nested function is only visible inside its parent, and the
            # scoped lookup already finds it there. Kept out of the file-wide map,
            # a same-named call elsewhere (top-level, imported, or another
            # function's inner) can no longer bind to it.
            continue
        else:
            label_to_nid.setdefault(normalised, n["id"])
            label_to_nid_ci.setdefault(normalised.lower(), n["id"])

    # method nid -> its overloads (declaration order), for the call walk.
    # Explicit interface implementations are not call targets by name, so
    # they are no one's overload peer either.
    _csharp_callable_groups = [
        [p for p in group.values() if not (p.get("metadata") or {}).get("explicit_interface")]
        for group in csharp_overloads.values()
    ]
    csharp_overload_peers: dict[str, list[dict]] = {
        peer["id"]: peers
        for peers in _csharp_callable_groups if len(peers) > 1
        for peer in peers
    }
    # Java overloads (#5251) pick their peer the same way.
    for _java_group in java_overloads.values():
        _java_peers = list(_java_group.values())
        if len(_java_peers) > 1:
            for _peer in _java_peers:
                csharp_overload_peers[_peer["id"]] = _java_peers

    seen_call_pairs: set[tuple[str, str]] = set()
    seen_indirect_pairs: set[tuple[str, str]] = set()  # Python indirect_call dedup
    seen_dyn_import_pairs: set[tuple[str, str]] = set()
    seen_static_ref_pairs: set[tuple[str, str, str]] = set()
    seen_helper_ref_pairs: set[tuple[str, str, str]] = set()
    seen_bind_pairs: set[tuple[str, str, str]] = set()
    raw_calls: list[dict] = []  # unresolved calls for cross-file resolution in extract()
    # Ruby: per-method `var -> ClassName` table from `var = Const.new` bindings,
    # populated before walk_calls runs. Lets member-call raw_calls carry a
    # receiver_type so the cross-file pass resolves `var.method` by type (#ruby).
    ruby_var_types: dict[str, dict[str, str | None]] = {}
    # Python: per-function `name -> ClassName` for typed parameters and locals,
    # stamped on member calls so the corpus resolver can type `obj.method()`.
    python_var_types: dict[str, dict[str, str | None]] = {}
    # caller -> parameters pytest may fill with a fixture (tests and fixtures in
    # test modules / conftest.py only)
    python_fixture_params: dict[str, set[str]] = {}
    # Ruby: per-method set of bound local/parameter names, so the call-walk can
    # tell a paren-less self-send (`build`) from a plain variable read (`x`).
    ruby_local_names: dict[str, frozenset[str]] = {}
    # Fields declared on a SUPERCLASS type receivers in a subclass too (#3151):
    # fold each class's table with its ancestors', nearest declaration winning.
    # Local `inherits` edges only - the cross-file half lives in the corpus
    # member-call resolvers, which see the whole graph.
    _local_bases: dict[str, list[str]] = {}
    for _e in edges:
        if _e.get("relation") == "inherits":
            _local_bases.setdefault(_e["source"], []).append(_e["target"])

    # Class membership for self-calls (see _self_call_target): Python
    # self/cls/super and JS/TS this/super. Unqualified calls in the
    # _LEXICAL_CALL_LANGUAGES read it too, with the class around each class.
    method_owner: dict[str, str] = {}
    methods_by_owner: dict[tuple[str, str], str] = {}
    class_parent: dict[str, str] = {}
    lexical_bases: dict[str, list[str]] = {}
    lexical_calls = config.ts_module in _LEXICAL_CALL_LANGUAGES
    # JS/TS only (#4598): the enclosing scope of a factory-object owner node
    # (`const store = {}` inside `makeStore()`), so a sibling call like
    # `store.get()` inside `store.set = ...` can be told apart from a call on
    # some unrelated same-named receiver elsewhere, without walking back to
    # the bare file-wide name map that caused the false self-loops.
    js_factory_scope: dict[str, str] = {}
    if config.ts_module in _SELF_CALL_LANGUAGES or lexical_calls:
        label_by_nid = {n["id"]: n["label"] for n in nodes}
        # A C# explicit interface implementation owns its calls but is never
        # what an unqualified or `this.` call by that name means.
        csharp_explicit_nids = set()
        for e in edges:
            if e["relation"] == "method":
                method_owner[e["target"]] = e["source"]
                name = label_by_nid.get(e["target"], "").strip("()").lstrip(".")
                if e["target"] not in csharp_explicit_nids:
                    methods_by_owner.setdefault((e["source"], name), e["target"])
            elif (
                config.ts_module in ("tree_sitter_javascript", "tree_sitter_typescript")
                and e["relation"] == "contains"
            ):
                js_factory_scope.setdefault(e["target"], e["source"])
            elif lexical_calls and e["relation"] == "contains":
                # two nested classes of one name are one node: which class lies around it is unknown
                if class_parent.setdefault(e["target"], e["source"]) != e["source"]:
                    class_parent[e["target"]] = ""
        if lexical_calls:
            lexical_bases = _lexical_class_bases(
                edges, _LEXICAL_CALL_LANGUAGES[config.ts_module], label_by_nid, nid_to_sf,
                method_owner, methods_by_owner, class_parent, csharp_interface_names,
            )

    # Kotlin: this file's types by name and their methods, for `x.m()` on a typed receiver,
    # and how many declarations share each callable name.
    kotlin_types_by_label: dict[str, list[str]] = {}
    kotlin_methods_by_owner: dict[tuple[str, str], str] = {}
    kotlin_callable_counts: dict[str, int] = {}

    def _fields_up_chain(tables: dict, class_nid) -> dict:
        if not class_nid:
            return {}
        merged: dict = {}
        seen: set = set()
        queue = [class_nid]
        while queue:
            cls = queue.pop(0)
            if cls in seen:
                continue
            seen.add(cls)
            for _name, _tname in tables.get(cls, {}).items():
                merged.setdefault(_name, _tname)
            queue.extend(_local_bases.get(cls, []))
        return merged

    java_receiver_types = {
        body_id: _java_method_receiver_types(
            method_node,
            source,
            _fields_up_chain(java_field_types, class_nid),
        )
        for body_id, (method_node, class_nid) in java_method_scopes.items()
    }
    # Names a Java receiver can be without being an inherited field. Keyed by
    # caller node: overloads share one node, so their names are pooled.
    java_bound_names: dict[str, set[str]] = {}
    java_local_names_by_body = {
        body_id: _java_bound_names(method_node, source)
        for body_id, (method_node, _) in java_method_scopes.items()
    }
    _java_body_caller = {id(body): nid for nid, body in function_bodies}
    _java_field_name_tables = {c: dict.fromkeys(names, "") for c, names in java_field_names.items()}
    for body_id, (method_node, class_nid) in java_method_scopes.items():
        caller = _java_body_caller.get(body_id)
        if caller:
            java_bound_names.setdefault(caller, set()).update(
                java_local_names_by_body[body_id],
                _fields_up_chain(_java_field_name_tables, class_nid),
            )
    csharp_receiver_types = {
        body_id: _csharp_method_receiver_types(
            method_node,
            source,
            _fields_up_chain(csharp_field_types, class_nid),
        )
        for body_id, (method_node, class_nid) in csharp_method_scopes.items()
    }

    def _emit_indirect_by_name(ident_name: str, loc_node, scope_nid: str,
                               context: str) -> None:
        """Resolve a name that is referenced AS A VALUE to a real callable def and emit
        one INFERRED ``indirect_call`` edge — deferring an unknown / foreign name to the
        cross-file resolver, which applies the single-definition god-node guard and the
        GLOBAL callable-target check. The name is already extracted; scope filtering is
        the CALLER's job: an identifier reference must reject param/local shadows (a bare
        name IS a binding — see ``_emit_indirect_ref``), whereas a ``getattr(obj, "x")``
        string names an ATTRIBUTE and is never shadowed by a local, so that path passes
        the name straight through. ``loc_node`` supplies the source line.
        """
        ref_nid = None
        if config.ts_module in ("tree_sitter_javascript", "tree_sitter_typescript"):
            # A nested function in scope wins over the file-wide name map, the
            # same lookup the direct-call path does.
            curr_scope = scope_nid
            while curr_scope and ref_nid is None:
                ref_nid = lexical_nids_by_scope.get(curr_scope, {}).get(ident_name)
                curr_scope = scope_parents.get(curr_scope)
        if ref_nid is None:
            ref_nid = label_to_nid.get(ident_name)
        # Defer to the cross-file resolver when the name is not defined in this file
        # (`from .h import fn`), or resolves to an import-surfaced FOREIGN symbol whose
        # definition (and callability) lives in another file (JS/TS named imports map
        # the real node into this file's label map). The cross-file pass applies the
        # single-definition god-node guard plus the GLOBAL callable-target check, so a
        # foreign non-callable (an imported data const) still produces no edge.
        if ref_nid is None or (
            ref_nid not in callable_def_nids and nid_to_sf.get(ref_nid, "") != str_path
        ):
            raw_calls.append({
                "caller_nid": scope_nid,
                "callee": ident_name,
                "is_member_call": False,
                "indirect": True,
                "context": context,
                "source_file": str_path,
                "source_location": f"L{loc_node.start_point[0] + 1}",
            })
            return
        if ref_nid == scope_nid or ref_nid not in callable_def_nids:
            return  # self-ref, or a same-named LOCAL non-callable data node — no edge
        if ref_nid in callable_class_nids:
            # A class referenced as a value (`select(Model)`, `db.get(Model, id)`,
            # an exception tuple) is a descriptor, not an invocation — no edge (#2137).
            return
        if (scope_nid, ref_nid) in seen_call_pairs:
            return  # already a direct call to this target
        if (scope_nid, ref_nid) in seen_indirect_pairs:
            return
        seen_indirect_pairs.add((scope_nid, ref_nid))
        edges.append({
            "source": scope_nid,
            "target": ref_nid,
            "relation": "indirect_call",
            "context": context,
            "confidence": "INFERRED",
            # 0.85 = "strong inference" on the extraction-spec rubric. The symbol
            # link is direct — the function is named right here — but that it is
            # ever INVOKED is the inference, which is why this is not the 0.95
            # tier. Previously no score was emitted at all and the edge inherited
            # the 0.5 default the rubric forbids (#2813).
            "confidence_score": 0.85,
            "source_file": str_path,
            "source_location": f"L{loc_node.start_point[0] + 1}",
            "weight": 1.0,
        })

    python_lambda_bindings: dict[int, tuple[str, set[str]]] = {}

    def _python_private_prefix(node) -> str:
        # A nested class's bases and decorators still use the outer class's
        # private names. A class supplies its own prefix inside its body.
        while (parent := node.parent) is not None:
            if parent.type == "class_definition" and node == parent.child_by_field_name("body"):
                class_name = parent.child_by_field_name("name")
                if class_name is None:
                    return ""
                name = normalize("NFKC", _read_text(class_name, source)).lstrip("_")
                return f"_{name}" if name else ""
            node = parent
        return ""

    def _python_binding_name(name: str, private_prefix: str) -> str:
        name = normalize("NFKC", name)
        if name.startswith("__") and not name.endswith("__"):
            return private_prefix + name
        return name

    def _python_lambda_param_shadows(node, name: str) -> bool:
        """Check lambda body bindings. Defaults cannot see that lambda's own parameters."""
        while (parent := node.parent) is not None:
            if parent.type in ("function_definition", "class_definition", "module"):
                break
            if parent.type == "lambda" and node == parent.child_by_field_name("body"):
                if parent.id not in python_lambda_bindings:
                    prefix = _python_private_prefix(parent)
                    parameters = _python_param_names(parent.child_by_field_name("parameters"), source)
                    python_lambda_bindings[parent.id] = (
                        prefix, {_python_binding_name(param, prefix) for param in parameters},
                    )
                prefix, parameters = python_lambda_bindings[parent.id]
                if _python_binding_name(name, prefix) in parameters:
                    return True
            node = parent
        return False

    def _emit_indirect_ref(ident, scope_nid: str, enclosing_locals, context: str) -> None:
        """A function referenced BY NAME — passed as a call argument, or listed as a
        value in a dispatch table — is an indirect dependency of ``scope_nid``. Emit
        it as a distinct INFERRED ``indirect_call`` (kept out of the precise ``calls``
        relation) only when the name resolves to a real callable and is NOT shadowed
        by a parameter / local binding. A callback defined in another file is deferred
        to the cross-file resolver via an ``indirect`` raw_call carrying its context.
        Language-agnostic; shared by the call-argument and dispatch-table capture
        paths for Python and JS/TS (#1565, #1566).
        """
        if ident is None or ident.type not in ("identifier", "shorthand_property_identifier"):
            return
        ident_name = _read_text(ident, source)
        # shadowing: a param / local binding names a local value, not the module fn
        if ident_name in enclosing_locals or ident_name in ("self", "cls"):
            return
        # An import from outside the corpus binds the name for the whole module, so
        # it shadows in every scope — no unique same-named definition elsewhere in
        # the corpus is what this identifier refers to.
        if ident_name in js_external_imports:
            return
        if config.ts_module == "tree_sitter_python" and _python_lambda_param_shadows(ident, ident_name):
            return
        _emit_indirect_by_name(ident_name, ident, scope_nid, context)

    def _python_dispatch_value_idents(coll_node):
        """Yield the identifier value-nodes of a dict/list/set/tuple literal that are
        function-reference candidates: dict VALUES (never keys), and the elements of a
        list/set/tuple. Nested collections are reached by the caller's own recursion."""
        if coll_node.type == "dictionary":
            for pair in coll_node.children:
                if pair.type == "pair":
                    val = pair.child_by_field_name("value")
                    if val is not None and val.type == "identifier":
                        yield val
        else:  # list / set / tuple
            for el in coll_node.children:
                if el.type == "identifier":
                    yield el

    def _python_dispatch_value_attrs(coll_node):
        """Yield the ``module.func`` value-nodes of a dict/list/set/tuple literal: the
        same value positions as ``_python_dispatch_value_idents``, written with a module
        prefix (``{"card": card.card_charge}``). Only a bare-name receiver qualifies; a
        longer chain (``a.b.c``) or a call result has no single receiver to resolve."""
        if coll_node.type == "dictionary":
            values = (p.child_by_field_name("value") for p in coll_node.children if p.type == "pair")
        else:  # list / set / tuple
            values = iter(coll_node.children)
        for val in values:
            if val is None or val.type != "attribute":
                continue
            obj = val.child_by_field_name("object")
            if obj is not None and obj.type == "identifier" and val.child_by_field_name("attribute") is not None:
                yield val

    def _emit_indirect_member_ref(attr_node, scope_nid: str, enclosing_locals, context: str) -> None:
        """``module.func`` listed in a dispatch table: defer it to the Python member-call
        resolver as an ``indirect`` member raw_call. That resolver binds it only when the
        receiver is a module imported into this file holding exactly one callable of that
        name, and emits an INFERRED ``indirect_call`` like the bare-name path. A receiver
        bound as a param/local (or ``self``/``cls``) names a value, not a module."""
        receiver = _read_text(attr_node.child_by_field_name("object"), source)
        if receiver in enclosing_locals or receiver in ("self", "cls"):
            return
        raw_calls.append({
            "caller_nid": scope_nid,
            "callee": _read_text(attr_node.child_by_field_name("attribute"), source),
            "is_member_call": True,
            "receiver": receiver,
            "indirect": True,
            "context": context,
            "source_file": str_path,
            "source_location": f"L{attr_node.start_point[0] + 1}",
        })

    def _python_ref_value_idents(value_node):
        """Identifiers on the VALUE side of an assignment RHS or a return: a bare name
        (`cb = handler`, `return handler`) or the elements of a bare unpack
        (`a, b = f, g`). A collection LITERAL on the RHS (`cb = [f]`, `cb = (f, g)`) is a
        dispatch table reached by the normal recursion, so it is not handled here."""
        if value_node is None:
            return
        if value_node.type == "identifier":
            yield value_node
        elif value_node.type == "expression_list":
            for ch in value_node.children:
                if ch.type == "identifier":
                    yield ch

    def _getattr_ref_name(call_node):
        """If ``call_node`` is a builtin ``getattr(obj, "name"[, default])`` whose name
        argument is a PLAIN string literal, return ``(name, string_node)``: the string
        names an attribute looked up by that exact name, so it resolves to a callable
        def of the same label. A dynamic name — a variable, an f-string, a concatenation,
        any expression — is not statically resolvable and yields ``None`` (no edge is
        manufactured), as do the 1-arg form and ``obj.getattr(...)`` (a method, not the
        builtin). Unlike an identifier, a string is an attribute name and is never
        shadowed by a param/local, so callers resolve it without the shadow guard.
        """
        fn = call_node.child_by_field_name("function")
        if fn is None or fn.type != "identifier" or _read_text(fn, source) != "getattr":
            return None
        args = call_node.child_by_field_name("arguments")
        if args is None:
            return None
        positional = [c for c in args.children
                      if c.is_named and c.type not in ("keyword_argument", "comment")]
        if len(positional) < 2:
            return None
        name_node = positional[1]
        if name_node.type != "string" or any(
            ch.type == "interpolation" for ch in name_node.children
        ):
            return None  # variable, f-string, concatenation, or expression — dynamic
        content = next(
            (ch for ch in name_node.children if ch.type == "string_content"), None)
        if content is None:
            return None  # empty string "" — no attribute name
        return _read_text(content, source), name_node

    def _php_class_const_scope(n) -> str | None:
        scope = n.child_by_field_name("scope")
        if scope is None:
            for c in n.children:
                if c.is_named and c.type in ("name", "qualified_name", "identifier"):
                    scope = c
                    break
        if scope is None:
            return None
        return _read_text(scope, source)

    _tracked_body_ids: set[object] = set()
    _JS_CLOSURE_TYPES = ("arrow_function", "function_expression")
    # #2575: nested NAMED functions get the same descent as closures. walk()
    # appends only the OUTER declaration's body to function_bodies and never
    # recurses into it, so `function outer(){ function inner(){ helper() } }`
    # hit this boundary and dropped every call (and dynamic import) inside
    # inner. Nested declarations are never in function_bodies, so the
    # _tracked_body_ids guard below still prevents double-walking the
    # top-level ones (those are entered via their own function_bodies entry).
    _JS_DESCEND_TYPES = _JS_CLOSURE_TYPES + (
        "function_declaration", "generator_function_declaration",
        "generator_function")

    def walk_calls(
        node,
        caller_nid: str,
        # Java: flat name -> type. C#: the (scoped bindings, field base) pair
        # from _csharp_method_receiver_types, resolved positionally (#2472).
        receiver_types: dict[str, str] | tuple | None = None,
        extra_locals: frozenset[str] = frozenset(),
    ) -> None:
        if node.type in config.function_boundary_types:
            # JS/TS: an inline/returned closure not separately tracked in
            # function_bodies would otherwise drop its calls at this boundary.
            # Descend into it with the enclosing caller so `return () =>
            # svc.doThing()` links to the caller (#1630). Tracked closures
            # (const-assigned arrows) are walked with their own nid — skip to
            # avoid double-counting.
            if (config.ts_module in ("tree_sitter_javascript", "tree_sitter_typescript")
                    and node.type in _JS_DESCEND_TYPES):
                body = node.child_by_field_name("body")
                if body is not None and body not in _tracked_body_ids:
                    # This closure's own params/locals (`(r) => c.get(r)`) are
                    # scoped to it, not to the enclosing caller_nid — but its
                    # calls ARE attributed to caller_nid right here, so a bare
                    # reference to one of them (e.g. passed on as a call
                    # argument) must still be recognized as local, not resolved
                    # against an unrelated same-named definition elsewhere in
                    # the corpus (#2241). Fold this closure's own bindings into
                    # extra_locals for its subtree only; deeper untracked
                    # closures compound the same way on their own recursion.
                    closure_locals = extra_locals | _js_local_bound_names(node, source)
                    for child in node.children:
                        walk_calls(child, caller_nid, receiver_types, closure_locals)
            return

        # CommonJS imports are valid at any lexical depth.  The module-level
        # pass records top-level require() declarations; this pass owns function
        # bodies, so detect lazy/cycle-breaking requires here and attribute the
        # dependency to the enclosing callable rather than silently dropping it.
        if (config.ts_module in ("tree_sitter_javascript", "tree_sitter_typescript")
                and node.type in ("lexical_declaration", "variable_declaration")):
            _require_imports_js(node, source, caller_nid, stem, edges, str_path)

        # Ruby paren-less self-send: `build` (no args, no parens) parses as a bare
        # `identifier`, indistinguishable in the grammar from a local read `x`.
        # It is a method call on `self` unless a local of that name is in scope —
        # Ruby's own disambiguation rule (see `_ruby_local_names`). Route it
        # through the normal callee path as a non-member call so it resolves
        # in-file (EXTRACTED) or becomes a raw_call the Ruby resolver can prove.
        _ruby_bare_self_send = False

        if node.type in config.call_types or _ruby_bare_self_send:
            # JS/TS dynamic imports: await import('./foo.js')
            if config.ts_module in ("tree_sitter_javascript", "tree_sitter_typescript"):
                if _dynamic_import_js(node, source, caller_nid, str_path,
                                      edges, seen_dyn_import_pairs):
                    # Still recurse into children (import().then(...) may have calls)
                    for child in node.children:
                        walk_calls(child, caller_nid, receiver_types, extra_locals)
                    return

            callee_name: str | None = None
            is_member_call: bool = False
            is_this_field_call: bool = False
            # `this.m()` / `self.m()` / `super.m()` (and Swift's/Ruby's implicit
            # self): kept apart from member_receiver, which feeds the
            # receiver-typed resolvers and raw_calls.
            self_receiver: str | None = None
            is_scoped_call: bool = False
            swift_receiver: str | None = None
            member_receiver: str | None = None
            ts_property_receiver: tuple[str, bool] | None = None
            kotlin_qualified_prefix: str | None = None
            kotlin_object_receiver: str | None = None
            # Kotlin `x.m()` / `this.x.m()`: the receiver variable and its declared type.
            kotlin_receiver: str | None = None
            kotlin_receiver_type: str | None = None
            csharp_qualified_prefix: str | None = None
            csharp_receiver_chain: list[str] | None = None
            # `N.T.M()` / `N.T.P.M()`: the receiver as a dotted type path,
            # optionally ending in one static member, resolved cross-file.
            csharp_receiver_path: list[str] | None = None
            java_receiver_chain: list | None = None
            lua_self_qualified: bool = False  # Lua self:m() rewritten to Table:m

            # Special handling per language
            if _ruby_bare_self_send:
                # A bare `identifier` has no receiver and no method/argument
                # fields: the callee is the identifier itself, implicit `self`.
                callee_name = _read_text(node, source)
                self_receiver = "self"
            else:
                # Generic: get callee from call_function_field (or constructor on new_expression)
                func_node = node.child_by_field_name(config.call_function_field) if config.call_function_field else None
                if func_node is None and node.type == "new_expression":
                    func_node = node.child_by_field_name("constructor")
                if node.type in _JSX_ELEMENT_TYPES:
                    # `<Comp />` / `<Comp>` renders Comp; the tag is the `name` field.
                    # Same rule as the JSX transform: a tag starting with a lowercase
                    # letter (`<div>`) is an intrinsic element, not a symbol in scope,
                    # so it must not bind by name to a same-named function.
                    # Only bare identifiers are handled. Member tags (`<icons.Close>`,
                    # `<props.Comp>`, `<Ctx.Provider>`) are skipped: with a lowercase
                    # receiver the member path falls back to the bare property name and
                    # binds to an unrelated local function. Fragments and namespaced
                    # tags (`<svg:rect>`) have no identifier name either.
                    func_node = node.child_by_field_name("name")
                    if (func_node is None
                            or func_node.type != "identifier"
                            or _read_text(func_node, source)[:1].islower()):
                        func_node = None
                if func_node:
                    if func_node.type == "identifier":
                        callee_name = _read_text(func_node, source)
                    elif func_node.type in config.call_accessor_node_types:
                        is_member_call = True
                        if config.call_accessor_field:
                            attr = func_node.child_by_field_name(config.call_accessor_field)
                            if attr:
                                callee_name = _read_text(attr, source)
                        if config.call_accessor_object_field:
                            # Capture a simple-identifier receiver (e.g. `ClassName`
                            # in `ClassName.method()`) so cross-file member-call
                            # resolution can resolve qualified class-method calls
                            # (#1446). Chained receivers (`a.b.method()`) are skipped
                            # UNLESS the chain is `this.field.method()` (#1316).
                            obj = func_node.child_by_field_name(config.call_accessor_object_field)
                            if obj is not None and obj.type == "identifier":
                                member_receiver = _read_text(obj, source)
                                if config.ts_module == "tree_sitter_typescript" and node.type == "call_expression":
                                    ts_property_receiver = ts_property_receiver_at(obj, member_receiver)
                                if (ts_property_receiver is None
                                        and config.ts_module in ("tree_sitter_javascript", "tree_sitter_typescript")):
                                    # `const { creator } = this; creator.m()` reads the
                                    # field the same way `this.creator.m()` does.
                                    _this_field = _ts_field_destructured_from_this(obj, member_receiver, source)
                                    if _this_field:
                                        member_receiver = _this_field
                                        is_this_field_call = True
                            elif (
                                obj is not None
                                and obj.type in ("this", "super")
                                and config.ts_module in _SELF_CALL_LANGUAGES
                            ):
                                self_receiver = obj.type
                            elif (
                                config.ts_module == "tree_sitter_python"
                                and obj is not None
                                and obj.type == "call"
                            ):
                                # ``super().method()`` has a call node as its
                                # receiver. Preserve it as a known intra-class
                                # receiver instead of treating it as unresolved.
                                receiver_func = obj.child_by_field_name("function")
                                if (
                                    receiver_func is not None
                                    and receiver_func.type == "identifier"
                                    and _read_text(receiver_func, source) == "super"
                                ):
                                    member_receiver = "super"
                            elif (obj is not None
                                  and obj.type in config.call_accessor_node_types
                                  and config.call_accessor_object_field):
                                inner_obj = obj.child_by_field_name(config.call_accessor_object_field)
                                if inner_obj is not None and inner_obj.type == "this":
                                    inner_prop = obj.child_by_field_name(config.call_accessor_field)
                                    if inner_prop is not None:
                                        member_receiver = _read_text(inner_prop, source)
                                        is_this_field_call = True
                    else:
                        # Try reading the node directly (e.g. Java name field is the callee)
                        callee_name = _read_text(func_node, source)

            # Lua: a `self:other()` call in a method body is sugar for a call to a
            # sibling method on the same table. The receiver `self` carries no type
            # of its own, but the enclosing method's table name is known, so rewrite
            # the bare method name to its table-qualified label (`Animal:other`) so
            # it resolves like any other colon-method definition. Only the literal
            # `self` receiver is rewritten; an arbitrary receiver (`other:m()`) has
            # an unknown type and is left unqualified so the fail-closed guard below
            # keeps it from binding to an unrelated same-named bare function (#3991).

            # _LANGUAGE_BUILTIN_GLOBALS is one union across every language, right for
            # a BARE call (String(x) really would become a god node) but wrong for a
            # MEMBER call: `open` is a Python builtin and `Set` a JavaScript one, so
            # session.open() in Swift or _server.Set() in C# named after another
            # language's builtin was silently discarded outright -- no same-file
            # edge, but also no raw_calls entry, so cross-file resolution never even
            # got a chance to try (#3381). A member call carries a receiver, so it
            # is not the ambiguous case the union guards against; letting it through
            # here while forcing tgt_nid = None below (same as the existing
            # receiver-typed defers just past this comment) means it can only ever
            # reach an edge through a guarded, receiver-typed resolver, never the
            # unguarded bare-name path a real god node would need.
            # A known PHP $this receiver resolves against its owning class's methods.
            _builtin_member_call = is_member_call and callee_name in _LANGUAGE_BUILTIN_GLOBALS
            php_builtin_self_call = False
            # A bare Python call through a parameter, own or captured, has an
            # unknown target: neither the same-file nor the cross-file lookup
            # may name one (#5418).
            _python_param_call = (
                python_param_shadowed is not None
                and not is_member_call
                and bool(callee_name)
                and python_param_shadowed(node, callee_name)
            )
            if (
                callee_name
                and not _python_param_call
                and (callee_name not in _LANGUAGE_BUILTIN_GLOBALS or _builtin_member_call)
                and not (
                    config.ts_module == "tree_sitter_python"
                    and not is_member_call
                    and _python_lambda_param_shadows(node, callee_name)
                )
            ):
                # Python member calls defer to receiver-based resolution unless the
                # receiver is known to stay in the current class. Falling back to a
                # bare method name for an unresolved/lowercase receiver (`d.get()` or
                # `self.store.get()`) can bind to an unrelated module function and
                # inflate it into a god node (#2417). Qualified class/module calls are
                # recovered later by _resolve_python_member_calls when the receiver
                # supplies enough evidence (#1446/#1883). Known recall trade (#2586):
                # a same-file `x = Thing(); x.method()` no longer gets an edge — it
                # came from the same evidence-free bare-name map and could bind wrong
                # under label collision; local-instantiation receiver typing is a
                # separate follow-up.
                # C#: ANY member call with a captured receiver defers to the
                # receiver-typed resolver — a bare method-name match ignores the
                # receiver's declared type and mis-binds to an unrelated same-named
                # method (#1609). The receiver may be lowercase (`_server.Save()`),
                # so this is broader than the capitalized/this-field Python rule.
                # A receiver with no capturable name (`run.Sequence.Apply()`,
                # `Make().Apply()`, `s.Items.Count()`) defers too: the bare-name
                # map would bind it to the caller's own same-named method. A typed
                # chain still resolves through `receiver_chain`; anything else
                # gets no edge.
                _csharp_defer = (
                    False
                )
                _python_defer = (
                    config.ts_module == "tree_sitter_python"
                    and is_member_call
                    and member_receiver not in {"self", "cls", "super"}
                )
                _java_defer = (
                    False
                )
                # Kotlin `x.m()` names a method of x's type. Picking whichever `m`
                # this file declares last bound `g.greet()` on a `Greeter` to one
                # implementer's `greet`; resolve through the type instead.
                _kotlin_member_defer = (
                    False
                )
                _swift_defer = (
                    False
                )
                # Lua: a colon call that was NOT rewritten to a table-qualified name
                # above (`obj:m()` on an unknown receiver) must not fall back to the
                # bare-name map, or `m` would bind to any unrelated top-level
                # function named `m`. Defer it to stay fail-closed (#3991).
                _lua_member_defer = (
                    False
                )
                # JS/TS: a member call whose receiver is not this/self (that
                # case is `self_receiver`, resolved below through the caller's
                # own class, unaffected here) must not fall back to the
                # bare-name map either, or a delegating wrapper of the form
                # `function appendFrame(e) { return history.appendFrame(e); }`
                # binds to itself: a false EXTRACTED self-loop, or to any other
                # same-named function in the file. Deferring sends it to
                # raw_calls, where the receiver's declared type (when TS gives
                # one) resolves it properly; an untyped receiver gets no edge
                # at all, matching every other language's member-call rule
                # here (#4598). The one exception is a call on the very
                # factory object the caller's own method hangs off (`store.get()`
                # inside `store.set = ...`): the receiver name reconstructs the
                # caller's own owner id exactly, so this is a genuine sibling
                # call, not a guess, and resolving it here (not through
                # raw_calls, which only sees whole-file state) keeps that
                # existing, already-scoped factory-object behavior intact.
                _js_factory_sibling_call = False
                if (
                    config.ts_module in (
                        "tree_sitter_javascript", "tree_sitter_typescript",
                    )
                    and is_member_call and member_receiver and ts_property_receiver is None
                ):
                    _owner = method_owner.get(caller_nid)
                    if _owner is not None and _make_id(
                        js_factory_scope.get(_owner, ""), member_receiver
                    ) == _owner:
                        _js_factory_sibling_call = True
                _js_member_defer = (
                    config.ts_module in (
                        "tree_sitter_javascript", "tree_sitter_typescript",
                    )
                    and is_member_call
                    and not self_receiver
                    and not _js_factory_sibling_call
                )
                # C++: `x.m()` / `x->m()` names a method of x's type, so the bare
                # name must not pick whichever `m` this file declares: through
                # `Base* b`, `b->draw()` bound to the file's `Derived::draw`.
                # Deferring sends it to _resolve_cpp_member_calls, which types x
                # from lexical bindings and class fields. Chains must defer even
                # when their root has no known type; bare-name matching is unsafe.
                _cpp_member_defer = (
                    False
                )
                if _python_defer or _java_defer or _csharp_defer or _kotlin_member_defer or _swift_defer or _js_member_defer or _cpp_member_defer or (_builtin_member_call and not php_builtin_self_call) or _lua_member_defer or is_scoped_call or (
                    is_member_call
                    and member_receiver
                    and (
                        member_receiver[:1].isupper()
                        or is_this_field_call
                    )
                ):
                    tgt_nid = None
                    if _kotlin_member_defer and not _builtin_member_call:
                        if kotlin_receiver_type:
                            owners = kotlin_types_by_label.get(kotlin_receiver_type, [])
                            if len(owners) == 1:
                                tgt_nid = kotlin_methods_by_owner.get((owners[0], callee_name))
                        elif kotlin_callable_counts.get(callee_name) == 1:
                            # Untyped receiver: the bare name, only when nothing else here shares it.
                            tgt_nid = label_to_nid.get(callee_name)
                else:
                    if config.ts_module in (
                        "tree_sitter_python", "tree_sitter_javascript", "tree_sitter_typescript",
                    ) and not is_member_call:
                        tgt_nid = None
                        # A function-local import shadows a same-named
                        # module-level function/class for the rest of this
                        # call's own lexical scope; neither the lexical-scope
                        # walk below nor the file-wide label fallback may
                        # name a target for it (#5421).
                        if not (
                            config.ts_module == "tree_sitter_python"
                            and _python_call_shadowed_by_local_import(node, callee_name, source)
                        ):
                            curr_scope = caller_nid
                            while curr_scope:
                                if curr_scope in lexical_nids_by_scope and callee_name in lexical_nids_by_scope[curr_scope]:
                                    tgt_nid = lexical_nids_by_scope[curr_scope][callee_name]
                                    break
                                curr_scope = scope_parents.get(curr_scope)
                            if not tgt_nid:
                                tgt_nid = label_to_nid.get(callee_name)
                        # A class-body call (`x = f()` beside `def f`) may still
                        # name the class's own method; a method body may not.
                        if (
                            config.ts_module == "tree_sitter_python"
                            and tgt_nid in method_owner
                            and method_owner[tgt_nid] != caller_nid
                        ):
                            tgt_nid = python_free_label_to_nid.get(callee_name)
                    elif self_receiver or (
                        config.ts_module == "tree_sitter_python"
                        and is_member_call
                        and member_receiver in ("self", "cls", "super")
                    ):
                        tgt_nid = _self_call_target(
                            caller_nid, callee_name.casefold() if php_builtin_self_call else callee_name,
                            self_receiver or member_receiver or "",
                            label_to_nid, scope_parents, method_owner, methods_by_owner,
                            _local_bases,
                            walk_bases=config.ts_module not in (
                                "tree_sitter_javascript", "tree_sitter_typescript",
                            ),
                            require_method_owner=php_builtin_self_call,
                        )
                        if php_builtin_self_call and tgt_nid not in method_owner:
                            tgt_nid = None
                    elif lexical_calls and not is_member_call:
                        tgt_nid = _lexical_call_target(
                            caller_nid, callee_name, label_to_nid,
                            method_owner, methods_by_owner, lexical_bases, class_parent,
                        )
                    elif _js_factory_sibling_call:
                        # Resolve straight off the caller's own owner rather
                        # than the file-wide bare-name map, which could still
                        # pick an unrelated same-named method elsewhere.
                        tgt_nid = methods_by_owner.get(
                            (method_owner.get(caller_nid), callee_name)
                        )
                    else:
                        tgt_nid = label_to_nid.get(callee_name)
                    # A qualified `new A.B.Foo()` whose bare name matches only a
                    # sourceless stub in this file would bind the call to the stub
                    # and never reach _resolve_csharp_qualified_calls, the one pass
                    # that can honour the namespace. Defer so it can.
                    if (
                        csharp_qualified_prefix
                        and tgt_nid
                        and not nid_to_sf.get(tgt_nid)
                    ):
                        tgt_nid = None
                    # `new X()` constructs a type, never a method that shares X's
                    # name (`static Bounds Bounds(..) => new Bounds(..)` on a type
                    # outside the corpus). Defer so the cross-file pass can look
                    # for the type itself.
                # A name-only reference can leave a source-less stub behind when
                # the target is outside the scanned corpus (for example,
                # ``HTTPException`` imported from FastAPI). It is useful for the
                # type/reference edge, but it is not a project-defined callable
                # and must not become a calls hub. Real definitions have a
                # source_file and continue through the normal call path.
                # The stub may also stand in for a real definition in another
                # file (an annotation elsewhere in this file created it), so the
                # call still goes to raw_calls for cross-file resolution, which
                # skips source-less candidates on its own (#3888).
                # C#: the name found one overload; the argument count picks
                # the one this call means, else the first declared (#4584).
                if tgt_nid in csharp_overload_peers:
                    peers = csharp_overload_peers[tgt_nid]
                    picked = _csharp_pick_overload(
                        peers,
                        _csharp_argc(node),
                    )
                    tgt_nid = (picked or peers[0])["id"]
                external_stub_target = bool(tgt_nid and not nid_to_sf.get(tgt_nid))
                if tgt_nid and not external_stub_target:
                    pair = (caller_nid, tgt_nid)
                    if preserve_call_sites or pair not in seen_call_pairs:
                        seen_call_pairs.add(pair)
                        line = node.start_point[0] + 1
                        edges.append({
                            "source": caller_nid,
                            "target": tgt_nid,
                            "relation": "calls",
                            "context": "call",
                            "confidence": "EXTRACTED",
                            "source_file": str_path,
                            "source_location": f"L{line}",
                            "weight": 1.0,
                        })
                elif callee_name and (not tgt_nid or external_stub_target):
                    # In Python, if an unqualified call names a local non-callable variable or parameter,
                    # do NOT append it to raw_calls (#3405 Part 3/4).
                    is_py_local_data = (
                        config.ts_module == "tree_sitter_python"
                        and not is_member_call
                        and callee_name in (local_bound_names.get(caller_nid, frozenset()) | extra_locals)
                    )
                    # Shadowed by a function-local import, with a same-named
                    # definition elsewhere in this very file: that same-file
                    # twin cannot be the target, but nothing here knows the
                    # import's own, so the call is dropped rather than risk
                    # the global cross-file pass falling back to the twin's
                    # label by coincidence (#5421). A callee with no same-file
                    # twin has nothing to wrongly fall back to, so it is left
                    # to resolve normally (including through a nearer import
                    # that does name a real cross-file target, #5418).
                    is_py_import_shadowed = (
                        config.ts_module == "tree_sitter_python"
                        and not is_member_call
                        and callee_name in label_to_nid
                        and _python_call_shadowed_by_local_import(node, callee_name, source)
                    )
                    if not is_py_local_data and not is_py_import_shadowed:
                        # Callee not in this file — save for cross-file resolution in extract()
                        rc_entry = {
                            "caller_nid": caller_nid,
                            "callee": callee_name,
                            "is_member_call": is_member_call,
                            "source_file": str_path,
                            "source_location": f"L{node.start_point[0] + 1}",
                            "receiver": swift_receiver or member_receiver,
                        }
                        if config.ts_module in (
                            "tree_sitter_javascript", "tree_sitter_typescript",
                        ) and is_member_call:
                            rc_entry["_js_receiver_shadowed"] = bool(
                                member_receiver and _js_receiver_binding_scope(
                                    node, member_receiver, source, js_receiver_bindings,
                                )
                            )
                            rc_entry["_js_construct"] = node.type == "new_expression"
                            if ts_property_receiver is not None:
                                rc_entry["_ts_property_receiver"] = list(ts_property_receiver)
                        if python_receiver_shadowed is not None and is_member_call:
                            rc_entry["_python_receiver_shadowed"] = python_receiver_shadowed(
                                node, member_receiver or ""
                            )
                        # Python `self.X.m()`: stamp X's class when the
                        # enclosing class bound it to exactly one (#2860).
                        if config.ts_module == "tree_sitter_python" and is_member_call:
                            _fn = node.child_by_field_name("function")
                            _recv = _fn.child_by_field_name("object") if _fn is not None else None
                            _fields = python_attr_types.get(method_owner.get(caller_nid, ""), {})
                            _attr_type = _fields.get(_python_self_attr(_recv, source) or "")
                            if _attr_type:
                                rc_entry["_python_self_attr_type"] = _attr_type
                        # This file already named the callee as a type it does
                        # not define, so extract() binds it cross-file only with
                        # import or namespace evidence (#3888).
                        if external_stub_target:
                            rc_entry["via_stub"] = True
                        # Ruby: attach the receiver's inferred type from the method's
                        # local `var = Const.new` bindings, when unambiguously known.
                        # Python: the same, from typed parameters and locals.
                        if member_receiver and config.ts_module == "tree_sitter_python":
                            _py_type = python_var_types.get(caller_nid, {}).get(member_receiver)
                            if _py_type:
                                rc_entry["receiver_type"] = _py_type
                            elif member_receiver in python_factory_bindings.get(caller_nid, {}):
                                rc_entry["_python_receiver_factory"] = python_factory_bindings[caller_nid][member_receiver]
                            elif member_receiver in python_fixture_params.get(caller_nid, ()):
                                # A fixture parameter: typed by the resolver from the
                                # fixture pytest would pick for it.
                                rc_entry["_python_fixture_param"] = True
                            elif member_receiver in python_module_instances:
                                class_name, shadowed = python_module_instances[member_receiver]
                                if not shadowed(node, member_receiver):
                                    rc_entry["receiver_type"] = class_name
                                    rc_entry["_python_module_instance"] = True
                        if config.ts_module == "tree_sitter_python":
                            rc_entry["_python_call_site"] = [node.start_byte, node.end_byte]
                        # `super(Cls, obj).m()` starts the MRO after Cls, not after the
                        # caller's class; only bare `super()` may walk the caller's bases.
                        if member_receiver == "super" and config.ts_module == "tree_sitter_python":
                            _sfn = node.child_by_field_name("function")
                            _sobj = _sfn.child_by_field_name("object") if _sfn is not None else None
                            _sargs = _sobj.child_by_field_name("arguments") if _sobj is not None else None
                            if _sargs is not None and any(c.is_named for c in _sargs.children):
                                rc_entry["_python_super_args"] = True
                        # TS/JS `this.x.m()`: the receiver is a field of the caller's
                        # own class, which the per-class field table types.
                        if is_this_field_call and config.ts_module in (
                            "tree_sitter_javascript", "tree_sitter_typescript",
                        ):
                            rc_entry["ts_this_field"] = True
                            if _ts_in_static_method(node):
                                rc_entry["ts_static_this"] = True
                        # Tag the C++ raw_call's language so the cross-file C++ resolver
                        # claims it unambiguously: a `.h` file routes to extract_cpp or
                        # extract_objc by content, and both resolvers see `.h` in their
                        # suffix sets, so a source_file suffix alone can't separate them.
                        # PHP: separate a scoped class call (`Helper::m()`, source-
                        # qualified) from an instance member call (`$g->m()`), whose
                        # receiver is a variable the resolver must type through the
                        # per-file table instead of reading it as a class name.
                        # C#: tag the raw_call so _resolve_csharp_member_calls claims
                        # it, and stamp the receiver's type from the method's SCOPED
                        # bindings by the call's byte offset (#1609, per-method since
                        # #2299, position-aware since #2472). `this.field.M()` is
                        # covered too: member_receiver is the bare field name, and
                        # class fields/properties are the base scope.
                        # Kotlin fully-qualified call (#2550): the dotted prefix +
                        # lang tag let _resolve_kotlin_qualified_calls claim it.
                        if kotlin_qualified_prefix:
                            rc_entry["lang"] = "kotlin"
                            rc_entry["qualified_prefix"] = kotlin_qualified_prefix
                        # Kotlin object/class-qualified member call (#1698): the
                        # receiver + lang tag let _resolve_kotlin_member_calls
                        # claim it once the in-file bare-name lookup above (the
                        # only reason a real definition reaches raw_calls at
                        # all) has already failed.
                        if kotlin_object_receiver:
                            rc_entry["lang"] = "kotlin"
                            rc_entry["kotlin_object_receiver"] = kotlin_object_receiver
                        if kotlin_receiver_type:
                            rc_entry["lang"] = "kotlin"
                            rc_entry["kotlin_receiver_type"] = kotlin_receiver_type
                        raw_calls.append(rc_entry)

            # Indirect dispatch: a function passed BY NAME as a call argument
            # (executor.submit(fn), Thread(target=fn), map(fn, xs)) is a real dependency
            # the callee-only scan above can't see. Emit it as a distinct `indirect_call`
            # relation so strict `calls` queries stay precise while affected/blast-radius
            # picks up the edge. Python only for now; dispatch via dict literals, getattr
            # or decorators lives in other AST nodes and is left to a follow-up.
            #
            # Emission is general across call targets (no submit/map/Thread allow-list):
            # the value is catching a callback passed to ANY function. Two guards keep
            # it sound — without them an identifier merely matching a node label produced
            # false edges for the idiomatic shadow case and for plain data variables:
            #   1. SHADOWING — skip an argument that is a parameter or local binding of
            #      the enclosing function; it names a local value, not the module fn.
            #   2. CALLABLE TARGET — resolve only to a function / method / class def, so
            #      `process(config)` can't point at a same-named non-callable node.
            if config.ts_module == "tree_sitter_python":
                args_node = node.child_by_field_name("arguments")
                if args_node is not None:
                    enclosing_locals = local_bound_names.get(caller_nid, frozenset()) | extra_locals
                    for arg in args_node.children:
                        if arg.type == "identifier":
                            _emit_indirect_ref(arg, caller_nid, enclosing_locals, "argument")
                        elif arg.type == "keyword_argument":
                            _emit_indirect_ref(
                                arg.child_by_field_name("value"),
                                caller_nid, enclosing_locals, "argument")
                # Reflective dispatch: getattr(obj, "handler") names a callable by
                # string literal (#1566 slice 3). The string is an ATTRIBUTE name, not
                # an identifier binding, so it is never shadowed by a param/local — it
                # resolves straight to the callable, bypassing the identifier shadow
                # guard. A dynamic name (getattr(obj, name)) is unresolvable → no edge.
                getattr_ref = _getattr_ref_name(node)
                if getattr_ref is not None:
                    ref_name, loc = getattr_ref
                    _emit_indirect_by_name(ref_name, loc, caller_nid, "getattr")
            elif config.ts_module in ("tree_sitter_javascript", "tree_sitter_typescript"):
                # JS/TS: a callback passed by name (`arr.map(fn)`, `setTimeout(fn)`,
                # `el.addEventListener("x", fn)`). Positional identifier args only —
                # inline arrows/function expressions are direct definitions, not a
                # by-name reference. No keyword args in JS (named args are objects,
                # handled by the collection pass).
                args_node = node.child_by_field_name("arguments")
                if args_node is not None:
                    enclosing_locals = local_bound_names.get(caller_nid, frozenset()) | extra_locals
                    for arg in args_node.children:
                        if arg.type == "identifier":
                            _emit_indirect_ref(arg, caller_nid, enclosing_locals, "argument")

            # Helper function calls: config('foo.bar') → uses_config edge to "foo"
            if (callee_name and callee_name in config.helper_fn_names):
                args_node = node.child_by_field_name("arguments")
                first_key: str | None = None
                if args_node:
                    for arg in args_node.children:
                        if arg.type != "argument":
                            continue
                        for inner in arg.children:
                            if inner.type == "string":
                                for sc in inner.children:
                                    if sc.type == "string_content":
                                        first_key = _read_text(sc, source)
                                        break
                                break
                        if first_key:
                            break
                if first_key:
                    segment = first_key.split(".")[0]
                    tgt_nid = (label_to_nid_ci.get(segment.lower())
                               or label_to_nid_ci.get(f"{segment}.php".lower()))
                    if tgt_nid and tgt_nid != caller_nid:
                        relation = f"uses_{callee_name}"
                        pair3 = (caller_nid, tgt_nid, relation)
                        if pair3 not in seen_helper_ref_pairs:
                            seen_helper_ref_pairs.add(pair3)
                            line = node.start_point[0] + 1
                            edges.append({
                                "source": caller_nid,
                                "target": tgt_nid,
                                "relation": relation,
                                "confidence": "EXTRACTED",
                                "confidence_score": 1.0,
                                "source_file": str_path,
                                "source_location": f"L{line}",
                                "weight": 1.0,
                            })

            # Service container bindings: $this->app->bind(Foo::class, Bar::class)
            if (node.type == "member_call_expression"
                    and callee_name
                    and callee_name in config.container_bind_methods):
                args_node = node.child_by_field_name("arguments")
                class_args: list[str] = []
                if args_node:
                    for arg in args_node.children:
                        if arg.type != "argument":
                            continue
                        for inner in arg.children:
                            if inner.type == "class_constant_access_expression":
                                cls = _php_class_const_scope(inner)
                                if cls:
                                    class_args.append(cls)
                                break
                        if len(class_args) >= 2:
                            break
                if len(class_args) == 2:
                    contract_name, impl_name = class_args
                    contract_nid = label_to_nid_ci.get(contract_name.lower())
                    impl_nid = label_to_nid_ci.get(impl_name.lower())
                    if contract_nid and impl_nid and contract_nid != impl_nid:
                        pair3 = (contract_nid, impl_nid, "bound_to")
                        if pair3 not in seen_bind_pairs:
                            seen_bind_pairs.add(pair3)
                            line = node.start_point[0] + 1
                            edges.append({
                                "source": contract_nid,
                                "target": impl_nid,
                                "relation": "bound_to",
                                "confidence": "EXTRACTED",
                                "confidence_score": 1.0,
                                "source_file": str_path,
                                "source_location": f"L{line}",
                                "weight": 1.0,
                            })

        # Static property access: Foo::$bar → uses_static_prop edge
        if node.type in config.static_prop_types:
            scope_node = node.child_by_field_name("scope")
            if scope_node is None:
                for child in node.children:
                    if child.is_named and child.type in ("name", "qualified_name", "identifier"):
                        scope_node = child
                        break
            if scope_node is not None:
                class_name = _read_text(scope_node, source)
                tgt_nid = label_to_nid_ci.get(class_name.lower())
                if tgt_nid and tgt_nid != caller_nid:
                    pair3 = (caller_nid, tgt_nid, "uses_static_prop")
                    if pair3 not in seen_static_ref_pairs:
                        seen_static_ref_pairs.add(pair3)
                        line = node.start_point[0] + 1
                        edges.append({
                            "source": caller_nid,
                            "target": tgt_nid,
                            "relation": "uses_static_prop",
                            "confidence": "EXTRACTED",
                            "confidence_score": 1.0,
                            "source_file": str_path,
                            "source_location": f"L{line}",
                            "weight": 1.0,
                        })

        # PHP class constant access: Foo::BAR → references_constant edge

        # Dispatch tables (#1566): a function listed as a value in a dict/list/set/
        # tuple literal inside this body is an indirect dependency of the enclosing
        # function. Reuses the shared resolve-and-emit guard (callable-target-only,
        # not shadowed by a param/local, cross-file deferral).
        if config.ts_module == "tree_sitter_python" and node.type in (
            "dictionary", "list", "set", "tuple"
        ):
            enclosing_locals = local_bound_names.get(caller_nid, frozenset()) | extra_locals
            for ident in _python_dispatch_value_idents(node):
                _emit_indirect_ref(ident, caller_nid, enclosing_locals, "collection")
            for attr in _python_dispatch_value_attrs(node):
                _emit_indirect_member_ref(attr, caller_nid, enclosing_locals, "collection")
        elif config.ts_module in ("tree_sitter_javascript", "tree_sitter_typescript") \
                and node.type in ("object", "array"):
            enclosing_locals = local_bound_names.get(caller_nid, frozenset()) | extra_locals
            for ident in _js_dispatch_value_idents(node):
                _emit_indirect_ref(ident, caller_nid, enclosing_locals, "collection")

        # Assignment / return references (#1566 slice 2): a function bound to a name
        # (cb = handler) or returned from a factory (return handler) is an indirect
        # dependency of the enclosing function. The VALUE side only -- the assignment
        # TARGET is a new local binding, not a reference -- so the shared shadow guard
        # still holds (a param/local named on the RHS is the local, not the module fn).
        if config.ts_module == "tree_sitter_python" and node.type == "assignment":
            enclosing_locals = local_bound_names.get(caller_nid, frozenset()) | extra_locals
            for ident in _python_ref_value_idents(node.child_by_field_name("right")):
                _emit_indirect_ref(ident, caller_nid, enclosing_locals, "assignment")
        elif config.ts_module == "tree_sitter_python" and node.type == "return_statement":
            enclosing_locals = local_bound_names.get(caller_nid, frozenset()) | extra_locals
            value = next((c for c in node.children if c.is_named), None)
            for ident in _python_ref_value_idents(value):
                _emit_indirect_ref(ident, caller_nid, enclosing_locals, "return")

        # `catch (e)` binds through the clause's own `parameter` field, never a
        # variable_declarator, so `_js_local_bound_names` never sees it: a one-letter
        # binding passed on as a call argument in the handler read as a by-name
        # reference to a same-named callable elsewhere in the corpus (minified bundles
        # supply one for nearly every letter). The binding is scoped to the clause, so
        # fold it into extra_locals for that subtree only — same shape as the untracked
        # closure fold above (#2241) — leaving references outside the block resolvable.
        if (
            config.ts_module in ("tree_sitter_javascript", "tree_sitter_typescript")
            and node.type == "catch_clause"
        ):
            param = node.child_by_field_name("parameter")  # absent for ES2019 `catch {}`
            if param is not None:
                caught: set[str] = set()
                _js_collect_pattern_idents(param, source, caught)
                extra_locals = extra_locals | frozenset(caught)

        # `let`/`const` are block-scoped, unlike `var` (function-scoped,
        # hoisted) -- _js_local_bound_names only tracks var into the
        # function-wide set now, so a name declared directly in a
        # statement_block or a C-style for loop's own initializer must be
        # folded into extra_locals for exactly that block/loop's subtree, or
        # a same-named module callable referenced outside it is wrongly
        # treated as shadowed everywhere in the function (#2822).
        if (
            config.ts_module in ("tree_sitter_javascript", "tree_sitter_typescript")
            and node.type in ("statement_block", "for_statement")
        ):
            block_locals = _js_direct_lexical_names(node, source)
            if block_locals:
                extra_locals = extra_locals | block_locals

        # `for (const entry of xs)` / `for (const {k} of xs)`: the loop
        # binding is the `left` pattern, not wrapped in a variable_declarator,
        # and is scoped to the whole loop (condition and body), never the
        # enclosing function (#2822) -- folding it here regardless of
        # var/let/const is harmless for the var case, already covered by the
        # function-wide set.
        if (
            config.ts_module in ("tree_sitter_javascript", "tree_sitter_typescript")
            and node.type == "for_in_statement"
        ):
            left = node.child_by_field_name("left")
            if left is not None:
                loop_locals: set[str] = set()
                _js_collect_pattern_idents(left, source, loop_locals)
                if loop_locals:
                    extra_locals = extra_locals | frozenset(loop_locals)

        for child in node.children:
            walk_calls(child, caller_nid, receiver_types, extra_locals)

    # Python: type `self.X` per class from the bindings in its methods so
    # `self.X.m()` can resolve corpus-side (#2860). Conflicting or untypable
    # bindings poison the field to None.
    python_attr_types: dict[str, dict[str, str | None]] = {}
    python_factory_bindings: dict[str, dict[str, list[int]]] = {}
    if config.ts_module == "tree_sitter_python":
        for caller_nid, body_node in function_bodies:
            factories: dict[str, list[int]] = {}
            python_var_types[caller_nid] = _python_local_class_bindings(
                body_node, source, factory_bindings=factories,
            )
            python_factory_bindings[caller_nid] = factories
            if caller_nid in method_owner:
                fields = python_attr_types.setdefault(method_owner[caller_nid], {})
                for attr, type_name in _python_self_attr_bindings(
                    body_node, source, python_var_types[caller_nid],
                ):
                    fields[attr] = type_name if fields.get(attr, type_name) == type_name else None


    if config.ts_module == "tree_sitter_python":
        _py_node_by_id = {n["id"]: n for n in nodes}
        _py_test_module = _python_is_test_module(str_path)
        for caller_nid, body_node in function_bodies:
            func = getattr(body_node, "parent", None)
            if func is None or func.type != "function_definition":
                continue
            return_class = _python_class_ref(func.child_by_field_name("return_type"), source)
            if caller_nid in _py_node_by_id and return_class:
                _py_node_by_id[caller_nid]["_py_return_type"] = return_class
            if caller_nid in _py_node_by_id and _python_is_property(func, source):
                _py_node_by_id[caller_nid]["_py_property"] = True
            if not _py_test_module:
                continue
            is_fixture = _python_is_pytest_fixture(func, source)
            if is_fixture and caller_nid in _py_node_by_id:
                _py_node_by_id[caller_nid]["_py_fixture"] = _python_fixture_type(
                    func, source, python_var_types[caller_nid]
                )
            name_n = func.child_by_field_name("name")
            if is_fixture or (name_n is not None and _read_text(name_n, source).startswith("test")):
                python_fixture_params[caller_nid] = _python_untouched_params(func, source)

    # C++: build the per-file `var -> ClassName` table from local declarations in
    # every function body so the cross-file member-call pass can type a receiver
    # (#1547). File-scoped (not per-body): a later body's `Foo f;` doesn't clobber
    # an earlier binding (`var not in table`), keeping resolution conservative.
    cpp_local_bindings: dict[str, dict[str, list[tuple[int, int, str, str, str, bool]]]] = {}
    cpp_unknown_fields: dict[str, set[str]] = {}

    # Swift: type local `let x = Type()` / `let x = Type.shared` bindings inside
    # method bodies so `x.method()` on a later line resolves — class-level
    # properties are typed in the walk, but method-body locals were not (#1604).

    # JS/TS: bodies already walked with their own caller_nid (const-assigned
    # arrows, methods). An INLINE/returned arrow or function-expression that is
    # NOT separately tracked (e.g. `return () => svc.doThing()`) is otherwise
    # skipped at the arrow boundary in walk_calls, losing its calls — so let
    # walk_calls descend into such untracked closures with the enclosing caller
    # (#1630 Pattern B). Guarding on the tracked set prevents double-walking.
    _tracked_body_ids.update(b for _, b in function_bodies)

    # Body ids are unique (one language per file), so the Java (flat) and C#
    # (scoped, #2472) per-method receiver tables merge without collision — the
    # stamp site branches on language to read the matching shape.
    receiver_types_by_body = {**java_receiver_types, **csharp_receiver_types}
    for caller_nid, body_node in function_bodies:
        walk_calls(
            body_node,
            caller_nid,
            receiver_types_by_body.get(id(body_node)),
            frozenset(closure_locals_by_body.get(id(body_node), ()))
            | frozenset(java_local_names_by_body.get(id(body_node), ())),
        )

    # #1356: walk property/field initializers (collected above). walk_calls
    # self-guards against re-entering function bodies and dedups via
    # seen_call_pairs, so a closure inside an initializer is not double-walked.
    for owner_nid, init_node in initializer_nodes:
        walk_calls(init_node, owner_nid)

    # ── Event listener pass ───────────────────────────────────────────────────
    seen_listen_pairs: set[tuple[str, str]] = set()
    for event_name, listener_name, line in pending_listen_edges:
        event_nid = label_to_nid_ci.get(event_name.lower())
        listener_nid = label_to_nid_ci.get(listener_name.lower())
        if not event_nid or not listener_nid or event_nid == listener_nid:
            continue
        pair2 = (event_nid, listener_nid)
        if pair2 in seen_listen_pairs:
            continue
        seen_listen_pairs.add(pair2)
        edges.append({
            "source": event_nid,
            "target": listener_nid,
            "relation": "listened_by",
            "confidence": "EXTRACTED",
            "confidence_score": 1.0,
            "source_file": str_path,
            "source_location": f"L{line}",
            "weight": 1.0,
        })

    # ── Module-level dispatch tables (#1566) ──────────────────────────────────
    # A function listed as a value in a TOP-LEVEL dict/list/set/tuple literal (a
    # route / handler registry) is an indirect dependency of the file. Attributed
    # to the file node. Function and class bodies are walked above, so this scan
    # stops at their boundaries — it must not re-attribute a method's local table
    # to the file, and class-attribute tables are a later refinement.
    if config.ts_module == "tree_sitter_python":
        module_bound = _python_module_bound_names(root, source)

        def _scan_module_dispatch(n) -> None:
            if n.type in ("function_definition", "class_definition"):
                return
            if n.type in ("dictionary", "list", "set", "tuple"):
                for ident in _python_dispatch_value_idents(n):
                    _emit_indirect_ref(ident, file_nid, module_bound, "collection")
                for attr in _python_dispatch_value_attrs(n):
                    _emit_indirect_member_ref(attr, file_nid, module_bound, "collection")
            elif n.type == "assignment":
                # Module-level alias / re-export: CALLBACK = handler
                for ident in _python_ref_value_idents(n.child_by_field_name("right")):
                    _emit_indirect_ref(ident, file_nid, module_bound, "assignment")
            elif n.type == "call":
                # Module-level reflective dispatch: HANDLER = getattr(mod, "handler")
                # (#1566 slice 3). Attributed to the file node, like a module table.
                getattr_ref = _getattr_ref_name(n)
                if getattr_ref is not None:
                    ref_name, loc = getattr_ref
                    _emit_indirect_by_name(ref_name, loc, file_nid, "getattr")
            for c in n.children:
                _scan_module_dispatch(c)

        _scan_module_dispatch(root)
    elif config.ts_module in ("tree_sitter_javascript", "tree_sitter_typescript"):
        js_module_bound = _js_module_bound_names(root, source)

        def _scan_js_module_dispatch(n) -> None:
            if n.type in _JS_SCOPE_BOUNDARY:
                return  # function / class bodies are walked separately
            if n.type in ("object", "array"):
                for ident in _js_dispatch_value_idents(n):
                    _emit_indirect_ref(ident, file_nid, js_module_bound, "collection")
            elif n.type in ("call_expression", "new_expression"):
                # Module-level callback registration is idiomatic in JS — Express
                # routes (`app.get("/", handler)`), event wiring (`emitter.on("e",
                # handler)`), `setTimeout(fn)`. Capture identifier args as indirect
                # refs of the file (inline arrows are direct defs, not by-name refs).
                margs = n.child_by_field_name("arguments")
                if margs is not None:
                    for marg in margs.children:
                        if marg.type == "identifier":
                            _emit_indirect_ref(marg, file_nid, js_module_bound, "argument")
            for c in n.children:
                _scan_js_module_dispatch(c)

        _scan_js_module_dispatch(root)

    # ── Clean edges ───────────────────────────────────────────────────────────
    valid_ids = seen_ids
    clean_edges = []
    # Byte-identical duplicates collapse to one edge (#3251): a signature that
    # annotates the same type twice (``def f(a: Path, b: Path)``) is ONE
    # reference relationship at one location, but the per-occurrence emission
    # loops above append it once per annotation — in every language block, since
    # neither add_edge nor the raw appends de-duplicate. The copies carry zero
    # information (build's dedup drops them anyway) and their only observable
    # effect is tripping diagnose_extraction's exact_duplicate_edges health
    # warning. Only edges whose ENTIRE payload is identical collapse; any
    # differing field (source_location, context, metadata, …) keeps both.
    _seen_edge_payloads: set[str] = set()
    for edge in edges:
        src, tgt = edge["source"], edge["target"]
        if src in valid_ids and (tgt in valid_ids or edge["relation"] in ("imports", "imports_from", "re_exports")):
            payload = json.dumps(edge, sort_keys=True, default=str)
            if payload in _seen_edge_payloads:
                continue
            _seen_edge_payloads.add(payload)
            clean_edges.append(edge)

    # Ruby mixins were collected during the node walk (before raw_calls existed);
    # fold them in so the cross-file resolver sees them (#1668).
    if _ruby_mixin_calls:
        raw_calls.extend(_ruby_mixin_calls)
    if config.ts_module == "tree_sitter_python":
        raw_calls.extend(_python_property_reads(
            function_bodies, source, str_path, python_var_types, python_attr_types, method_owner,
        ))
    raw_calls.extend(csharp_ctor_records)
    result = {"nodes": nodes, "edges": clean_edges, "raw_calls": raw_calls}
    # Export the per-file field->type tables for the corpus member-call
    # resolvers (#3151): a field declared on a superclass in ANOTHER file can
    # only be typed once the whole graph is visible. Keyed by class label +
    # source_file, never by node id - ids are rewritten by the #1529 remap
    # passes and the cache portability rewrite, which is exactly how the
    # id-keyed ObjC table went stale (#3150).
    _field_table_export = [
        {"lang": _lang, "class_label": _n.get("label"),
         "source_file": _n.get("source_file"), "fields": dict(_tbl),
         "type_path": type_paths.get(_cls),
         "namespace": (_n.get("metadata") or {}).get("namespace", "")}
        for _lang, _tables in (
            ("java", java_field_types),
            ("java_static", java_static_field_types),
            ("csharp", csharp_field_types),
            ("csharp_returns", csharp_method_returns),
        )
        for _cls, _tbl in _tables.items()
        if _tbl
        for _n in (next((x for x in nodes if x["id"] == _cls), None),)
        if _n is not None and _n.get("label")
    ]
    if _field_table_export:
        result["member_field_tables"] = _field_table_export
    for _n in nodes:
        if java_return_types.get(_n["id"]):
            _n["_java_ret"] = java_return_types[_n["id"]]
    # #2551: the parser recovered from syntax errors, so extraction may be
    # partial (in the worst case, nothing but the file node). Record the first
    # error's line so extract() can warn instead of reporting silent success.
    # Rides on the result dict, so it survives the per-file AST cache.
    if root.has_error:
        _multiline = _has_multiline_error(root)
        result["parse_errors"] = {
            "first_error_line": _first_parse_error_line(root),
            "multiline_error": _multiline,
        }
        if _multiline:
            # Report the region the warning gate selected on, not an earlier
            # fully-recovered one that would send the reader elsewhere (#4711).
            result["parse_errors"]["lossy_error_line"] = _first_multiline_error_line(root)
    # Kotlin (#2526/#2550): the declared package qualifies every node in the
    # file; the import-target and qualified-call resolvers key their per-package
    # symbol indexes off it.
    if callable_def_nids:
        # Mark function / method / class defs with a `_callable` attribute so the
        # cross-file indirect_call pass can resolve a by-name callback only to a real
        # callable (never a same-named data symbol). A marker rides on the node dict
        # and survives the id-remap / disambiguation passes in extract(); a pre-remap
        # id set would go stale and silently drop every cross-file indirect edge when
        # ids are relativized (#1566 regression). Stripped before output, like origin_file.
        for n in nodes:
            if n["id"] in cpp_qualified_names:
                n["_cpp_qualified"] = cpp_qualified_names[n["id"]]
            if n["id"] in callable_def_nids:
                n["_callable"] = True
                if n["id"] in callable_class_nids:
                    # Class def: callable only via constructor. The indirect_call
                    # guard excludes these to avoid false edges (#2137).
                    n["_callable_class"] = True
    if swift_extensions:
        result["swift_extensions"] = swift_extensions
    # TS/JS: augment the constructor-injection type table with local `new`
    # bindings and type-annotated parameters, so `const s = new Svc(); s.m()` and
    # a call on a typed param (incl. inside a closure) resolve (#1630). The
    # constructor-injection entries are populated during the walk above and win on
    # a name clash (first-binding-wins in the helper).
    # Class fields go on their class node (`_ts_fields`), never into the
    # file-wide name table: `this.x` reads the caller's class and its bases, which
    # may live in files a changed-files rebuild does not re-extract.
    ts_field_types: dict[str, dict[str, str]] = {}
    if config.ts_module in ("tree_sitter_javascript", "tree_sitter_typescript"):
        _ts_receiver_type_table(root, source, type_table, ts_field_types)
        _ts_mark_public_twins(root, source, result)
        _ts_attach_class_fields(result, ts_field_types, str_path)
    if type_table:
        if config.ts_module in ("tree_sitter_javascript", "tree_sitter_typescript"):
            result["ts_type_table"] = {"path": str_path, "table": type_table}
    return result


def _ts_mark_public_twins(root, source: bytes, result: dict) -> None:
    """Mark the member nodes that stand for both a public `name` and `#name`.

    A class's `foo` and `#foo` get one node id (ids drop `#`), labeled after
    whichever is declared first, and a public property (`newResponse = () => ..`)
    has no node of its own, so it shares the `#newResponse()` node. A call
    written `c.foo()` may only reach that node when the class really declares a
    public `foo`; with `#foo` alone the public `foo` comes from somewhere else (a
    base class), and the node is not its target. The mark lives on the node so
    a changed-files rebuild, which reads unchanged files from graph.json, sees it.
    """
    shared: dict[str, set[str]] = {}
    stack = [root]
    while stack:
        n = stack.pop()
        if n.type == "class_body" and n.parent is not None:
            cls = n.parent.child_by_field_name("name")
            public: set[str] = set()
            private: set[str] = set()
            for member in n.named_children:
                if member.type not in ("method_definition", "public_field_definition", "field_definition"):
                    continue
                name = member.child_by_field_name("name") or member.child_by_field_name("property")
                if name is None:
                    continue
                text = _read_text(name, source)
                if name.type == "private_property_identifier":
                    private.add(text.lstrip("#"))
                elif name.type == "property_identifier":
                    public.add(text)
            if cls is not None and public & private:
                shared.setdefault(_read_text(cls, source), set()).update(public & private)
        stack.extend(n.children)
    if not shared:
        return
    labels = {n["id"]: n.get("label", "") for n in result.get("nodes", [])}
    marked = {
        e["target"]
        for e in result.get("edges", [])
        if e.get("relation") == "method"
        and str(labels.get(e["target"], "")).strip("()").lstrip(".").lstrip("#")
        in shared.get(str(labels.get(e["source"], "")), set())
    }
    for n in result.get("nodes", []):
        if n["id"] in marked:
            n["_ts_public_twin"] = True


def _python_decorator_name(deco_node, source: bytes) -> str | None:
    """Return the head symbol of a Python `decorator` node.

    The Python twin of `_ts_decorator_name`, differing only in grammar node
    names: `@traced` -> the identifier; `@retry(times=3)` -> the `function` of
    the `call`; `@app.route("/")` / `@mod.deco` -> the `attribute` (the symbol
    itself, not the module alias it is reached through).
    """
    for child in deco_node.children:
        if not child.is_named:
            continue
        target = child
        if target.type == "call":
            target = target.child_by_field_name("function") or target
        if target.type == "attribute":
            attr = target.child_by_field_name("attribute")
            return _read_text(attr, source) if attr else None
        if target.type == "identifier":
            return _read_text(target, source)
        return None
    return None


def _ts_decorator_target_name(expr, source: bytes) -> str | None:
    """The symbol a decorator expression applies: the outermost call's name.

    `f` -> f; `f()` / `x.f()` -> f; `@Component({...})` -> Component. A
    parenthesized decorator is unwrapped first. tree-sitter-typescript 0.23.2
    cannot parse a call chain in decorator position (`@(Link().toMany())`): it
    wraps `Link().` in an ERROR and parses `toMany()` as a SIBLING of the ERROR
    inside the parentheses. The applied decorator is still that outermost call,
    which is the last named call child, never the one buried in the ERROR
    (#4711). Without this the whole parenthesized decorator contributed no edge,
    though most of its expression parsed.
    """
    if expr is None:
        return None
    if expr.type == "parenthesized_expression":
        calls = [c for c in expr.named_children if c.type == "call_expression"]
        if calls:
            return _ts_decorator_target_name(calls[-1], source)
        # A recovered non-call expression (an invalid `@(A, B)` sequence lands
        # here as ERROR + `B`) is not a decorator name: do not guess one.
        if any(c.type == "ERROR" for c in expr.named_children):
            return None
        named = [c for c in expr.named_children if c.type != "ERROR"]
        return _ts_decorator_target_name(named[0], source) if named else None
    if expr.type == "call_expression":
        fn = expr.child_by_field_name("function")
        if fn is None:
            return None
        if fn.type == "member_expression":
            prop = fn.child_by_field_name("property")
            return _read_text(prop, source) if prop else None
        if fn.type == "identifier":
            return _read_text(fn, source)
        return None
    if expr.type == "member_expression":
        prop = expr.child_by_field_name("property")
        return _read_text(prop, source) if prop else None
    if expr.type == "identifier":
        return _read_text(expr, source)
    return None


def _ts_decorator_name(deco_node, source: bytes) -> str | None:
    """Return the head symbol of a TS `decorator` node.

    `@Injectable` -> the identifier; `@Component({...})` / `@Input()` -> the
    `function` of the call_expression; `@ng.Component()` / `@core.Injectable` ->
    the `property` of the member_expression (the imported symbol, not the
    namespace alias); `@(Link().toMany())` -> the outermost call, `toMany`.
    """
    for child in deco_node.children:
        if not child.is_named:
            continue
        return _ts_decorator_target_name(child, source)
    return None


def _ts_method_name(method_node, source: bytes) -> str | None:
    """Name of a `method_definition`, matching the id the function-types branch
    builds (`_make_id(class_nid, name)`)."""
    name_node = method_node.child_by_field_name("name")
    return _read_text(name_node, source) if name_node else None


def _ts_descendant_decorators(node) -> list:
    """Collect `decorator` nodes under `node` (e.g. parameter decorators inside a
    method's formal_parameters, or a field's own decorator), without crossing into
    a nested class or a nested method, which own their own decorators."""
    out: list = []

    def rec(n, top: bool) -> None:
        for child in n.children:
            ct = child.type
            if ct == "decorator":
                out.append(child)
            elif ct in ("class_declaration", "abstract_class_declaration"):
                continue
            elif ct == "method_definition" and not top:
                continue
            else:
                rec(child, False)

    rec(node, True)
    return out


def _ts_emit_decorator_edges(class_node, class_nid: str, stem: str, source: bytes,
                             ensure_named_node, add_edge) -> None:
    """Emit `references` edges (context="decorator") from a class and its members
    to the symbols of the TS decorators applied to them.

    Decorators only occur on classes, class members, and parameters, so a single
    pass over the class declaration covers them. Members that are graph nodes
    (methods, incl. the constructor) own their decorators and their parameter
    decorators; members that are not nodes (fields, parameters) attribute to the
    enclosing class. Targets go through `ensure_named_node`, so a decorator
    imported from another module (the common case — `@Component` from
    `@angular/core`) becomes a sourceless stub the corpus rewire collapses onto
    the real definition.
    """
    def emit(deco_node, owner_nid: str) -> None:
        name = _ts_decorator_name(deco_node, source)
        if not name:
            return
        line = deco_node.start_point[0] + 1
        target = ensure_named_node(name, line)
        if target != owner_nid:
            add_edge(owner_nid, target, "references", line, context="decorator")

    # Class-level decorators: direct children of the class node (`@Deco class C`),
    # plus — when exported (`@Deco export class C`) — the decorators that sit on
    # the wrapping export_statement, before the class.
    for child in class_node.children:
        if child.type == "decorator":
            emit(child, class_nid)
    parent = class_node.parent
    if parent is not None and parent.type == "export_statement":
        for child in parent.children:
            if child.type == "decorator":
                emit(child, class_nid)
            elif child.type in ("class_declaration", "abstract_class_declaration"):
                break

    # Member decorators inside the class body.
    body = next((c for c in class_node.children if c.type == "class_body"), None)
    if body is None:
        return
    for member in body.children:
        mt = member.type
        if mt == "decorator":
            # A method decorator is a sibling preceding the method; skip past any
            # stacked decorators to find it.
            owner = class_nid
            sib = member.next_named_sibling
            while sib is not None and sib.type == "decorator":
                sib = sib.next_named_sibling
            if sib is not None and sib.type == "method_definition":
                mname = _ts_method_name(sib, source)
                if mname:
                    owner = _make_id(class_nid, mname)
            emit(member, owner)
        elif mt == "method_definition":
            mname = _ts_method_name(member, source)
            m_nid = _make_id(class_nid, mname) if mname else class_nid
            for deco in _ts_descendant_decorators(member):
                emit(deco, m_nid)
        else:
            # Fields / accessors: the member is not a node, so attribute its
            # decorators (e.g. `@Input()`, `@Column()`) to the class.
            for deco in _ts_descendant_decorators(member):
                emit(deco, class_nid)
