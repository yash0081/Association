"""Splitting names into words, and the words that are never domain terms (stopwords, language keywords, generic code words)."""
from __future__ import annotations

import keyword
import re

_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")

ENGLISH_STOPWORDS = frozenset("""
a about above after again all also am an and any are as at be because been before being below between both but by can did do does
doing down during each few for from further had has have having he her here hers him his how i if in into is it its just me more
most my no nor not now of off on once only or other our out over own same she should so some such than that the their them then
there these they this those through to too under until up very was we were what when where which while who whom why will with you
your via per etc
""".split())

# keywords of the languages the index parses (and of their neighbours): `class_registry` is about a registry, not a class
LANGUAGE_KEYWORDS = frozenset(
    set(keyword.kwlist) | set(keyword.softkwlist)
    | set("""
    abstract arguments async await boolean break byte case catch char class const continue debugger declare default delete do double
    else enum eval export extends false final finally float for from function get goto if implements import in instanceof int
    interface let long module namespace native new null number of package private protected public readonly require return satisfies
    set short static string super switch symbol synchronized this throw throws transient true try type typeof undefined unknown var
    void volatile while with yield any never object bigint infer keyof is asserts override accessor
    chan defer fallthrough func go map range select struct trait impl mod pub use mut ref match loop where dyn unsafe crate move
    box sizeof typedef union unsigned signed extern register inline auto template typename operator friend virtual explicit
    """.split()))

# words every codebase is full of; they say nothing about this one (kept short on purpose: `build`, `run`, `handler` can be domain)
GENERIC_WORDS = frozenset("""
self cls args kwargs init main tmp temp func fn cb obj val res arr num str int bool list dict tuple bytes none util utils helper helpers impl base test tests
spec specs mock mocks stub stubs fixture fixtures conftest get put add remove update delete create make new has is
""".split())

STOPWORDS = ENGLISH_STOPWORDS | LANGUAGE_KEYWORDS | GENERIC_WORDS


def split_words(identifier: str, min_len: int = 3, extra_stop: frozenset[str] = frozenset()) -> list[str]:
    """``getHTTPResponse_v2`` -> ["http", "response"]: camelCase, snake_case, kebab-case and dotted names, lower-cased, without
    digits, words shorter than ``min_len``, stopwords, language keywords and generic code words."""
    out = []
    for w in _WORD.findall(identifier):
        w = w.lower()
        if len(w) >= min_len and not w.isdigit() and w not in STOPWORDS and w not in extra_stop:
            out.append(w)
    return out
