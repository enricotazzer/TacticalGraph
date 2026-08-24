"""The corpus switcher, and the cache-key bug it invites.

Streamlit memoises `@st.cache_data` on the function's *arguments*. A cached reader that calls
`get_bundle()` internally therefore has the corpus nowhere in its key: it computes once against
whichever corpus was selected first and keeps returning that, silently, after a switch. The
failure is not a crash at the switch -- it is one page rendering another competition's numbers
under this competition's heading, which is exactly what per-corpus namespacing exists to prevent.

That bug was real. It shipped in `club_lookup`, `corpus_providers`, `player_names` and three
page-level readers, and surfaced only as an `IndexError` deep in a scatter plot when a Premier
League projection met a Serie A mask. These tests pin the rule instead of the symptom.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from tacticalgraph.config import REPO_ROOT

APP = REPO_ROOT / "app"

# Cached functions that provably do not read the bundle may be listed here, with a reason. It is
# empty on purpose: today every cached reader in the app touches corpus-scoped data, and an
# addition to this list should have to argue for itself in review.
EXEMPT: dict[str, str] = {}


def _cached_functions() -> list[tuple[Path, ast.FunctionDef]]:
    out = []
    for path in sorted(APP.rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for decorator in node.decorator_list:
                source = ast.unparse(decorator)
                if "cache_data" in source or "cache_resource" in source:
                    out.append((path, node))
                    break
    return out


def test_the_app_has_cached_readers_at_all():
    """Guards the two tests below from passing vacuously if the decorators are ever renamed."""
    assert len(_cached_functions()) >= 8


@pytest.mark.parametrize("path,function", [
    pytest.param(p, f, id=f"{p.name}::{f.name}") for p, f in _cached_functions()
])
def test_every_cached_reader_takes_corpus_first(path: Path, function: ast.FunctionDef):
    """The corpus must be in the cache key, and first so it cannot be omitted by a positional call."""
    if function.name in EXEMPT:
        pytest.skip(EXEMPT[function.name])
    arguments = [a.arg for a in function.args.args]
    assert arguments, (
        f"{path.name}::{function.name} is cached but takes no arguments, so its key cannot "
        "include the corpus. Add a leading `corpus: str | None` and pass `selected_corpus()`."
    )
    assert arguments[0] == "corpus", (
        f"{path.name}::{function.name} is cached but its first argument is {arguments[0]!r}. "
        "Cached readers take `corpus` first so a switch cannot serve another corpus's data."
    )


def test_no_page_calls_a_cached_reader_without_a_corpus_argument():
    """A corpus-taking reader called as `f()` re-introduces the bug at the call site."""
    names = {f.name for _, f in _cached_functions() if f.name not in EXEMPT}
    offenders = []
    for path in sorted(APP.rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in names
                and not node.args
                and not node.keywords
            ):
                offenders.append(f"{path.name}:{node.lineno} {node.func.id}()")
    assert not offenders, "cached readers called with no corpus argument: " + ", ".join(offenders)
