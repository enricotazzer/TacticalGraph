"""The figures in the documents come from the committed reports, and their links resolve."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("render_tables", ROOT / "scripts/render_tables.py")
render_tables = importlib.util.module_from_spec(spec)
spec.loader.exec_module(render_tables)


@pytest.mark.parametrize("name", render_tables.DOCUMENTS)
def test_tables_match_the_reports(name):
    text = (ROOT / name).read_text()
    assert render_tables.MARKER.search(text), f"{name} has no generated table"
    assert render_tables.render(text) == text, "run scripts/render_tables.py"


@pytest.mark.parametrize("name", [*render_tables.DOCUMENTS, "docs/ROADMAP_V2.md", "docs/REPRODUCE.md"])
def test_local_links_resolve(name):
    path = ROOT / name
    targets = re.findall(r"\]\((?!https?:|#)([^)#]+)", path.read_text())
    missing = [t for t in targets if not (path.parent / t).exists()]
    assert not missing


def test_documented_commands_use_real_options():
    """Every `scripts/x.py --option` in the reproduction steps exists in that script."""
    text = (ROOT / "docs/REPRODUCE.md").read_text().replace("\\\n", " ")
    text = text.replace('"$@"; }', "").replace("pool --", "python scripts/train_outcome_pool.py --")
    commands = re.findall(r"python scripts/(\w+\.py)([^\n`]*)", text)
    assert len(commands) > 25
    for script, arguments in commands:
        source = (ROOT / "scripts" / script).read_text()
        for option in re.findall(r"--[a-z][a-z-]*", arguments):
            assert f'"{option}"' in source, f"{script} has no {option}"
