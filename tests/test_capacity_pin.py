"""The `--capacity` flag, and the drift it would otherwise invite.

Module 3 selects capacity x learning rate x checkpoint weighting on ~70 validation matches. That
is thin enough for the winner to be noise -- `train_outcome.py` says so itself -- and measurably
so: across the first six published runs the config that won its validation sweep tended to do
*worse* on test. `--capacity` exists so the choice can be pinned and made once across seeds
instead of re-made independently inside each one.

Pinning is only meaningful if the named grid is the same grid the sweep has always used. If
someone re-inlines a literal into `main()`, the flag keeps working and keeps selecting from a
grid that no longer matches what runs without the flag -- two arms that look comparable and are
not. These tests pin the identity rather than the symptom.
"""

from __future__ import annotations

import ast

from tacticalgraph.config import REPO_ROOT

SCRIPT = REPO_ROOT / "scripts" / "train_outcome.py"

# The three configurations swept by every published Module 3 run. Duplicated here on purpose:
# a test that imported the value it is checking would pass no matter how the value drifted.
HISTORICAL_GRID = [
    {"graph_out": 8, "d_model": 16, "n_heads": 2, "n_layers": 1, "dropout": 0.4},
    {"graph_out": 16, "d_model": 32, "n_heads": 2, "n_layers": 1, "dropout": 0.3},
    {"graph_out": 32, "d_model": 64, "n_heads": 4, "n_layers": 2, "dropout": 0.2},
]


def _tree() -> ast.Module:
    return ast.parse(SCRIPT.read_text())


def _named_grid() -> dict:
    for node in _tree().body:
        target = getattr(node, "target", None)
        if isinstance(node, ast.AnnAssign) and getattr(target, "id", "") == "CAPACITY_GRID":
            return ast.literal_eval(node.value)
    raise AssertionError("CAPACITY_GRID is not defined at module level in train_outcome.py")


def test_the_named_grid_is_the_one_every_published_run_swept() -> None:
    """Order matters as well as content: stage 1 iterates it, and ties keep the first winner."""
    assert list(_named_grid().values()) == HISTORICAL_GRID


def test_the_capacities_are_named_smallest_first() -> None:
    grid = _named_grid()
    assert list(grid) == ["small", "medium", "large"]
    sizes = [c["d_model"] for c in grid.values()]
    assert sizes == sorted(sizes), "names must track capacity, or --capacity large is a lie"


def test_the_swept_grid_is_derived_from_the_named_one() -> None:
    """No literal list may be reintroduced in `main()`.

    This is the drift that would make a pinned run and an unpinned run incomparable while both
    still appearing to succeed.
    """
    assignments = [
        node for node in ast.walk(_tree())
        if isinstance(node, ast.Assign)
        and any(getattr(t, "id", "") == "capacity_grid" for t in node.targets)
    ]
    assert assignments, "main() no longer assigns capacity_grid"
    for node in assignments:
        source = ast.unparse(node.value)
        assert "CAPACITY_GRID" in source, f"capacity_grid built without the named grid: {source}"


def test_the_flag_offers_exactly_the_named_capacities() -> None:
    """`choices` must be computed from the grid, not typed out beside it."""
    for node in ast.walk(_tree()):
        if not isinstance(node, ast.Call) or ast.unparse(node.func) != "parser.add_argument":
            continue
        if not node.args or getattr(node.args[0], "value", None) != "--capacity":
            continue
        choices = next(k for k in node.keywords if k.arg == "choices")
        assert "CAPACITY_GRID" in ast.unparse(choices.value)
        return
    raise AssertionError("no --capacity argument found in train_outcome.py")


def test_unpinned_runs_still_sweep_everything() -> None:
    """The default must stay `None`, so every historical command line means what it meant."""
    for node in ast.walk(_tree()):
        if not isinstance(node, ast.Call) or ast.unparse(node.func) != "parser.add_argument":
            continue
        if not node.args or getattr(node.args[0], "value", None) != "--capacity":
            continue
        default = next(k for k in node.keywords if k.arg == "default")
        assert ast.literal_eval(default.value) is None
        return
    raise AssertionError("no --capacity argument found in train_outcome.py")


# ------------------------------------------------------- the pooled driver shares one grid

POOL_SCRIPT = REPO_ROOT / "scripts" / "train_outcome_pool.py"


def test_the_pooled_driver_does_not_define_a_second_capacity_grid() -> None:
    """Module 4 sweeps the same three models Module 3 published, or "medium" means two things.

    A second literal grid keeps every flag working and every report readable while quietly
    making the two modules' arms incomparable -- the same failure this file was written for,
    one script along. Negative control: paste the grid back into `train_outcome_pool.py` as a
    module-level literal and this fails.
    """
    tree = ast.parse(POOL_SCRIPT.read_text())
    for node in tree.body:
        target = getattr(node, "target", None)
        assert not (
            isinstance(node, ast.AnnAssign) and getattr(target, "id", "") == "CAPACITY_GRID"
        ), "train_outcome_pool.py defines its own CAPACITY_GRID; import it instead"
        if isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            assert "CAPACITY_GRID" not in names, (
                "train_outcome_pool.py defines its own CAPACITY_GRID; import it instead"
            )


def test_the_pooled_driver_imports_the_named_grid() -> None:
    """Sharing has to be visible in the source, not just true at run time."""
    tree = ast.parse(POOL_SCRIPT.read_text())
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "train_outcome"
        for alias in node.names
    }
    assert {"CAPACITY_GRID", "CHECKPOINT_WEIGHT_SCHEMES"} <= imported
