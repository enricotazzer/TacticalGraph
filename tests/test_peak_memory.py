"""`peak_memory_mb` reports the process maximum, in MB, on this platform."""

from __future__ import annotations

import subprocess
import sys

from tacticalgraph.config import REPO_ROOT

PROBE = """
from tacticalgraph.eval.resources import peak_memory_mb

before = peak_memory_mb()
block = b"\\x01" * (200 * 1024 * 1024)
del block
print(before, peak_memory_mb())
"""


def test_the_peak_survives_the_release_of_the_memory():
    # A separate process: the maximum of the test run itself would hide a 200 MB step.
    output = subprocess.run(
        [sys.executable, "-c", PROBE],
        env={"PYTHONPATH": str(REPO_ROOT / "src")},
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    before, after = map(float, output.split())

    assert after - before >= 150
    assert after < 2000  # a KiB/bytes mix-up is off by 1024
