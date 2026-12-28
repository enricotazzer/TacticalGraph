"""`peak_memory_mb` reports the process maximum, in MB, on this platform."""

from __future__ import annotations

import subprocess
import sys

from tacticalgraph.config import REPO_ROOT
from tacticalgraph.eval import resources

PROBE = """
from tacticalgraph.eval.resources import peak_memory_mb

before = peak_memory_mb()
block = b"\\x01" * (200 * 1024 * 1024)
del block
print(before, peak_memory_mb())
"""


# Holds 600 MB while it starts the probe, as a large test run or notebook would.
LARGE_PARENT = """
import subprocess, sys

ballast = b"\\x01" * (600 * 1024 * 1024)
child = "from tacticalgraph.eval.resources import peak_memory_mb; print(peak_memory_mb())"
subprocess.run([sys.executable, "-c", child], check=True)
"""

# Trimmed /proc/self/status: VmPeak is virtual memory, VmRSS the memory in use now.
PROC_STATUS = """Name:\tpython
VmPeak:\t 9000000 kB
VmSize:\t 8000000 kB
VmHWM:\t  250000 kB
VmRSS:\t  100000 kB
"""


def _run(code: str) -> str:
    return subprocess.run(
        [sys.executable, "-c", code],
        env={"PYTHONPATH": str(REPO_ROOT / "src")},
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def test_the_peak_survives_the_release_of_the_memory():
    # A separate process: the maximum of the test run itself would hide a 200 MB step.
    before, after = map(float, _run(PROBE).split())

    assert after - before >= 150
    assert after < 2000  # a KiB/bytes mix-up is off by 1024


def test_a_larger_parent_does_not_count_in_the_peak():
    assert float(_run(LARGE_PARENT)) < 300


def test_on_linux_the_peak_is_vmhwm_of_the_process(monkeypatch, tmp_path):
    # ru_maxrss on Linux survives exec, so it can be the peak of the launching process.
    status = tmp_path / "status"
    status.write_text(PROC_STATUS)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(resources, "_PROC_STATUS", status, raising=False)

    assert resources.peak_memory_mb() == 256.0  # 250000 KiB in MB of 1e6 bytes
