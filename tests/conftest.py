import pathlib
import sys

import pytest

sys.path[:0] = [str(pathlib.Path(__file__).parent), str(pathlib.Path(__file__).parents[1] / "src")]


@pytest.fixture(autouse=True)
def state(tmp_path, monkeypatch):
    """Locks go to a temporary directory, and this machine always looks idle."""
    monkeypatch.setenv("OCOMPUTE_STATE", str(tmp_path / "state"))
    from ocompute.backends import base

    calm = {"load": 0.0, "mem_free": 1 << 40, "disk_free": 1 << 40, "throttled": False}
    monkeypatch.setattr(base, "_cache", (float("inf"), calm))
