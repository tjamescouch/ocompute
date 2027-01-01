import pathlib
import sys

import pytest

sys.path[:0] = [str(pathlib.Path(__file__).parent), str(pathlib.Path(__file__).parents[1] / "src")]


@pytest.fixture(autouse=True)
def state(tmp_path, monkeypatch):
    """Locks go to a temporary directory, and this machine always looks idle."""
    monkeypatch.setenv("OCOMPUTE_STATE", str(tmp_path / "state"))
    monkeypatch.setenv("OCOMPUTE_CONFIG", str(tmp_path / "ocompute"))  # fleet token stays out of the real home
    monkeypatch.setenv("OCOMPUTE_HEAT", "0")  # reaches worker processes too
    monkeypatch.setenv("OCOMPUTE_MEMORY_FREE", "1024G")
    from ocompute import thermal
    from ocompute.backends import base

    thermal.reset()

    calm = {"load": 0.0, "mem_free": 1 << 40, "disk_free": 1 << 40}
    monkeypatch.setattr(base, "_cache", (float("inf"), calm))
