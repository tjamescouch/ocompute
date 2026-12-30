"""The numpy interpreter as a target: slow, plain, and independent."""
from __future__ import annotations

from .cpu import CpuBackend


class OracleBackend(CpuBackend):
    name = "oracle"
    auto = False
    ops_per_s = 2e8

    def __init__(self):
        super().__init__(oracle=True)
        self.device = "numpy oracle"
