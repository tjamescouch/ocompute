"""Runs any command, and stops it before it takes the machine's memory.

    python3 -m ocompute.guard [--limit 32G] [--reserve 8G] -- python3 script.py

Watches the command and every process it starts, whatever library they use.
Stops only those. Exits with the command's own status, or 137 if it was stopped.
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time

from . import memory

CHECK_S = 0.1
FAMILY_S = 0.5  # how often to look for new processes
GRACE_S = 1.0  # between asking and killing


def family(known: dict[int, str]) -> dict[int, str]:
    """The living processes of `known` and all they started, each with its start
    time, so that a number used again is not taken for the old process."""
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,lstart="], capture_output=True, text=True, env={**os.environ, "LC_ALL": "C"}).stdout
    rows = {int(p): (int(q), when) for p, q, when in (line.split(None, 2) for line in out.splitlines() if len(line.split(None, 2)) == 3)}
    found = {p: rows[p][1] for p, when in known.items() if p in rows and when in ("", rows[p][1])}
    while new := {p: when for p, (q, when) in rows.items() if q in found and p not in found}:
        found |= new
    return found


def _signal(pids, sig) -> None:
    for p in pids:
        try:
            os.kill(p, sig)
        except (ProcessLookupError, PermissionError):
            pass


def stop(child: subprocess.Popen, known: dict[int, str], keep: int) -> None:
    known = family(known)
    _signal(known, signal.SIGTERM)
    end = time.monotonic() + GRACE_S
    while known and time.monotonic() < end and memory.available() > keep // 2:
        time.sleep(0.05)
        child.poll()  # collect it, or it stays in the list
        known = family(known)
    while known := family(known):
        _signal(known, signal.SIGKILL)
        time.sleep(0.05)
        child.poll()


def run(command: list[str], most: int, keep: int) -> int:
    if (left := memory.available()) < keep:
        print(f"ocompute.guard: not started: this machine has {memory.show(left)} left, and {memory.show(keep)} is kept for everything else", file=sys.stderr)
        return 137
    child = subprocess.Popen(command, env={"OCOMPUTE_MEMORY": str(most), **os.environ})
    old = signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    known, looked, trend = {child.pid: ""}, float("-inf"), memory.Trend(most, keep)
    try:
        while child.poll() is None:
            now = time.monotonic()
            if now - looked > FAMILY_S:
                known, looked = family(known) or known, now
            if why := trend.verdict(sum(map(memory.footprint, known)), memory.available(), now):
                stop(child, known, keep)
                print(f"ocompute.guard: stopped the command before it could take the machine's memory: {why}", file=sys.stderr)
                return 137
            time.sleep(CHECK_S)
    except KeyboardInterrupt:  # the terminal sent it to the command too
        child.wait()
    except SystemExit:
        stop(child, known, keep)
        raise
    finally:
        signal.signal(signal.SIGTERM, old)
    return child.returncode if child.returncode >= 0 else 128 - child.returncode


def main() -> int:
    whole = memory.total()
    a = argparse.ArgumentParser(prog="python3 -m ocompute.guard", description="Run a command, and stop it before it takes the machine's memory.")
    amount = lambda text: memory.size(text, whole)  # noqa: E731
    a.add_argument("--limit", type=amount, default=None, help="the most the command may hold, such as 32G or 25%% (default: OCOMPUTE_MEMORY, or half of the memory)")
    a.add_argument("--reserve", type=amount, default=None, help="what must stay free for everything else (default: a twelfth of the memory)")
    a.add_argument("command", nargs=argparse.REMAINDER)
    o = a.parse_args()
    command = o.command[1:] if o.command[:1] == ["--"] else o.command
    if not command:
        a.error("give a command to run")
    return run(command, o.limit or memory.limit(), o.reserve or memory.reserve())


if __name__ == "__main__":
    sys.exit(main())
