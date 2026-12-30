"""One program on several targets, and what happens when a target is wrong.

    python3 examples/life.py life.html

Plays 200 turns of the Game of Life on each target, has the numpy interpreter
check each answer, and writes a page of the results. The last target is broken
on purpose. Chrome, if installed, is used for a ring of three tabs.
"""
import html
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

import ocompute as oc
from ocompute.backends.browser import BrowserRing
from ocompute.backends.cpu import CpuBackend

N, TURNS = 192, 200
CHROME = os.environ.get("CHROME") or next((p for p in ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", shutil.which("google-chrome"), shutil.which("chromium")) if p and os.path.exists(p)), None)


@oc.omnijit
def life(cells):
    def turn(t, s):
        n = sum(oc.cast(oc.roll(oc.roll(s, i, 0), j, 1), oc.i32) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j)
        return (n == 3) | ((n == 2) & s)

    return oc.iterate(turn, cells, TURNS)


class Broken(CpuBackend):
    """A CPU that gets one small patch wrong."""

    name = "broken"
    auto = False

    def __init__(self):
        super().__init__()
        self.device += ", with a planted fault"

    def execute(self, art, inputs):
        r = super().execute(art, inputs)
        r.outputs[0][60:76, 110:126] ^= 1
        return r


def ring(rt, tabs):
    """Three headless Chrome tabs, computing for this process."""
    b = rt.router.backends["browser-ring"] = BrowserRing(60)
    url = b.serve()
    for k in range(3):
        d = tempfile.TemporaryDirectory(prefix="ocompute-life-", ignore_cleanup_errors=True)
        cmd = [CHROME, "--headless=new", f"--user-data-dir={d.name}", "--no-first-run", "--no-default-browser-check", "--enable-unsafe-webgpu", url]
        tabs.append((subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL), d))
        b.wait_for(k + 1, 40)


PAGE = """<!doctype html><meta charset="utf-8"><title>One program, several targets</title>
<style>
body { margin: 0; padding: 28px 32px; background: #10141a; color: #e8ecf1; font: 16px/1.45 system-ui, sans-serif; width: 1216px; box-sizing: border-box }
h1 { font-size: 24px; margin: 0 0 4px } p { margin: 0 0 20px; color: #a9b4c0 }
main { display: grid; grid-template-columns: repeat(4, 270px); gap: 24px }
canvas { width: 270px; height: 270px; image-rendering: pixelated; display: block; background: #1b222b }
h2 { font-size: 17px; margin: 12px 0 2px } small { display: block; font-size: 13px; color: #a9b4c0; min-height: 38px }
b { font-size: 15px } .AGREE { color: #6fd08c } .DISAGREE { color: #ff7b72 }
</style>
<h1>One program, several targets</h1><p>%s</p><main id="m"></main>
<script>
const N = %d;
for (const r of %s) {
  const s = document.createElement("section");
  s.innerHTML = `<canvas width="${N}" height="${N}"></canvas><h2>${r.name}</h2><small>${r.device}</small><b class="${r.trust}">${r.trust}</b>${r.wrong ? ` ${r.wrong} cells differ` : ""}`;
  const c = s.firstChild.getContext("2d");
  for (let i = 0; i < N * N; i++) {
    c.fillStyle = r.bad[i] === "1" ? "#ff5b50" : r.cells[i] === "1" ? "#8fc7ff" : "#1b222b";
    c.fillRect(i %% N, Math.floor(i / N), 1, 1);
  }
  document.getElementById("m").append(s);
}
</script>
"""


def main(path):
    rt, tabs, rows = oc.runtime(), [], []
    rt.register(Broken())
    cells = np.random.default_rng(7).random((N, N)) < 0.3
    bits = lambda a: "".join(map(str, np.asarray(a, int).ravel()))  # noqa: E731
    try:
        if CHROME:
            ring(rt, tabs)
        truth = life.on("oracle")(cells).value
        for name in ("cpu", "metal", "browser-ring", "broken"):
            if not rt.router.backends[name].probe().available:
                print(f"{name}: not here")
                continue
            w = life.on(f"({name}, strict=true)")(cells).verify()
            print(w)
            rows.append({"name": name, "device": html.escape(w.provenance[0].device), "trust": w.trust, "cells": bits(w.value), "bad": bits(w.value != truth),
                         "wrong": int((w.value != truth).sum())})
    finally:
        for p, d in tabs:
            p.kill()
            p.wait()
            d.cleanup()
    said = f"The Game of Life, {N}×{N}, {TURNS} turns. The numpy interpreter checked each answer. The last target is broken on purpose."
    with open(path, "w") as f:
        f.write(PAGE % (said, N, json.dumps(rows)))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "life.html")
