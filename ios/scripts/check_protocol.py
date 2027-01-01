#!/usr/bin/env python3
"""Confirm the iOS node speaks the real browser-ring and wire protocols.

Starts a local ring, joins it the same way the iPhone app does (`links: false`),
runs an f32 matmul through `via browser-ring`, and checks the coordinator
accepts the packed result, including the jobs SHA-256 of the output bytes.
"""
from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import os
os.environ["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")

import ocompute as oc
from ocompute.backends.browser import BrowserRing
from ocompute.backends.oracle import OracleBackend
from ocompute.runtime import Runtime
from ocompute.wire import pack, unpack


def post(url, path, body, token, peer, raw=False):
    req = urllib.request.Request(
        url + path,
        data=body if raw else json.dumps(body).encode(),
        headers={
            "X-Ring-Token": token,
            "X-Ring-Peer": str(peer),
            "Content-Type": "application/octet-stream" if raw else "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as r:
        return r.read()


def get(url, path, token, peer):
    req = urllib.request.Request(url + path, headers={"X-Ring-Token": token, "X-Ring-Peer": str(peer)})
    with urllib.request.urlopen(req, timeout=10) as r:
        return r.read()


def matmul_f32(a, b):
    a = np.ascontiguousarray(a, np.float32)
    b = np.ascontiguousarray(b, np.float32)
    m, k = a.shape
    n = b.shape[1]
    c = np.empty((m, n), np.float32)
    for i in range(m):
        for j in range(n):
            acc = np.float32(a[i, 0] * b[0, j])
            for r in range(1, k):
                acc = np.float32(acc + np.float32(a[i, r] * b[r, j]))
            c[i, j] = acc
    return c


def serve_one_job(ring, url, token, ready):
    join = json.loads(post(url, "join", {"info": {"gpu": True, "adapter": "Apple A18 Pro GPU", "links": False, "jsOps": 1e8}}, token, 0))
    peer = join["id"]
    assert join["peers"] == [], join
    ready.set()
    boot = None
    deadline = time.time() + 20
    while time.time() < deadline:
        poll = json.loads(post(url, "poll", {"cadence": 1, "links": [], "boot": boot}, token, peer))
        boot = poll.get("boot", boot)
        job = poll.get("job") or 0
        if not job:
            continue
        head, arrays = unpack(get(url, f"job?id={job}", token, peer))
        a, b = arrays
        c = matmul_f32(a, b)
        digest = hashlib.sha256(np.ascontiguousarray(c).tobytes()).hexdigest()
        record = {"stage": 0, "peer": peer, "kind": "metal", "note": digest, "ms": 1.0, "device": "Apple GPU", "in_bytes": a.nbytes + b.nbytes}
        body = pack({"records": [record], "healed": 0, "ms": 1.2}, [c])
        post(url, f"result?id={job}", body, token, peer, raw=True)
        return digest
    raise SystemExit("the ring never handed this peer a job")


def main():
    ring = BrowserRing(timeout=20)
    url = ring.serve(host="127.0.0.1", port=0, room="ios-protocol-check-room-key")
    origin = url.partition("/#")[0] + "/"
    token = "ios-protocol-check-room-key"
    rt = Runtime([OracleBackend(), ring])
    ready = threading.Event()
    digest_box = {}

    def worker():
        digest_box["sha"] = serve_one_job(ring, origin, token, ready)

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    assert ready.wait(5), "peer did not join"
    rng = np.random.default_rng(0)
    a = rng.normal(size=(8, 8)).astype(np.float32)
    b = rng.normal(size=(8, 8)).astype(np.float32)
    out, (rec,) = rt.run_encoded(oc.trace(lambda x, y: x @ y, [(oc.f32, (8, 8)), (oc.f32, (8, 8))])[0], [a, b], "(browser-ring, strict=true)")
    t.join(5)
    want = matmul_f32(a, b)
    if not np.allclose(out[0], want, rtol=1e-5, atol=1e-5):
        raise SystemExit(f"ring output drifted from the f32 kernel: max {np.max(np.abs(out[0] - want))}")
    got = hashlib.sha256(np.ascontiguousarray(out[0]).tobytes()).hexdigest()
    if got != digest_box.get("sha"):
        raise SystemExit(f"jobs sha256 mismatch: coordinator {got} peer {digest_box.get('sha')}")
    print("join/poll/job/result: ok")
    print("record", rec.label, rec.device)
    print("sha256", got)
    rt.close()


if __name__ == "__main__":
    main()
