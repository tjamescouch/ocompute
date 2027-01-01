"""The Mac app coordinator: real Jobs dispatch, live cluster snapshot, no fake nodes."""
import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from ocompute.backends.cpu import CpuBackend
from ocompute.backends.oracle import OracleBackend
from ocompute.macd import serve
from ocompute.runtime import Runtime

SPEC = {
    "program": "(a * a + b * b).sum(1)",
    "inputs": {
        "a": {"dtype": "f32", "shape": [256, 256], "random": 0},
        "b": {"dtype": "f32", "shape": [256, 256], "random": 1},
    },
    "verify": True,
    "fresh": True,
}


def call(port, token, method, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method)
    req.add_header("Authorization", f"Bearer {token}")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode())


@pytest.fixture
def macd():
    httpd, coord, token = serve(lan=False)
    port = httpd.server_address[1]
    yield port, token, coord
    httpd.shutdown()
    httpd.server_close()
    coord.close()


def test_status_requires_the_token(macd):
    port, token, _ = macd
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/status")
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req, timeout=5)
    assert e.value.code == 401
    code, body = call(port, token, "GET", "/v1/status")
    assert code == 200 and body["real"] is True and body["via"] == "cluster"
    assert body["discovery"]["bonjour"] is False
    names = {m["id"] for m in body["machines"]}
    assert "cpu" in names and "oracle" not in names
    assert "simulated" not in json.dumps(body).lower()


def test_a_dropped_job_runs_on_the_real_cluster(macd):
    port, token, coord = macd
    code, submitted = call(port, token, "POST", "/v1/jobs", SPEC)
    assert code == 202 and submitted["id"].startswith("job-")
    deadline = time.time() + 30
    status = submitted
    while time.time() < deadline and status["state"] not in ("done", "failed"):
        time.sleep(0.05)
        _, status = call(port, token, "GET", f"/v1/jobs/{submitted['id']}")
    assert status["state"] == "done", status
    _, result = call(port, token, "GET", f"/v1/jobs/{submitted['id']}/result")
    assert result["trust"] == "AGREE"
    assert result["ran_on"] and result["ran_on"][0]["machine"] in coord.rt.router.backends
    _, snap = call(port, token, "GET", "/v1/status")
    assert snap["job"]["state"] == "done"
    assert snap["job"]["progress"] == 1.0


def test_unknown_job_keys_are_stripped_not_treated_as_hardware(macd):
    port, token, _ = macd
    code, body = call(port, token, "POST", "/v1/jobs", {**SPEC, "title": "Row energy"})
    assert code == 202, body


def test_a_script_is_refused(macd):
    port, token, _ = macd
    code, body = call(port, token, "POST", "/v1/jobs", {"program": "import os; os.system('true')"})
    assert code == 400 and "error" in body


class Slow(CpuBackend):
    def execute(self, art, inputs):
        time.sleep(0.05)
        return super().execute(art, inputs)


def test_cluster_snapshot_moves_while_tiles_run():
    rt = Runtime([Slow(), OracleBackend()], hot_after=10**9)
    seen = []

    def watch():
        deadline = time.time() + 8
        while time.time() < deadline:
            snap = rt.cluster.snapshot()
            if snap and snap.get("live"):
                seen.append(snap)
                if snap["done"] > 0:
                    return
            time.sleep(0.01)

    t = threading.Thread(target=watch)
    t.start()
    spec = {
        "program": "iterate(lambda t, s: s * 0.5 + a, a, 40)",
        "inputs": {"a": {"dtype": "f32", "shape": [512, 512], "random": 0}},
    }
    from ocompute.jobs import Jobs
    jobs = Jobs(rt)
    jid = jobs.submit(spec)
    status = jobs.wait(jid, 30)
    t.join(2)
    jobs.close()
    rt.close()
    assert status["state"] == "done", status
    assert seen, "the cluster never published a live snapshot"
    assert any(s["tiles"] >= 2 for s in seen)
