"""A real ring: headless Chrome tabs, one process each, on this machine."""
import http.client
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import types

import numpy as np
import pytest
from fuzz import CARRIERS, agree, random_graph

import ocompute as oc
from ocompute.backends import browser
from ocompute.backends.base import BackendError
from ocompute.backends.browser import BrowserRing
from ocompute.backends.cpu import CpuBackend
from ocompute.backends.oracle import OracleBackend
from ocompute.interp import evaluate
from ocompute.ir import partition
from ocompute.runtime import Runtime
from ocompute.wire import pack

CHROME = os.environ.get("CHROME") or next((p for p in ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", shutil.which("google-chrome"), shutil.which("chromium")) if p and os.path.exists(p)), None)
needs_chrome = pytest.mark.skipif(not CHROME, reason="Chrome is not installed (set CHROME)")


class World:
    def __init__(self):
        self.ring = BrowserRing(60)
        self.url = self.ring.serve()
        self.rt = Runtime([OracleBackend(), self.ring])
        self.tabs, self.dirs = {}, []

    def open(self, n=1, extra=""):
        for _ in range(n):
            d = tempfile.TemporaryDirectory(prefix="ocompute-chrome-", ignore_cleanup_errors=True)
            self.dirs.append(d)
            p = subprocess.Popen([CHROME, "--headless=new", f"--user-data-dir={d.name}", "--no-first-run", "--no-default-browser-check", "--enable-unsafe-webgpu",
                                  "--disable-features=WebRtcHideLocalIpsWithMdns", self.url + extra], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            ids = self.ring.wait_for(len(self.tabs) + 1, 40)
            self.tabs[(set(ids) - set(self.tabs)).pop()] = p

    def kill(self, peer):
        p = self.tabs.pop(peer)
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()

    def close(self):
        for i in list(self.tabs):
            self.kill(i)
        self.rt.close()
        for d in self.dirs:
            d.cleanup()


@pytest.fixture
def world():
    w = World()
    yield w
    w.close()


def slow(a, b):
    """Several long stages, so there is time to pull a plug."""
    for _ in range(6):
        a = oc.unary("tanh", a @ b + a)
    return a


def split_evenly(monkeypatch):
    """Give every peer a stage. By default a tab measured as slow, as on a busy CI machine, may get none."""
    monkeypatch.setattr(browser, "partition", lambda g, weights: partition(g, [1.0] * len(weights)))


def mats(n):
    # Scaled so rounding does not grow from one product to the next.
    r = np.random.default_rng(0)
    return [(r.normal(size=(n, n)) / n**0.5).astype(np.float32) for _ in range(2)]


@needs_chrome
@pytest.mark.parametrize("extra", ["", "&gpu=off"], ids=["default", "javascript"])
def test_a_ring_gives_the_oracle_answer_without_relaying(world, extra, monkeypatch):
    world.open(3, extra)
    for d in CARRIERS:
        for s in range(6):
            g, x = random_graph(s, d)
            if world.ring.refuses(g):
                continue
            out, (rec,) = world.rt.run_encoded(g, x, "(browser-ring, peers=3, strict=true)")
            agree(out, evaluate(g, x))
    n = np.array([np.nan, 1, 0.5, np.inf, 3e9, -7], np.float32)
    m = np.array([1, np.nan, 0.5, -np.inf, np.nan, -8], np.float32)
    rules = lambda x, y: (x <= y, x == y, x != y, oc.binary("min", x, y), oc.binary("max", x, y), x[2:].min(), x.min(), oc.arg_reduce("argmin", x), oc.arg_reduce("argmax", y),  # noqa: E731
                          oc.cast(x, oc.i32), oc.cast(x, oc.u32), oc.cast(x, oc.u1))
    g, _ = oc.trace(rules, [(oc.f32, n.shape)] * 2)
    out, _ = world.rt.run_encoded(g, [n, m], "(browser-ring, strict=true)")
    for a, b in zip(out, evaluate(g, [n, m])):
        np.testing.assert_array_equal(a, b)
    split_evenly(monkeypatch)
    w = oc.omnijit(slow, rt=world.rt, via="(browser-ring, peers=3, strict=true)")(*mats(64)).verify()
    assert w.trust == "AGREE" and dict(w.provenance[0].counters)["stages"] == 3
    assert "-ring-3peers" in w.provenance[0].label
    if extra:
        assert any("JavaScript" in n for n in w.notes)


@needs_chrome
@pytest.mark.parametrize("extra", ["", "&gpu=off"], ids=["default", "javascript"])
def test_elementary_functions_are_as_good_as_rounding_allows(world, extra):
    """A browser's own tanh loses its digits near zero."""
    world.open(1, extra)
    u = oc.unary
    f = oc.omnijit(lambda x: tuple(u(k, x) for k in ("exp", "tanh", "sin", "cos")) + (u("log", u("abs", x) + 0.01), u("sqrt", u("abs", x))), rt=world.rt, via="(browser-ring, peers=1, strict=true)")
    for scale in (1e-4, 0.01, 1.0, 4.0):
        w = f((np.random.default_rng(0).normal(size=(48, 48)) * scale).astype(np.float32)).verify()
        assert w.trust == "AGREE", (scale, w.evidence[-1].detail)


@needs_chrome
def test_the_ring_heals_when_a_tab_dies_mid_job(world, monkeypatch):
    world.open(3, "&gpu=off")
    split_evenly(monkeypatch)
    a, b = mats(420)
    want = evaluate(oc.trace(slow, [(oc.f32, a.shape)] * 2)[0], [a, b])[0]
    f = oc.omnijit(slow, rt=world.rt, via="(browser-ring, peers=3, strict=true)")

    def pull():
        end = time.monotonic() + 40
        while time.monotonic() < end:
            if (s := world.ring.status) and s["stage"] == 1:
                world.kill(s["peer"])
                return s["peer"]
            time.sleep(0.01)

    w = oc.Witness.all([lambda: f(a, b), lambda: oc.pure(pull())])
    got, dead = w.value
    assert dead and dead != 1
    assert dict(w.provenance[0].counters)["healed"] >= 1 and any("healed" in n for n in w.notes)
    np.testing.assert_allclose(got, want, atol=1e-4)


@needs_chrome
def test_losing_the_first_peer_fails_cleanly_and_falls_back(world):
    world.open(2, "&gpu=off")
    a, b = mats(420)
    f = oc.omnijit(slow, rt=world.rt, via="browser-ring")
    world.rt.router.backends["oracle"].auto = True

    def pull():
        while not world.ring.status:
            time.sleep(0.01)
        world.kill(1)

    w = oc.Witness.all([lambda: f(a, b), lambda: oc.pure(pull())])
    assert w.provenance[0].target == "oracle" and any("first peer left" in n for n in w.notes)


@needs_chrome
def test_quotas_hold(world):
    world.open(1, "&gpu=off&maxsteps=1000")
    with pytest.raises(BackendError, match="quota"):
        oc.omnijit(slow, rt=world.rt, via="(browser-ring, strict=true)")(*mats(64))


# ---------------------------------------------------------------- the server, without a browser


def ask(ring, path, body=None, token=None, host=None, peer="0"):
    port = ring.httpd.server_address[1]
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    h = {"Host": host or f"127.0.0.1:{port}", "X-Ring-Token": ring.token if token is None else token, "X-Ring-Peer": peer}
    data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
    c.request("GET" if body is None else "POST", path, data, h)
    r = c.getresponse()
    out = r.status, r.read(), dict(r.getheaders())
    c.close()
    return out


def test_the_server_keeps_strangers_and_tensors_out():
    ring = BrowserRing()
    assert not ring.probe().available
    ring.serve()
    assert ring.httpd.server_address[0] == "127.0.0.1"
    assert ask(ring, "/join", {"info": {}}, token="guess")[0] == 403
    assert ask(ring, "/join", {"info": {}}, host="evil.example")[0] == 403
    assert ask(ring, "/", host="evil.example")[0] == 404
    code, body, _ = ask(ring, "/join", {"info": {}})
    assert code == 200 and json.loads(body) == {"id": 1, "peers": []}
    assert ask(ring, "/signal", {"to": 1, "type": "tensor", "sdp": "v=0"}, peer="1")[0] == 400
    assert ask(ring, "/signal", {"to": 1, "type": "offer", "sdp": "AAAA"}, peer="1")[0] == 400
    assert ask(ring, "/signal", b"x" * 70000, peer="1")[0] == 413
    assert ask(ring, "/job?id=1", peer="1")[0] == 404
    csp = ask(ring, "/worker.js")[2]["Content-Security-Policy"]
    assert "default-src 'none'" in csp and "connect-src" not in csp
    assert ring.token not in ask(ring, "/")[1].decode()
    with pytest.raises(BackendError, match="1 of 2"):
        ring.wait_for(2, 0.1)
    ring.close()


def test_small_jobs_do_not_teach_the_ring_a_peers_speed():
    from ocompute.backends.browser import _Peer
    from ocompute.ir import node_ops

    ring = BrowserRing()
    ring.peers[1] = _Peer({"gpu": True, "jsOps": 1e8})
    before = ring.peers[1].rate

    def run(fn, shape, ms):
        g, _ = oc.trace(fn, [(oc.f32, shape)])
        x = np.zeros(shape, np.float32)

        def answer():
            while not ring.jobs:
                time.sleep(0.001)
            with ring.cv:
                rec = {"stage": 0, "peer": 1, "kind": "webgpu", "ms": ms, "device": "t"}
                next(iter(ring.jobs.values()))["result"] = pack({"records": [rec], "healed": 0, "ms": ms}, evaluate(g, [x]))
                ring.cv.notify_all()

        oc.Witness.all([lambda: oc.pure(ring._run(g, {}, [x], [1])), lambda: oc.pure(answer())])
        return sum(node_ops(n) for n in g.nodes)

    run(lambda a: a + 1, (4,), 80.0)
    assert ring.peers[1].rate == before
    ops = run(lambda a: a @ a, (400, 400), 1000.0)
    assert ops > 1e8 and ring.peers[1].rate == pytest.approx(0.5 * before + 0.5 * ops)


def test_f64_is_kept_out_of_webgpu():
    g, _ = oc.trace(lambda a: a * 2, [(oc.f64, (3,))])
    from ocompute.backends.browser import _program
    assert _program(g, "wgsl") is None and _program(g, "js")


# ---------------------------------------------------------------- the address and the dashboard


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(browser, "ROOM", tmp_path / "ocompute" / "room")
    monkeypatch.setattr(browser.saved_room, "__defaults__", (browser.ROOM,))
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    monkeypatch.setattr(browser, "PORT", s.getsockname()[1])
    s.close()
    made = []

    def start():
        made.append(Runtime([CpuBackend(), OracleBackend(), BrowserRing()]))
        monkeypatch.setattr(oc, "runtime", lambda: made[-1])
        return made[-1], oc.browser_ring()

    yield start
    for rt in made:
        rt.close()


def test_the_address_never_moves(home):
    a, first = home()
    assert first == f"http://127.0.0.1:{browser.PORT}/#room={browser.ROOM.read_text().strip()}"
    assert browser.ROOM.stat().st_mode & 0o077 == 0
    with pytest.raises(BackendError, match=f"port {browser.PORT} is in use"):
        home()
    boot = a.router.backends["browser-ring"].boot
    a.close()
    b, again = home()
    assert again == first and b.router.backends["browser-ring"].boot != boot
    assert oc.dashboard() == first.replace("/#", "/dashboard#")


def test_a_closed_ring_stops_answering():
    ring = BrowserRing()
    ring.serve()
    port = ring.httpd.server_address[1]
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request("GET", "/")
    assert c.getresponse().read()
    c.auto_open = 0  # the same connection, or none
    ring.close()
    with pytest.raises((http.client.HTTPException, OSError)):
        c.request("GET", "/")
        c.getresponse()


def test_pages_are_never_stale(monkeypatch, tmp_path):
    def page(ring, path="/"):
        _, body, h = ask(ring, path)
        assert h["Cache-Control"] == "no-store"
        used = re.findall(rb'(?:src|href)="([\w.]+\.(?:js|css))(?:\?v=(\w+))?"', body)
        assert len(used) == 3 and all(tag for _, tag in used), used
        return [tag for _, tag in used]

    shutil.copytree(browser.WEB, tmp_path / "web")
    monkeypatch.setattr(browser, "WEB", tmp_path / "web")
    seen = []
    for _ in range(2):
        ring = BrowserRing()
        ring.serve()
        tags = {*page(ring), *page(ring, "/dashboard")}
        assert len(tags) == 1 and tags != {b"0"}
        assert ask(ring, f"/worker.js?v={tags.copy().pop().decode()}")[0] == 200
        seen.append(tags.pop())
        # A tab left over from an earlier server is told to start again, even where its number is in use.
        ask(ring, "/join", {"info": {}})
        assert json.loads(ask(ring, "/poll", {"cadence": 1, "links": [], "boot": None}, peer="1")[1])["boot"] == ring.boot
        assert ask(ring, "/poll", {"cadence": 1, "links": [], "boot": "older"}, peer="1")[0] == 404
        ring.close()
        (tmp_path / "web" / "worker.js").write_text("// changed")
    assert seen[0] != seen[1]


def test_the_dashboard_state(home):
    rt, _ = home()
    ring = rt.router.backends["browser-ring"]
    assert ask(ring, "/state", token="guess")[0] == 403
    f = oc.omnijit(lambda a: a + 1, rt=rt, via="cpu")
    x = np.zeros(3, np.float32)
    w = f(f(x))
    assert [j["trust"] for j in rt.recent()] == ["UNVERIFIED"] * 2
    w.verify()
    assert [j["trust"] for j in rt.recent()] == ["AGREE", "UNVERIFIED"]  # only the run that was checked
    with pytest.raises(oc.RoutingError):
        oc.omnijit(lambda a: a + 1, rt=rt, via="(browser-ring, peers=1, strict=true)")(np.zeros(3, np.int64))
    ask(ring, "/join", {"info": {"gpu": True, "adapter": "test gpu"}})
    end = time.monotonic() + 10
    while (s := json.loads(ask(ring, "/state")[1]))["targets"][0]["available"] is None and time.monotonic() < end:
        time.sleep(0.05)
    assert [t["name"] for t in s["targets"] if t["available"]] == ["cpu", "oracle", "browser-ring"]
    bad, second, first = s["jobs"]
    assert bad["state"] == "failed" and bad["error"]
    assert first["state"] == second["state"] == "done" and second["trust"] == "AGREE"
    assert len(first["stages"]) == len(second["stages"]) == 1  # not the stage it was handed
    assert s["peers"][0]["adapter"] == "test gpu" and s["now"] is None and s["machines"][0]["cores"] >= 1


def test_jobs_go_to_the_jobs_module(monkeypatch):
    ring = BrowserRing()
    ring.serve()
    monkeypatch.setitem(sys.modules, "ocompute.jobs", None)
    assert ask(ring, "/jobs", {})[0] == 404
    got = []
    mod = types.ModuleType("ocompute.jobs")
    mod.handle = lambda method, path, headers, body, key: got.append((method, path, body, key)) or (202, {"Cache-Control": "no-store"}, b"ok")
    monkeypatch.setitem(sys.modules, "ocompute.jobs", mod)
    assert ask(ring, "/jobs/7?x=1", b"secret")[:2] == (202, b"ok")
    assert got == [("POST", "/jobs/7?x=1", b"", ring.token)]  # no key, so its body was not read
    assert ask(ring, "/jobs", host="evil.example")[0] == 403 and len(got) == 1
    ring.close()


def test_a_tab_that_cannot_link_works_alone_and_keeps_nobody_out():
    def join(ring, links, ops):
        return ring._api("/join", 0, {"info": {"jsOps": ops, "links": links}})[1]

    ring = BrowserRing()
    assert join(ring, False, 1e7) == {"id": 1, "peers": []}  # a console, first in
    assert ring.meshed() == [1]
    assert join(ring, True, 1e9) == {"id": 2, "peers": []}  # not told to call the console
    assert ring.meshed() == [2]
    assert join(ring, True, 1e9) == {"id": 3, "peers": [2]}
    ring.peers[2].links, ring.peers[3].links = [3], [2]
    assert ring.meshed() == [2, 3]
    assert join(ring, False, 1e12) == {"id": 4, "peers": []}
    assert ring.meshed() == [2, 3]  # more tabs before a faster one


def test_the_ring_answers_to_the_address_a_device_reached_it_on():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as u:
        try:
            u.connect(("192.0.2.1", 9))  # sends nothing: asks which address this machine would use
        except OSError:
            pytest.skip("no network")
        ip = u.getsockname()[0]
    ring = BrowserRing()
    ring.serve(host="0.0.0.0")
    port = ring.httpd.server_address[1]
    try:
        for host, code in ((f"{ip}:{port}", 200), (f"192.0.2.7:{port}", 404), (f"evil.example:{port}", 404)):
            c = http.client.HTTPConnection(ip, port, timeout=5)
            c.request("GET", "/", headers={"Host": host})
            assert c.getresponse().status == code
            c.close()
    finally:
        ring.close()


def test_a_job_sent_to_the_rings_address_is_run():
    """The real job queue behind the real server: nothing here is a stand-in."""
    import urllib.error
    import urllib.request
    ring = BrowserRing()
    base, _, room = ring.serve().partition("/#room=")

    def call(path, body=None, key=room):
        r = urllib.request.Request(base + path, body, {"Authorization": f"Bearer {key}"})
        with urllib.request.urlopen(r, timeout=30) as a:
            assert a.headers["Cache-Control"] == "no-store"
            return json.loads(a.read())

    try:
        spec = {"program": "(x * x).sum()", "inputs": {"x": {"dtype": "i64", "data": [1, 2, 3]}}}
        s = call("/jobs?wait=20", json.dumps(spec).encode())
        assert s["state"] == "done"
        assert "14" in json.dumps(call(f"/jobs/{s['id']}/result"))
        with pytest.raises(urllib.error.HTTPError) as e:
            call("/jobs", key="wrong")
        assert e.value.code == 401
    finally:
        ring.close()
