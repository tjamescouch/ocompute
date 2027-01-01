"""Runs graphs sent by another ocompute, over stdin and stdout.

    python3 -m ocompute.worker

It opens no port and starts no server: whoever can start it (over SSH, say) is
who may use it. Graphs are data, checked against their hash; nothing sent here
is unpickled or evaluated as Python. Work stays on this machine's hardware.
"""
from __future__ import annotations

import collections
import os
import sys
import threading
import time
from dataclasses import asdict

from . import discovery, memory, thermal, wire
from .backends.base import PROTOCOL, BackendError, host_telemetry
from .cluster import digest, run_tiles
from .ir import Graph, IRError
from .router import Policy, RoutingError
from .runtime import Runtime
from .token import HELLO, hello_ok, hello_reply, load_token

HEAT_WAIT_S = 30.0  # a hot worker hands work back rather than hold its caller
PAUSE_S = 120.0  # and so does one that overheats part way: well inside the caller's deadline
STORE_BYTES = 4 << 30


def _local_runtime() -> Runtime:
    from .backends.cpu import CpuBackend
    from .backends.cuda import CudaBackend
    from .backends.fpga import FpgaBackend
    from .backends.metal import MetalBackend
    from .backends.oracle import OracleBackend

    return Runtime([CpuBackend(), OracleBackend(), MetalBackend(), CudaBackend(), FpgaBackend("serial")])


class Store:
    """Tensors and graphs kept by content hash, the least recently used dropped first."""

    def __init__(self, limit: int):
        self.limit, self.used = limit, 0
        self.items: collections.OrderedDict[str, tuple[object, int]] = collections.OrderedDict()
        self.held: set[tuple[str, str]] = set()  # (tensor, carrier) pairs already checked

    def put(self, h: str, x, size: int):
        if h not in self.items:
            self.items[h] = (x, size)
            self.used += size
        self.items.move_to_end(h)

    def get(self, h: str):
        if h not in self.items:
            return None
        self.items.move_to_end(h)
        return self.items[h][0]

    def trim(self):
        while self.used > self.limit and self.items:
            h, (_, size) = self.items.popitem(last=False)
            self.used -= size
            self.held = {k for k in self.held if k[0] != h}


def _tiles(head: dict, arrays: list, rt: Runtime, store: Store) -> tuple[dict, list]:
    """One lease: neighbouring tiles of one program."""
    for h, text in head["graphs"].items():
        if text is not None:
            store.put(h, Graph.from_json(text, h), len(text))
    sent, xs, names, missing = iter(arrays), [], [], [h for h in head["graphs"] if store.get(h) is None]
    for i in head["inputs"]:
        h = i.get("blob")
        if h is None:
            xs.append(next(sent))
        else:
            if i["sent"]:
                a = next(sent)
                if digest(a) != h:
                    raise IRError("the tensor received is not the tensor sent: hashes differ")
                store.put(h, a, a.nbytes)
            if (a := store.get(h)) is None:
                missing.append(h)
            xs.append(a)
        names.append(h)
    if missing:
        return {"ok": False, "error": "tensors or graphs are no longer here", "missing": missing}, []
    graphs = {int(w): store.get(h) for w, h in head["widths"]}
    widths, axes = [int(w) for w, _ in head["widths"]], [i["axis"] for i in head["inputs"]]
    total, tile = sum(widths), int(head["tile"])
    if not widths or tile < 1:
        raise IRError("a lease has at least one tile, of at least one element")
    for w, g in graphs.items():
        if len(g.inputs) != len(xs):
            raise IRError("the inputs do not match the graph")
        for (d, s), a, ax, h in zip(g.inputs, xs, axes, names):
            want = s if ax is None else (*s[:ax], total, *s[ax + 1:])
            if a.dtype != d.storage or a.shape != want or (ax is not None and s[ax] != w):
                raise IRError("the inputs do not match the graph")
            if (h, d.name) not in store.held:
                if not d.holds(a):
                    raise IRError("an input holds a value that its carrier does not have")
                if h is not None:
                    store.held.add((h, d.name))
    folds = {int(k): op for k, op in head["folds"]}
    if any(not g.outputs[k].dtype.exact for g in graphs.values() for k in folds):
        raise IRError("only exact carriers are combined on a worker")
    target = head.get("target")
    # No queueing: whether this machine is fit for work was settled when it joined.
    step = rt.stepper(Policy((target,) if target else (), queue_s=0.0, options=(("heat_wait", HEAT_WAIT_S),)))
    parts, tallies = run_tiles(graphs.__getitem__, axes, xs, widths, folds, step, tile)
    store.trim()
    return {"ok": True, "parts": [[at for at, _ in slot] for slot in parts], "tallies": {h: asdict(t) for h, t in tallies.items()}}, [x for slot in parts for _, x in slot]


def serve(fin, fout, rt: Runtime, expected: str | None = None) -> None:
    store = Store(min(STORE_BYTES, memory.limit() // 4))

    def reply(head: dict, arrays=()):
        heat, source = thermal.level()
        wire.write(fout, {"protocol": PROTOCOL, "heat": heat, "heat_source": source, **head}, arrays)

    while (msg := wire.read(fin)) is not None:
        head, arrays = msg
        try:
            if head.get("op") == HELLO:
                ok = hello_ok(head, expected)
                wire.write(fout, hello_reply(ok))
                if not ok:
                    return
                continue
            if head.get("op") == "probe":
                up = [n for n, b in rt.router.backends.items() if n != "oracle" and b.probe().available]
                reply({"ok": True, "targets": up, **host_telemetry()})
                continue
            if head.get("op") == "tiles":
                reply(*_tiles(head, arrays, rt, store))
                continue
            g = Graph.from_json(head["graph"], head["hash"])
            want = [(d.storage, s) for d, s in g.inputs]
            if [(a.dtype, a.shape) for a in arrays] != want:
                raise IRError("the inputs do not match the graph")
            if not all(d.holds(a) for a, (d, _) in zip(arrays, g.inputs)):
                raise IRError("an input holds a value that its carrier does not have")
            target = head.get("target")
            t0 = time.perf_counter()
            outs, (rec,) = rt.run_encoded(g, arrays, Policy((target,) if target else (), options=(("heat_wait", HEAT_WAIT_S),)))
            reply({"ok": True, "label": rec.label, "device": rec.device, "precision": rec.precision, "kernel_s": rec.kernel_s,
                              "compile_s": rec.compile_s, "wall_s": time.perf_counter() - t0, "counters": dict(rec.counters),
                              "notes": list(rec.notes)}, outs)
        except (BackendError, IRError, RoutingError, KeyError, IndexError, StopIteration, AttributeError, ValueError, TypeError, MemoryError) as e:
            reply({"ok": False, "error": f"{type(e).__name__}: {e}"[:2000], "retryable": bool(getattr(e, "retryable", False))})


def _lan_client(ip: str) -> bool:
    from .backends.remote import is_lan

    return ip in ("127.0.0.1", "::1") or is_lan(ip)


def _accept_hello(fin, fout, expected: str) -> bool:
    """A tokened listener wants hello before any work."""
    msg = wire.read(fin)
    if msg is None:
        return False
    ok = hello_ok(msg[0], expected)
    wire.write(fout, hello_reply(ok))
    return ok


def listen(bind: str) -> None:
    """Serve the worker protocol on TCP. Only this machine and the LAN may connect."""
    import socket

    host, _, port_s = bind.rpartition(":")
    host, port = (host or "0.0.0.0").strip("[]"), int(port_s)
    thermal.PAUSE_S = min(thermal.PAUSE_S, PAUSE_S)
    expected = load_token()
    rt = _local_runtime()
    sock = socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, port))
    sock.listen(8)
    bound = sock.getsockname()
    print(f"listening {bound[0]}:{bound[1]}", file=sys.stderr, flush=True)
    held: dict = {"advert": discovery.NullAdvert()}

    def publish():  # Bonjour must not hold accept: a slow register would stall every client
        held["advert"] = discovery.advertise(bound[1])
        if why := getattr(held["advert"], "why", ""):
            print(f"not advertising: {why}", file=sys.stderr, flush=True)

    threading.Thread(target=publish, daemon=True, name="ocompute-advertise").start()
    try:
        while True:
            conn, addr = sock.accept()
            if not _lan_client(addr[0]):
                conn.close()
                continue
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            try:
                fin, fout = conn.makefile("rb"), conn.makefile("wb")
                if expected is not None and not _accept_hello(fin, fout, expected):
                    continue
                serve(fin, fout, rt, expected)
            except (BrokenPipeError, ConnectionResetError, OSError, ValueError):
                pass
            finally:
                conn.close()
    except KeyboardInterrupt:
        pass
    finally:
        held["advert"].close()
        sock.close()
        rt.close()


def main() -> None:
    # Keep the stream clean: anything a library prints goes to stderr.
    thermal.PAUSE_S = min(thermal.PAUSE_S, PAUSE_S)
    if len(sys.argv) >= 2 and sys.argv[1] == "--listen":
        if len(sys.argv) != 3:
            raise SystemExit("usage: python3 -m ocompute.worker --listen host:port")
        return listen(sys.argv[2])
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    rt = _local_runtime()
    try:
        serve(sys.stdin.buffer, out, rt)
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    finally:
        rt.close()


if __name__ == "__main__":
    main()
