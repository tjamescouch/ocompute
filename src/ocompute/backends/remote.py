"""Other machines: LAN nodes over SSH, and paid ones under a budget.

Both speak to `python3 -m ocompute.worker` through a child process's pipes.
"""
from __future__ import annotations

import contextlib
import ipaddress
import json
import os
import pathlib
import queue
import shlex
import socket
import subprocess
import sys
import tempfile
import threading
import time

from .. import memory, wire
from ..cluster import Tally, cut
from ..ir import Graph
from .base import PROTOCOL, Artifact, Backend, BackendError, RawResult, Telemetry

BUSY_S = 0.5  # how long a probe waits for the line to a worker
GRACE_S = 30.0  # what a worker gets to finish a lease that its job no longer needs; it may be compiling


class _Pipe:
    """A worker behind a command. One request at a time, each with a deadline."""

    def __init__(self, command: list[str], env: dict | None = None):
        self.command, self.env = command, env
        self.has: set[str] = set()  # tensors and graphs this worker was sent, by hash
        self.proc: subprocess.Popen | None = None
        self.answers: queue.Queue = queue.Queue()
        self.err = None
        self.over = None  # says whether the job behind the current request has ended

    def open(self):
        if self.proc and self.proc.poll() is None:
            return
        self.close()
        self.err = tempfile.TemporaryFile()
        try:
            self.proc = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err,
                                         env={**os.environ, **self.env} if self.env else None)
        except OSError as e:
            raise BackendError(f"could not start the worker: {e.strerror}") from None
        self.answers, self.has = queue.Queue(), set()
        threading.Thread(target=self._listen, args=(self.proc, self.answers), daemon=True).start()

    @staticmethod
    def _listen(proc, answers):
        try:
            while (m := wire.read(proc.stdout)) is not None:
                answers.put(m)
        except (ValueError, OSError, KeyError) as e:
            answers.put(e)
        answers.put(None)

    @contextlib.contextmanager
    def serving(self, over):
        self.over = over
        try:
            yield
        finally:
            self.over = None

    def ask(self, head: dict, arrays=(), timeout: float = 60.0):
        """The worker's answer. Once `self.over()` says that nobody needs it, a worker
        that stays silent for `GRACE_S` more is taken to be hung, and stopped."""
        self.open()
        over, end = self.over, time.monotonic() + timeout
        failed = []

        def send():  # a stalled link must not hold the caller past its deadline
            try:
                wire.write(self.proc.stdin, head, arrays)
            except (OSError, ValueError) as e:
                failed.append(e)

        threading.Thread(target=send, daemon=True).start()
        idle = False
        while True:
            left = max(0.01, end - time.monotonic())
            try:
                got = self.answers.get(timeout=left if idle or over is None else min(left, 0.25))
                break
            except queue.Empty:
                if time.monotonic() >= end:
                    self.close()
                    raise BackendError("the worker was still silent after its job had ended" if idle else f"the worker did not answer in {timeout:.3g} s", retryable=True) from None
            if not idle and over is not None and over():
                idle, end = True, min(end, time.monotonic() + GRACE_S)
        if got is None or isinstance(got, Exception):
            said = self.said()
            self.close()
            raise BackendError(f"the worker stopped: {got or said or 'no message'}", retryable=True)
        return got

    def said(self) -> str:
        self.err.seek(0)
        lines = self.err.read()[-4000:].decode(errors="replace").strip().splitlines()
        return lines[-1][:300] if lines else ""

    def close(self):
        p, self.proc = self.proc, None
        if p:
            p.kill()
            p.wait()
            for f in (p.stdin, p.stdout):
                try:
                    f.close()
                except OSError:
                    pass
        if self.err:
            self.err.close()
            self.err = None


class _SockPipe:
    """A worker listening on a LAN address. Same ask/close contract as `_Pipe`."""

    def __init__(self, host: str, port: int):
        self.host, self.port = host, int(port)
        self.command = [f"{host}:{port}"]
        self.has: set[str] = set()
        self.sock: socket.socket | None = None
        self.fin = self.fout = None
        self.answers: queue.Queue = queue.Queue()
        self.err = None
        self.over = None  # says whether the job behind the current request has ended
        self.proc = None  # RemoteBackend.heat looks at pipe.proc

    def open(self):
        if self.sock is not None:
            return
        self.close()
        try:
            sock = socket.create_connection((self.host, self.port), timeout=8)
        except OSError as e:
            raise BackendError(f"could not reach {self.host}:{self.port}: {e.strerror}", retryable=True) from None
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock, self.fin, self.fout = sock, sock.makefile("rb"), sock.makefile("wb")
        self.answers, self.has = queue.Queue(), set()
        self.proc = _SockProc(sock)
        threading.Thread(target=self._listen, args=(self.fin, self.answers), daemon=True).start()

    @staticmethod
    def _listen(fin, answers):
        try:
            while (m := wire.read(fin)) is not None:
                answers.put(m)
        except (ValueError, OSError, KeyError) as e:
            answers.put(e)
        answers.put(None)

    @contextlib.contextmanager
    def serving(self, over):
        self.over = over
        try:
            yield
        finally:
            self.over = None

    def ask(self, head: dict, arrays=(), timeout: float = 60.0):
        """The worker's answer. Once `self.over()` says that nobody needs it, a worker
        that stays silent for `GRACE_S` more is taken to be hung, and stopped."""
        self.open()
        over, end = self.over, time.monotonic() + timeout

        def send():  # a stalled link must not hold the caller past its deadline
            try:
                wire.write(self.fout, head, arrays)
            except (OSError, ValueError):
                pass

        threading.Thread(target=send, daemon=True).start()
        idle = False
        while True:
            left = max(0.01, end - time.monotonic())
            try:
                got = self.answers.get(timeout=left if idle or over is None else min(left, 0.25))
                break
            except queue.Empty:
                if time.monotonic() >= end:
                    self.close()
                    raise BackendError("the worker was still silent after its job had ended" if idle else f"the worker did not answer in {timeout:.3g} s", retryable=True) from None
            if not idle and over is not None and over():
                idle, end = True, min(end, time.monotonic() + GRACE_S)
        if got is None or isinstance(got, Exception):
            said = self.said()
            self.close()
            raise BackendError(f"the worker stopped: {got or said or 'no message'}", retryable=True)
        return got

    def said(self) -> str:
        return ""

    def close(self):
        sock, self.sock, self.proc = self.sock, None, None
        for f in (self.fin, self.fout):
            if f:
                try:
                    f.close()
                except OSError:
                    pass
        self.fin = self.fout = None
        if sock:
            try:
                sock.close()
            except OSError:
                pass


class _SockProc:
    """Stand-in so heat checks can see whether the socket is still open."""

    def __init__(self, sock: socket.socket):
        self.sock = sock

    def poll(self):
        try:
            return None if self.sock.fileno() >= 0 else 1
        except OSError:
            return 1


class RemoteBackend(Backend):
    local = False
    capabilities = frozenset({"remote", "fp64", "exact"})  # the far router keeps the precision rules
    latency_s, ops_per_s, bytes_per_s = 5e-3, 3e11, 1e8

    def __init__(self, name: str, command: list[str], timeout: float = 600.0, target: str | None = None, env: dict | None = None):
        super().__init__()
        self.name = self.label = self.host = name
        self._heat: tuple[int | None, str] = (None, "not heard from yet")
        self._heard = float("-inf")
        self._asking = False
        self.pipe, self.timeout, self.target = _Pipe(command, env), timeout, target
        self._seen: tuple[float, Telemetry] | None = None
        self._busy_until = 0.0

    def _talk(self, head: dict, arrays=(), timeout: float = 60.0) -> tuple[dict, list]:
        """One exchange with a worker that speaks as we do. Every reply says how hot it is."""
        h, outs = self.pipe.ask(head, arrays, timeout)
        if (theirs := h.get("protocol", 1)) != PROTOCOL:
            self.pipe.close()
            raise BackendError(f"{self.name} speaks worker protocol {theirs} and this side speaks {PROTOCOL}; update ocompute so that both are the same version")
        self._heat, self._heard = (h.get("heat"), f"{self.name}: {h.get('heat_source')}"), time.monotonic()
        return h, outs

    def heat(self) -> tuple[int | None, str]:
        """The far machine's heat as last heard. Asks again only if the line is
        open and idle, and never waits: a busy worker watches its own heat."""
        proc = self.pipe.proc
        if time.monotonic() - self._heard > 1 and not self._asking and proc and proc.poll() is None:
            self._asking = True

            def ask():
                try:
                    if self.lock.acquire(blocking=False):
                        try:
                            if self.pipe.proc is proc:
                                self._talk({"op": "probe"}, timeout=20)
                        except BackendError as e:
                            self._heat = None, f"{self.name}: {e}"
                        finally:
                            self.lock.release()
                finally:
                    self._asking = False

            threading.Thread(target=ask, name="ocompute-heat", daemon=True).start()
        return self._heat

    def probe(self) -> Telemetry:
        # Leases are short, so a line held for longer is a long run or a hung worker.
        # Neither may hold up a caller who could go elsewhere.
        if not self.lock.acquire(timeout=0.0 if time.monotonic() < self._busy_until else BUSY_S):
            self._busy_until = time.monotonic() + 1
            return Telemetry(True, device=self.name, busy="busy with another run, or hung")
        try:
            if self._seen and time.monotonic() - self._seen[0] < (0.5 if self._seen[1].throttled else 5):
                return self._seen[1]
            try:
                h, _ = self._talk({"op": "probe"}, timeout=20)
                t = Telemetry(True, "", f"{self.name} ({', '.join(h['targets'])})", h["load"], h["mem_free"], h["disk_free"], h["throttled"],
                              *self._heat)
            except (BackendError, KeyError) as e:
                t = Telemetry(False, f"no worker: {e}")
            self._seen = (time.monotonic(), t)
            return t
        finally:
            self.lock.release()

    def compile(self, g: Graph, tier: int = 1) -> Artifact:
        return Artifact(self.name, g.hash, tier, self.label, g, g.to_json())  # compiled, and cached, on the far side

    def execute(self, art: Artifact, inputs) -> RawResult:
        return self._ask(art, inputs, self.timeout)

    def _ask(self, art, inputs, timeout) -> RawResult:
        with self.lock:
            h, outs = self._talk({"op": "run", "graph": art.source, "hash": art.ir_hash, "target": self.target}, inputs, timeout)
        if not h.get("ok"):
            raise BackendError(f"{self.name}: {h.get('error')}", retryable=bool(h.get("retryable")))
        c = {"remote_wall_s": round(h["wall_s"], 6), "remote_compile_s": round(h["compile_s"], 6), **h["counters"]}
        return RawResult(outs, h["kernel_s"], f"{self.name}: {h['device']}", h["precision"], c, h["notes"], f"{self.name}/{h['label']}")

    def run_lease(self, graphs: dict[int, Graph], axes, arrays, start: int, stop: int, widths, folds, name, tile: int, over=None) -> tuple[list, dict[str, Tally]]:
        """Tiles of one lease in one round trip. A graph, and an input that every
        tile reads whole, goes over the link once and is then known by its hash."""
        with self.lock, self.pipe.serving(over):
            if over is not None and over():  # while this waited for the line
                raise BackendError(f"{self.name}: the job ended first", retryable=True)
            self.pipe.open()
            for again in (False, True):
                known = set() if again else self.pipe.has
                inputs, send, new = [], [], set()
                for i, (a, ax) in enumerate(zip(arrays, axes)):
                    if ax is not None or a.nbytes < 4096:
                        inputs.append({"axis": ax})
                        send.append(cut(a, ax, start, stop))
                        continue
                    h = name(i)
                    inputs.append({"axis": None, "blob": h, "sent": h not in known | new})
                    if h not in known | new:
                        send.append(a)
                        new.add(h)
                sent = {g.hash: None if g.hash in known else g.to_json() for g in graphs.values()}
                new |= {h for h, t in sent.items() if t}
                h, outs = self._talk({"op": "tiles", "graphs": sent, "widths": [[w, graphs[w].hash] for w in widths], "inputs": inputs,
                                         "folds": sorted(folds.items()), "tile": tile, "target": self.target}, send, self.timeout)
                if h.get("ok"):
                    self.pipe.has |= new
                    break
                if again or "missing" not in h:  # a worker forgets when it runs short of room
                    raise BackendError(f"{self.name}: {h.get('error')}", retryable=bool(h.get("retryable")))
                self.pipe.has = set()
        it = iter(outs)
        parts = [[(at, next(it)) for at in slot] for slot in h["parts"]]
        tallies = {k: Tally(**t) for k, t in h["tallies"].items()}
        for t in tallies.values():
            t.labels, t.devices = [f"{self.name}/{x}" for x in t.labels], [f"{self.name}: {x}" for x in t.devices]
        return parts, tallies

    def close(self):
        self.pipe.close()


def local_workers(n: int, threads: int | None = None, target: str | None = "cpu") -> list[RemoteBackend]:
    """`n` worker processes on this machine, named `local-0` and up: a cluster to
    try things on. The cores are divided among them unless `threads` says."""
    if n < 1:
        raise ValueError("local_workers needs at least one worker")
    src = str(pathlib.Path(__file__).resolve().parents[2])
    env = {"OCOMPUTE_THREADS": str(threads or max(1, (os.cpu_count() or 1) // n)), "PYTHONPATH": os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH")])),
           "OCOMPUTE_MEMORY": str(max(1, memory.limit() // n))}  # together they get what one process would
    made = [RemoteBackend(f"local-{i}", [sys.executable, "-m", "ocompute.worker"], target=target, env=env) for i in range(n)]
    for b in made:
        b.local, b.host = True, "local"  # they share this machine's heat
    return made


# ---------------------------------------------------------------- the LAN

_LAN = [ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16", "fe80::/10", "fc00::/7")]
_TAILSCALE = ipaddress.ip_network("fd7a:115c:a1e0::/48")
REGISTRY = pathlib.Path("~/.config/command-center/nodes.json").expanduser()


def is_lan(ip: str) -> bool:
    try:
        a = ipaddress.ip_address(ip.partition("%")[0])
    except ValueError:
        return False
    return any(a.version == n.version and a in n for n in _LAN) and not (a.version == 6 and a in _TAILSCALE)


def lan_address(host: str) -> str:
    """The verified LAN address of a node. Command Center's rule: a private
    address, or one `.local` label that resolves to nothing else."""
    if is_lan(host):
        return host
    label, _, rest = host.rstrip(".").partition(".")
    if rest.lower() != "local" or not label:
        raise BackendError(f"{host} is not a LAN address or a .local name")
    try:
        found = {r[4][0] for r in socket.getaddrinfo(host, 22, type=socket.SOCK_STREAM)}
    except OSError:
        raise BackendError(f"{host} does not resolve", retryable=True) from None
    if not found or not all(is_lan(ip) for ip in found):
        raise BackendError(f"{host} resolves outside the LAN")
    return sorted(found, key=lambda ip: (":" in ip, ip))[0]


def ssh_command(node: dict, registry: pathlib.Path, python: str) -> list[str]:
    """Command Center's hardened SSH: pinned host keys, no config, no forwarding."""
    host, port, user = str(node["host"]), int(node.get("port") or 22), str(node["user"])
    if not user or user.startswith("-") or any(c.isspace() or c == "@" for c in user):
        raise BackendError("this node's user name is not valid")
    opts = {"BatchMode": "yes", "StrictHostKeyChecking": "yes", "UserKnownHostsFile": f'"{registry.parent / "known_hosts"}"', "GlobalKnownHostsFile": "/dev/null",
            "HostKeyAlias": host if port == 22 else f"[{host}]:{port}", "ControlMaster": "no", "IdentitiesOnly": "yes", "PubkeyAuthentication": "yes",
            "PasswordAuthentication": "no", "KbdInteractiveAuthentication": "no", "GSSAPIAuthentication": "no", "ProxyCommand": "none",
            "ProxyJump": "none", "ClearAllForwardings": "yes", "ForwardAgent": "no", "ForwardX11": "no", "ConnectTimeout": "8", "ServerAliveInterval": "5"}
    cmd = ["ssh", "-F", "/dev/null", "-T", "-e", "none", "-p", str(port), "-l", user]
    if node.get("identity_file"):
        cmd += ["-i", os.path.expanduser(str(node["identity_file"]))]
    for k, v in opts.items():
        cmd += ["-o", f"{k}={v}"]
    return [*cmd, "--", lan_address(host), f"{shlex.quote(python)} -m ocompute.worker"]


class LanBackend(RemoteBackend):
    """A LAN node's worker. Its address is checked again at each connection."""

    def __init__(self, name: str, node: dict, registry: pathlib.Path = REGISTRY, python: str = "python3"):
        super().__init__(f"lan-{name}", [])
        self.node, self.registry, self.python = node, registry, python

    def probe(self) -> Telemetry:
        try:
            if not self.pipe.proc or self.pipe.proc.poll() is not None:
                self.pipe.command = ssh_command(self.node, self.registry, self.python)
        except (BackendError, KeyError, ValueError) as e:
            return Telemetry(False, str(e))
        return super().probe()


def parse_node(text: str) -> tuple[str, int]:
    """`host:port` for a listening worker. Host must be this machine or the LAN."""
    host, _, port = text.strip().rpartition(":")
    if not host or not port.isdigit() or not (1 <= int(port) <= 65535):
        raise BackendError(f"{text!r} is not host:port")
    host = host.strip("[]")
    if host in ("localhost", "127.0.0.1", "::1") or is_lan(host):
        return host, int(port)
    try:
        found = {r[4][0] for r in socket.getaddrinfo(host, int(port), type=socket.SOCK_STREAM)}
    except OSError:
        raise BackendError(f"{host} does not resolve", retryable=True) from None
    if found and all(ip in ("127.0.0.1", "::1") or is_lan(ip) for ip in found):
        return host, int(port)
    raise BackendError(f"{host} is not a LAN address")


class TcpBackend(RemoteBackend):
    """A worker that listens, as `python3 -m ocompute.worker --listen host:port`."""

    def __init__(self, name: str, host: str, port: int, timeout: float = 600.0, target: str | None = None):
        Backend.__init__(self)
        self.name = self.label = self.host = name
        self._heat: tuple[int | None, str] = (None, "not heard from yet")
        self._heard = float("-inf")
        self._asking = False
        self.pipe, self.timeout, self.target = _SockPipe(host, port), timeout, target
        self._seen: tuple[float, Telemetry] | None = None
        self._busy_until = 0.0
        self.address = (host, int(port))


def lan_nodes(registry: pathlib.Path | str = REGISTRY, python: str = "python3") -> list[LanBackend]:
    """A backend per node in Command Center's registry, this machine excepted."""
    registry = pathlib.Path(registry)
    try:
        nodes = json.loads(registry.read_text())["nodes"]
    except (OSError, ValueError, KeyError) as e:
        raise BackendError(f"no Command Center registry at {registry}: {type(e).__name__}") from None
    return [LanBackend(n, v, registry, python) for n, v in sorted(nodes.items()) if not v.get("local")]


# ---------------------------------------------------------------- rented machines

TEARDOWN_S = 120
# Waits until our end of the pipe closes, which the kernel does for us however
# this process ends, then gives the machine back. In its own session, so that a
# Ctrl-C or a closed terminal does not reach it.
_KEEPER = f"""
import json, signal, subprocess, sys
for s in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGHUP", signal.SIGTERM)):
    signal.signal(s, signal.SIG_IGN)
name, command = json.loads(sys.stdin.buffer.readline())
sys.stdin.buffer.read()
try:
    r = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout={TEARDOWN_S})
    why = r.returncode and f"exit {{r.returncode}} {{r.stderr.decode(errors='replace').strip()[-300:]}}"
except (OSError, subprocess.TimeoutExpired) as e:
    why = type(e).__name__
if why:
    print(f"ocompute: the teardown of {{name}} failed ({{why}}). It may still be running, and costing money.", file=sys.stderr, flush=True)
sys.exit(3 if why else 0)
"""


class CloudBackend(RemoteBackend):
    """A rented machine reached by a command you supply, e.g. SSH to a GPU host.

    It costs `rate` units an hour from the moment the worker starts. A run needs
    `via name(budget=...)`; the session has its own cap. Reaching either cap,
    or `idle_s` without work, closes the worker and runs `teardown`.

    `teardown` is run by a small process of its own, started before the worker,
    so it runs too when this one exits, crashes or is killed. It cannot run if
    this whole computer stops: set a limit at the provider as well.
    """

    off_lan = True
    auto = False
    latency_s = 0.2

    def __init__(self, name: str, command: list[str], *, rate: float, session_budget: float, idle_s: float = 300.0, teardown: list[str] | None = None,
                 target: str | None = None):
        if rate <= 0 or session_budget <= 0:
            raise ValueError("a cloud target needs a positive rate and session budget")
        super().__init__(name, command, target=target)
        self.rate, self.session_budget, self.idle_s, self.teardown = rate, session_budget, idle_s, teardown
        self._spent, self._since, self._timer = 0.0, None, None
        self._keeper: subprocess.Popen | None = None

    @property
    def spent(self) -> float:
        with self.lock:
            return self._spent + (0 if self._since is None else (time.monotonic() - self._since) * self.rate / 3600)

    def _lease(self):
        if self._timer:
            self._timer.cancel()
            self._timer = None
        if self.teardown and (self._keeper is None or self._keeper.poll() is not None):
            try:
                self._keeper = subprocess.Popen([sys.executable, "-I", "-c", _KEEPER], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, start_new_session=True)
                self._keeper.stdin.write(json.dumps([self.name, self.teardown]).encode() + b"\n")
                self._keeper.stdin.flush()
            except OSError as e:
                raise BackendError(f"{self.name}: not started, as nothing could be set to tear it down: {e.strerror}") from None
        if self._since is None:
            self._since = time.monotonic()

    def _rest(self):
        if self._since is not None:
            left = (self.session_budget - self.spent) * 3600 / self.rate
            self._timer = threading.Timer(max(0.0, min(self.idle_s, left)), self._idle)
            self._timer.daemon = True
            self._timer.start()

    def _idle(self):
        with self.lock:
            if self._timer is threading.current_thread():
                self.close()

    def probe(self) -> Telemetry:
        # Never dials: a probe must not start the meter.
        left = self.session_budget - self.spent
        return Telemetry(left > 0, "" if left > 0 else f"the session budget of {self.session_budget:g} units is spent", self.name)

    def execute(self, art, inputs):
        raise BackendError(f"{self.name} runs only under a budget")

    def execute_with(self, art, inputs, policy) -> RawResult:
        if policy is None or policy.budget is None or self.name not in policy.targets:
            raise BackendError(f"{self.name} runs only when `via` names it with a budget")
        with self.lock:
            cap = min(float(policy.budget), self.session_budget - self.spent)
            if cap <= 0:
                raise BackendError(f"{self.name}: no budget left")
            before = self.spent
            self._lease()
            try:
                r = self._ask(art, inputs, cap * 3600 / self.rate)
            except BackendError as e:
                self.close()
                raise BackendError(f"{e} (budget {cap:.4g} units, spent {self.spent - before:.4g}; closed)") from None
            r.counters["units"] = round(self.spent - before, 9)
            r.counters["session_units"] = round(self.spent, 9)
            self._rest()
            return r

    def close(self):
        with self.lock:
            if self._timer:
                self._timer.cancel()
                self._timer = None
            was = self._since is not None
            if was:
                self._spent, self._since = self.spent, None
            super().close()
            keeper, self._keeper = self._keeper, None
            if keeper:
                self._give_back(keeper)

    def _give_back(self, keeper: subprocess.Popen):
        if keeper.poll() is not None:  # something killed it, so start another
            keeper = subprocess.Popen(keeper.args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, start_new_session=True)
            keeper.stdin.write(json.dumps([self.name, self.teardown]).encode() + b"\n")
        try:
            keeper.stdin.close()
            keeper.wait(TEARDOWN_S + 10)
        except (OSError, subprocess.TimeoutExpired):
            print(f"ocompute: the teardown of {self.name} did not finish. It may still be running, and costing money.", file=sys.stderr)
