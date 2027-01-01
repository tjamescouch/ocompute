"""LAN discovery of listening workers: advertise `_ocompute._tcp`, browse, add and remove.

Zeroconf is preferred. On macOS, `dns-sd` can advertise or browse if the
package is missing. Membership (`Watch`) talks to a browser object, so tests
inject a fake. Nothing here runs a kernel or writes a Witness.
"""
from __future__ import annotations

import shutil
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable, Protocol

from .backends.remote import is_lan

SERVICE = "_ocompute._tcp.local."
SERVICE_TYPE = "_ocompute._tcp"


@dataclass(frozen=True)
class Found:
    name: str
    host: str
    port: int

    @property
    def key(self) -> str:
        return f"{self.host}:{self.port}"


class Browser(Protocol):
    def start(self, on_add: Callable[[Found], None], on_remove: Callable[[str], None]) -> None: ...
    def stop(self) -> None: ...


def lan_host(host: str) -> bool:
    host = host.strip("[]").partition("%")[0]
    return host in ("127.0.0.1", "::1", "localhost") or is_lan(host)


def pick_host(addresses: list[str]) -> str | None:
    """A reachable LAN or loopback address, IPv4 first."""
    cleaned = []
    for raw in addresses:
        host = raw.strip("[]").partition("%")[0]
        if lan_host(host):
            cleaned.append(host)
    cleaned.sort(key=lambda h: (":" in h, h))
    return cleaned[0] if cleaned else None


def instance_name(host: str | None = None, port: int = 7420) -> str:
    label = (host or socket.gethostname() or "ocompute").split(".")[0]
    safe = "".join(c if c.isalnum() or c in "-_" else "-" for c in label) or "ocompute"
    return f"{safe}-{port}"


def local_ipv4() -> str:
    try:
        found = {r[4][0] for r in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET, socket.SOCK_STREAM)}
    except OSError:
        found = set()
    lan = sorted(ip for ip in found if is_lan(ip))
    if lan:
        return lan[0]
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("192.0.2.1", 80))  # TEST-NET; no packet is sent that matters
        ip = s.getsockname()[0]
        s.close()
        if is_lan(ip) or ip == "127.0.0.1":
            return ip
    except OSError:
        pass
    return "127.0.0.1"


# ---------------------------------------------------------------- membership (pure enough to test)


class Watch:
    """Adds and removes nodes as a browser reports them. Duplicate adds are ignored."""

    def __init__(self, browser: Browser, on_add: Callable[[Found], None], on_remove: Callable[[Found], None]):
        self.browser, self.on_add, self.on_remove = browser, on_add, on_remove
        self.known: dict[str, Found] = {}
        self.lock = threading.Lock()

    def start(self) -> None:
        self.browser.start(self._add, self._remove)

    def stop(self) -> None:
        self.browser.stop()

    def _add(self, node: Found) -> None:
        if not lan_host(node.host) or not (1 <= node.port <= 65535):
            return
        with self.lock:
            prev = self.known.get(node.name)
            if prev == node:
                return
            self.known[node.name] = node
        if prev is not None:
            self.on_remove(prev)
        self.on_add(node)

    def _remove(self, name: str) -> None:
        with self.lock:
            node = self.known.pop(name, None)
        if node is not None:
            self.on_remove(node)


# ---------------------------------------------------------------- advertise / browse (edges)


class Advert:
    def close(self) -> None:
        pass


class NullAdvert(Advert):
    def __init__(self, why: str = ""):
        self.why = why


class _ZeroconfAdvert(Advert):
    def __init__(self, zc, info):
        self.zc, self.info = zc, info

    def close(self) -> None:
        try:
            self.zc.unregister_service(self.info)
        except Exception:
            pass
        try:
            self.zc.close()
        except Exception:
            pass


class _ProcAdvert(Advert):
    def __init__(self, proc: subprocess.Popen):
        self.proc = proc

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(2)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def advertise(port: int, name: str | None = None, host: str | None = None) -> Advert:
    """Publish this worker. Failure is reported, and the worker still listens."""
    port = int(port)
    label = name or instance_name(port=port)
    ip = host or local_ipv4()
    try:
        return _advertise_zeroconf(label, ip, port)
    except Exception as e:
        zeroconf_why = str(e)
    if sys.platform == "darwin" and shutil.which("dns-sd"):
        try:
            return _advertise_dnssd(label, port)
        except Exception as e:
            return NullAdvert(f"dns-sd: {e}; zeroconf: {zeroconf_why}")
    return NullAdvert(zeroconf_why or "no zeroconf and no dns-sd")


def _advertise_zeroconf(label: str, ip: str, port: int) -> Advert:
    from zeroconf import ServiceInfo, Zeroconf

    packed = socket.inet_pton(socket.AF_INET6 if ":" in ip else socket.AF_INET, ip)
    info = ServiceInfo(SERVICE, f"{label}.{SERVICE}", addresses=[packed], port=port,
                       properties={"v": "1"}, server=f"{socket.gethostname()}.local.")
    zc = Zeroconf()
    zc.register_service(info)
    return _ZeroconfAdvert(zc, info)


def _advertise_dnssd(label: str, port: int) -> Advert:
    proc = subprocess.Popen(["dns-sd", "-R", label, SERVICE_TYPE, "local", str(port)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.05)
    if proc.poll() is not None:
        raise RuntimeError("dns-sd -R exited")
    return _ProcAdvert(proc)


class ZeroconfBrowser:
    def __init__(self):
        self.zc = None
        self.browser = None
        self._on_add = self._on_remove = None
        self._names: dict[str, Found] = {}

    def start(self, on_add, on_remove) -> None:
        from zeroconf import ServiceBrowser, ServiceListener, Zeroconf

        self._on_add, self._on_remove = on_add, on_remove
        watch = self

        class Listen(ServiceListener):
            def add_service(self, zc, type_, name):
                watch._seen(zc, type_, name)

            def update_service(self, zc, type_, name):
                watch._seen(zc, type_, name)

            def remove_service(self, zc, type_, name):
                watch._gone(name)

        self.zc = Zeroconf()
        self.browser = ServiceBrowser(self.zc, SERVICE, Listen())

    def _seen(self, zc, type_, name) -> None:
        info = zc.get_service_info(type_, name, timeout=2000)
        if info is None:
            return
        addrs = []
        for packed in info.addresses:
            try:
                addrs.append(socket.inet_ntop(socket.AF_INET6 if len(packed) == 16 else socket.AF_INET, packed))
            except (ValueError, OSError):
                continue
        host = pick_host(addrs)
        if host is None:
            return
        node = Found(name, host, int(info.port))
        self._names[name] = node
        self._on_add(node)

    def _gone(self, name: str) -> None:
        self._names.pop(name, None)
        self._on_remove(name)

    def stop(self) -> None:
        if self.browser:
            try:
                self.browser.cancel()
            except Exception:
                pass
            self.browser = None
        if self.zc:
            try:
                self.zc.close()
            except Exception:
                pass
            self.zc = None


class DnsSdBrowser:
    """macOS fallback: `dns-sd -B`, then `dns-sd -L` to resolve each instance."""

    def __init__(self):
        self.proc: subprocess.Popen | None = None
        self.thread: threading.Thread | None = None
        self.stop_flag = threading.Event()
        self._on_add = self._on_remove = None
        self._live: dict[str, Found] = {}

    def start(self, on_add, on_remove) -> None:
        self._on_add, self._on_remove = on_add, on_remove
        self.proc = subprocess.Popen(["dns-sd", "-B", SERVICE_TYPE, "local"],
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.thread = threading.Thread(target=self._read, daemon=True, name="ocompute-dnssd")
        self.thread.start()

    def _read(self) -> None:
        assert self.proc and self.proc.stdout
        for line in self.proc.stdout:
            if self.stop_flag.is_set():
                return
            parts = line.split()
            if len(parts) < 7 or parts[1] not in ("Add", "Rmv"):
                continue
            flag, name = parts[1], parts[-1]
            if flag == "Rmv":
                self._live.pop(name, None)
                self._on_remove(name)
                continue
            node = _resolve_dnssd(name)
            if node:
                self._live[name] = node
                self._on_add(node)

    def stop(self) -> None:
        self.stop_flag.set()
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None


def _resolve_dnssd(name: str) -> Found | None:
    try:
        proc = subprocess.Popen(["dns-sd", "-L", name, SERVICE_TYPE, "local"],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    except OSError:
        return None
    host, port = None, None
    deadline = time.monotonic() + 3
    try:
        assert proc.stdout
        while time.monotonic() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            if "can be reached at" in line:
                # Studio.local.:7420 (interface 4)
                bit = line.split("can be reached at", 1)[1].strip().split()[0]
                hostport, _, _ = bit.partition(" ")
                h, _, p = hostport.rstrip(".").rpartition(":")
                if p.isdigit():
                    host, port = h.rstrip("."), int(p)
                    break
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(1)
            except subprocess.TimeoutExpired:
                proc.kill()
    if not host or port is None:
        return None
    try:
        addrs = [r[4][0] for r in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)]
    except OSError:
        addrs = [host] if lan_host(host) else []
    picked = pick_host(addrs) or (host if lan_host(host) else None)
    return Found(name, picked, port) if picked else None


def browser() -> Browser:
    """A live browser. Prefers zeroconf; macOS may fall back to dns-sd."""
    try:
        import zeroconf  # noqa: F401
        return ZeroconfBrowser()
    except ImportError:
        pass
    if sys.platform == "darwin" and shutil.which("dns-sd"):
        return DnsSdBrowser()
    raise RuntimeError("discovery needs the zeroconf package (pip install 'ocompute[discover]')"
                       + (" or dns-sd" if sys.platform == "darwin" else ""))


def skip_self(node: Found, port: int | None = None) -> bool:
    """True if this advertisement is this machine's own listener."""
    if node.host in ("127.0.0.1", "::1"):
        return True
    mine = {local_ipv4(), "127.0.0.1"}
    try:
        mine |= {r[4][0] for r in socket.getaddrinfo(socket.gethostname(), None, type=socket.SOCK_STREAM)}
    except OSError:
        pass
    return node.host in mine and (port is None or node.port == port)
