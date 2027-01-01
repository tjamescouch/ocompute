"""Keep a worker listening after login: one install, then it stays up.

    python3 -m ocompute.node install
    python3 -m ocompute.node uninstall
    python3 -m ocompute.node status

Plist and systemd unit text are pure functions of a Service config. This
module's `install` / `uninstall` write those files and call launchctl or
systemctl.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
from dataclasses import dataclass
from xml.sax.saxutils import escape

from .token import ensure_token, load_token, token_path

LABEL = "com.ocompute.worker"
UNIT = "ocompute-worker.service"
DEFAULT_BIND = "0.0.0.0:7420"


@dataclass(frozen=True)
class Service:
    python: str
    src: str
    bind: str
    log: str
    label: str = LABEL
    unit: str = UNIT


def current_service(bind: str = DEFAULT_BIND, home: pathlib.Path | None = None) -> Service:
    home = home or pathlib.Path.home()
    src = str(pathlib.Path(__file__).resolve().parents[1])
    if sys.platform == "darwin":
        log = str(home / "Library" / "Logs" / "ocompute-worker.log")
    else:
        log = str(home / ".local" / "state" / "ocompute" / "worker.log")
    return Service(python=sys.executable, src=src, bind=bind, log=log)


def plist_path(home: pathlib.Path | None = None) -> pathlib.Path:
    return (home or pathlib.Path.home()) / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def unit_path(home: pathlib.Path | None = None) -> pathlib.Path:
    return (home or pathlib.Path.home()) / ".config" / "systemd" / "user" / UNIT


def launchd_plist(cfg: Service) -> str:
    """A LaunchAgent: RunAtLoad, KeepAlive, logs to the configured file."""
    py, src, bind, log, label = (escape(x) for x in (cfg.python, cfg.src, cfg.bind, cfg.log, cfg.label))
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>{label}</string>
  <key>ProgramArguments</key>
  <array>
    <string>{py}</string>
    <string>-m</string>
    <string>ocompute.worker</string>
    <string>--listen</string>
    <string>{bind}</string>
  </array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>PYTHONPATH</key>
    <string>{src}</string>
  </dict>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <true/>
  <key>StandardOutPath</key>
  <string>{log}</string>
  <key>StandardErrorPath</key>
  <string>{log}</string>
</dict>
</plist>
"""


def systemd_unit(cfg: Service) -> str:
    """A systemd --user unit: restart always, logs to the configured file."""
    return f"""[Unit]
Description=ocompute worker
After=network-online.target

[Service]
ExecStart={cfg.python} -m ocompute.worker --listen {cfg.bind}
Environment=PYTHONPATH={cfg.src}
Restart=always
RestartSec=2
StandardOutput=append:{cfg.log}
StandardError=append:{cfg.log}

[Install]
WantedBy=default.target
"""


def _write(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True)


def install_darwin(cfg: Service, home: pathlib.Path | None = None) -> pathlib.Path:
    home = home or pathlib.Path.home()
    path = plist_path(home)
    pathlib.Path(cfg.log).parent.mkdir(parents=True, exist_ok=True)
    _write(path, launchd_plist(cfg))
    uid = os.getuid()
    _run(["launchctl", "bootout", f"gui/{uid}/{cfg.label}"])
    loaded = _run(["launchctl", "bootstrap", f"gui/{uid}", str(path)])
    if loaded.returncode:
        loaded = _run(["launchctl", "load", "-w", str(path)])
        if loaded.returncode:
            raise SystemExit(f"launchctl could not load {path}: {(loaded.stderr or loaded.stdout).strip()}")
    return path


def uninstall_darwin(home: pathlib.Path | None = None) -> None:
    home = home or pathlib.Path.home()
    path = plist_path(home)
    uid = os.getuid()
    _run(["launchctl", "bootout", f"gui/{uid}/{LABEL}"])
    _run(["launchctl", "unload", str(path)])
    path.unlink(missing_ok=True)


def install_linux(cfg: Service, home: pathlib.Path | None = None) -> pathlib.Path:
    home = home or pathlib.Path.home()
    path = unit_path(home)
    pathlib.Path(cfg.log).parent.mkdir(parents=True, exist_ok=True)
    _write(path, systemd_unit(cfg))
    _run(["systemctl", "--user", "daemon-reload"])
    started = _run(["systemctl", "--user", "enable", "--now", cfg.unit])
    if started.returncode:
        raise SystemExit(f"systemctl --user could not start {cfg.unit}: {(started.stderr or started.stdout).strip()}\n"
                         f"the unit is at {path}; start a user session, or run: systemctl --user enable --now {cfg.unit}")
    return path


def uninstall_linux(home: pathlib.Path | None = None) -> None:
    home = home or pathlib.Path.home()
    path = unit_path(home)
    _run(["systemctl", "--user", "disable", "--now", UNIT])
    path.unlink(missing_ok=True)
    _run(["systemctl", "--user", "daemon-reload"])


def install(bind: str = DEFAULT_BIND) -> pathlib.Path:
    ensure_token()
    cfg = current_service(bind)
    if sys.platform == "darwin":
        return install_darwin(cfg)
    if sys.platform.startswith("linux"):
        return install_linux(cfg)
    # TODO: Windows service, or another supervisor, once those hosts join the fleet.
    raise SystemExit(f"TODO: node install is not written for {sys.platform}; "
                     "run python3 -m ocompute.worker --listen 0.0.0.0:7420 by hand")


def uninstall() -> None:
    if sys.platform == "darwin":
        return uninstall_darwin()
    if sys.platform.startswith("linux"):
        return uninstall_linux()
    raise SystemExit(f"TODO: node uninstall is not written for {sys.platform}")


def status_lines(home: pathlib.Path | None = None) -> list[str]:
    home = home or pathlib.Path.home()
    lines = []
    if sys.platform == "darwin":
        path = plist_path(home)
        lines.append(f"launch agent: {path} ({'present' if path.is_file() else 'absent'})")
        printed = _run(["launchctl", "print", f"gui/{os.getuid()}/{LABEL}"])
        lines.append("launchd: " + ("loaded" if printed.returncode == 0 else "not loaded"))
    elif sys.platform.startswith("linux"):
        path = unit_path(home)
        lines.append(f"systemd unit: {path} ({'present' if path.is_file() else 'absent'})")
        active = _run(["systemctl", "--user", "is-active", UNIT])
        state = (active.stdout or active.stderr or "unknown").strip() or "unknown"
        lines.append(f"systemd: {state}")
    else:
        lines.append(f"TODO: no service supervisor for {sys.platform}")
    tok = token_path()
    lines.append(f"fleet token: {tok} ({'present' if load_token(tok) else 'absent'})")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m ocompute.node", description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=("install", "uninstall", "status"))
    ap.add_argument("--bind", default=DEFAULT_BIND, help="worker listen address (install)")
    a = ap.parse_args(argv)
    if a.command == "install":
        path = install(a.bind)
        print(f"installed {path}")
        print(f"fleet token: {token_path()}")
        print("copy that token file to the coordinator once, then it can --discover this machine")
        return 0
    if a.command == "uninstall":
        uninstall()
        print("uninstalled")
        return 0
    for line in status_lines():
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
