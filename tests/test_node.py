"""LaunchAgent and systemd unit text: config in, file text out. No launchctl."""
import os
import stat

from ocompute.node import LABEL, Service, current_service, launchd_plist, plist_path, systemd_unit, unit_path
from ocompute.token import ensure_token, token_path


CFG = Service(python="/usr/bin/python3", src="/opt/ocompute/src", bind="0.0.0.0:7420",
              log="/Users/me/Library/Logs/ocompute-worker.log")


def test_launchd_plist_runs_the_worker_at_login_and_keeps_it_up():
    text = launchd_plist(CFG)
    assert text.startswith("<?xml")
    assert f"<string>{LABEL}</string>" in text
    assert "<string>/usr/bin/python3</string>" in text
    assert "<string>-m</string>" in text and "<string>ocompute.worker</string>" in text
    assert "<string>--listen</string>" in text and "<string>0.0.0.0:7420</string>" in text
    assert "<string>/opt/ocompute/src</string>" in text
    assert "<key>RunAtLoad</key>" in text and "<true/>" in text
    assert "<key>KeepAlive</key>" in text
    assert text.count("/Users/me/Library/Logs/ocompute-worker.log") == 2
    assert "<" not in CFG.python  # generation escaped nothing unexpected here
    dirty = Service(python="/tmp/a&b/python", src="/src", bind="0.0.0.0:1", log="/log")
    assert "/tmp/a&amp;b/python" in launchd_plist(dirty)


def test_systemd_unit_restarts_the_same_listen_command():
    cfg = Service(python="/usr/bin/python3", src="/opt/ocompute/src", bind="0.0.0.0:7420",
                  log="/home/me/.local/state/ocompute/worker.log")
    text = systemd_unit(cfg)
    assert "ExecStart=/usr/bin/python3 -m ocompute.worker --listen 0.0.0.0:7420" in text
    assert "Environment=PYTHONPATH=/opt/ocompute/src" in text
    assert "Restart=always" in text
    assert "WantedBy=default.target" in text
    assert "append:/home/me/.local/state/ocompute/worker.log" in text


def test_paths_and_current_service_use_this_interpreter(tmp_path):
    home = tmp_path / "home"
    assert plist_path(home) == home / "Library" / "LaunchAgents" / f"{LABEL}.plist"
    assert unit_path(home) == home / ".config" / "systemd" / "user" / "ocompute-worker.service"
    cfg = current_service(home=home)
    assert cfg.python and cfg.src and cfg.bind == "0.0.0.0:7420"
    assert cfg.log.endswith("ocompute-worker.log") or cfg.log.endswith("worker.log")


def test_ensure_token_is_mode_600(tmp_path, monkeypatch):
    monkeypatch.setenv("OCOMPUTE_CONFIG", str(tmp_path / "cfg"))
    path = token_path()
    key = ensure_token(path)
    assert len(key) >= 20
    assert path.is_file()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert ensure_token(path) == key
    assert oct(os.stat(path).st_mode & 0o777) == "0o600"
