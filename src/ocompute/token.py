"""A shared fleet token, so a listening worker is not open to the whole LAN.

The token lives at `~/.config/ocompute/fleet.token` (mode 600), or under
`$OCOMPUTE_CONFIG`. Handshake helpers are pure: they take the expected token
and a message, and say whether to accept. File I/O stays at the edges.
"""
from __future__ import annotations

import hmac
import os
import pathlib
import secrets

from .backends.base import PROTOCOL

TOKEN_NAME = "fleet.token"
HELLO = "hello"


def config_dir() -> pathlib.Path:
    if p := os.environ.get("OCOMPUTE_CONFIG"):
        return pathlib.Path(p)
    return pathlib.Path("~/.config/ocompute").expanduser()


def token_path(directory: pathlib.Path | None = None) -> pathlib.Path:
    return (directory or config_dir()) / TOKEN_NAME


def usable(text: str) -> str | None:
    key = (text or "").strip()
    return key if len(key) >= 20 else None


def load_token(path: pathlib.Path | None = None) -> str | None:
    """The fleet token if the file holds one, else None. Missing file: tokenless."""
    try:
        return usable((path or token_path()).read_text())
    except OSError:
        return None


def ensure_token(path: pathlib.Path | None = None) -> str:
    """This fleet's token, made on first use and readable only by its owner."""
    path = path or token_path()
    for _ in range(100):
        try:
            if key := usable(path.read_text()):
                return key
        except FileNotFoundError:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".fleet-{secrets.token_hex(4)}")
            try:
                tmp.touch(0o600)
                tmp.write_text(secrets.token_urlsafe(24) + "\n")
                os.chmod(tmp, 0o600)
                os.link(tmp, path)  # whole or not at all, and never over another process's token
            except FileExistsError:
                pass
            finally:
                tmp.unlink(missing_ok=True)
            continue
        break
    raise RuntimeError(f"{path} holds no usable fleet token; delete it to make a new one")


def tokens_match(got: object, expected: str) -> bool:
    if not isinstance(got, str) or not expected:
        return False
    a, b = got.encode(), expected.encode()
    if len(a) != len(b):
        hmac.compare_digest(b, b)
        return False
    return hmac.compare_digest(a, b)


def hello_head(token: str) -> dict:
    return {"op": HELLO, "token": token, "protocol": PROTOCOL}


def hello_ok(head: dict, expected: str | None) -> bool:
    """Whether a hello is acceptable. No expected token: any hello, or none."""
    if expected is None:
        return True
    return head.get("op") == HELLO and tokens_match(head.get("token"), expected)


def hello_reply(ok: bool) -> dict:
    if ok:
        return {"ok": True, "protocol": PROTOCOL}
    return {"ok": False, "error": "fleet token required", "protocol": PROTOCOL}
