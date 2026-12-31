"""ocompute as tools for Claude, or any other MCP client, over stdin and stdout.

    python3 -m ocompute.mcp [--lan]

It opens no port: whoever starts it is who may use it. `--lan` also puts the
machines in Command Center's registry to work. One JSON-RPC message a line. It
speaks MCP 2026-07-28, where every request says its version, and still answers
the `initialize` handshake of the versions before it.
"""
from __future__ import annotations

import json
import os
import sys
import threading

from . import __version__
from .backends.base import BackendError
from .jobs import MAX_BODY, RESERVED, JobError, Jobs
from .witness import scrub

MODERN = ("2026-07-28",)
LEGACY = ("2025-11-25", "2025-06-18", "2024-11-05")  # newest first
META = "io.modelcontextprotocol/"
INFO = {"name": "ocompute", "title": "ocompute", "version": __version__}
MAX_LINE = MAX_BODY
MAX_CALLS = 32  # tool calls in the air at once
SHOWN = 1000  # values in an answer; more are asked for by slice
SHOWN_JOBS = 50

INSTRUCTIONS = """ocompute runs array arithmetic on whatever machines it has. Say what to compute, never where.
A program is one expression over named inputs, e.g. "(a @ b + a).sum(0)"; `name = expression;` may come before it. Operators are numpy's, plus: """ + ", ".join(sorted(RESERVED)) + """.
A loop is iterate(lambda t, s: s * s + c, s0, 50), where t is the step number.
Set verify to have a second, independent implementation check the answer. `trust` says how that went: AGREE, DISAGREE, or UNVERIFIED if nobody checked."""

_ID = {"type": "string", "description": "The id that submit_job gave"}
TOOLS = [
    {"name": "submit_job", "title": "Compute something",
     "description": "Run an array program on the cluster and wait for it. If it is not done within wait_s, gives the job's id to ask about later. "
                    "The same job sent twice is answered from memory unless fresh is true. Finished jobs are kept until many newer ones have come, or the server stops.",
     "inputSchema": {"type": "object", "additionalProperties": False, "required": ["program"], "properties": {
         "program": {"type": "string", "description": 'An expression, e.g. "(a @ b + a).sum(0)" or "contract(d, d, \'min_plus\')" or "where(x < 0, 0, x)"'},
         "inputs": {"type": "object", "description": "Each input by the name the program uses", "additionalProperties": {
             "type": "object", "required": ["dtype"], "additionalProperties": False, "properties": {
                 "dtype": {"type": "string", "description": "f16 f32 f64 i32 i64 u32 u64 u1, gf(p) for a prime field, or q(m,n) for fixed point"},
                 "shape": {"type": "array", "items": {"type": "integer", "minimum": 1}, "description": "Needed except with nested data"},
                 "data": {"description": "Numbers, nested by row, or flat with a shape"},
                 "base64": {"type": "string", "description": "The raw little-endian values"},
                 "random": {"description": "A seed, or {seed, low, high}. Reals are uniform on [0, 1) by default; exact types cover their whole range"},
                 "zeros": {"const": True}, "iota": {"const": True, "description": "0, 1, 2, ... in row order"}}}},
         "verify": {"type": "boolean", "description": "Also have an independent, slower interpreter check the answer"},
         "fresh": {"type": "boolean", "description": "Run again even if the answer is known"},
         "wait_s": {"type": "number", "minimum": 0, "maximum": 50, "description": "How long to wait here; 20 by default"}}},
     "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}},
    {"name": "job_status", "title": "Check on jobs", "description": f"Where one job stands, or the newest {SHOWN_JOBS} if no id is given.",
     "inputSchema": {"type": "object", "additionalProperties": False, "properties": {
         "id": _ID, "wait_s": {"type": "number", "minimum": 0, "maximum": 50, "description": "Wait up to this long for it to finish; 0 by default"}}},
     "annotations": {"readOnlyHint": True, "openWorldHint": False}},
    {"name": "job_result", "title": "Read a job's answer",
     "description": f"The values, how far to trust them, and which machines computed them. An output of over {SHOWN} values comes as shape, type and hash; pass slice to read part of it.",
     "inputSchema": {"type": "object", "additionalProperties": False, "required": ["id"], "properties": {
         "id": _ID, "output": {"type": "integer", "minimum": 0, "description": "Which output, if the program gives several"},
         "slice": {"type": "string", "description": 'As in numpy, e.g. "0:4, :" or "2, 10:20"'}}},
     "annotations": {"readOnlyHint": True, "openWorldHint": False}},
    {"name": "cluster_status", "title": "See the machines", "description": "Each machine ocompute knows: whether it is usable, how loaded and how hot. Nothing here needs to be passed to submit_job.",
     "inputSchema": {"type": "object", "additionalProperties": False},
     "annotations": {"readOnlyHint": True, "openWorldHint": False}},
]


class _Fault(Exception):
    def __init__(self, code: int, msg: str, data=None):
        super().__init__(msg)
        self.code, self.data = code, data


def cluster_status(rt) -> dict:
    out = []
    for name, b in list(rt.router.backends.items()):
        if name == "oracle":
            continue
        try:
            t = b.probe()
            m = {"machine": name, "usable": t.available, "takes_work_unasked": bool(b.auto and not b.off_lan)}
            if t.available:
                m |= {"device": t.device, "load_per_core": round(t.load, 2), "throttled": t.throttled}
                m |= {"free_memory_gb": round(t.mem_free / 2**30, 1)} if t.mem_free < 1 << 60 else {}
                level, source = b.heat()
                m["heat"] = {"level": level, "says": source}
            else:
                m["why"] = scrub(t.reason)[:300]
        except Exception as e:  # noqa: BLE001 - one sick machine must not hide the rest
            m = {"machine": name, "usable": False, "why": scrub(f"{type(e).__name__}: {e}")[:300]}
        out.append(m)
    return {"machines": sorted(out, key=lambda m: not m["usable"])}


class Server:
    def __init__(self, fin, fout, jobs: Jobs):
        self.fin, self.fout, self.jobs = fin, fout, jobs
        self.writing, self.guard = threading.Lock(), threading.Lock()
        self.open: dict = {}  # request id -> cancelled?
        self.legacy = False

    # -- the wire

    def send(self, msg: dict) -> None:
        line = json.dumps({"jsonrpc": "2.0", **msg}, allow_nan=False).encode() + b"\n"  # json escapes newlines
        with self.writing:
            try:
                self.fout.write(line)
                self.fout.flush()
            except (OSError, ValueError):
                pass  # the client has gone; the end of stdin will say so too

    def fail(self, rid, code: int, msg: str, data=None) -> None:
        self.send({"id": rid, "error": {"code": code, "message": msg, **({"data": data} if data is not None else {})}})

    def serve(self) -> None:
        while line := self.fin.readline(MAX_LINE + 1):
            if len(line) > MAX_LINE:
                while line and not line.endswith(b"\n"):
                    line = self.fin.readline(1 << 20)
                self.fail(None, -32600, f"a message may be at most {MAX_LINE} bytes")
                continue
            if not line.strip():
                continue
            try:
                m = json.loads(line)
            except (ValueError, RecursionError):
                self.fail(None, -32700, "that line is not JSON")
                continue
            self.take(m)

    def take(self, m) -> None:
        if not isinstance(m, dict) or m.get("jsonrpc") != "2.0" or not isinstance(m.get("method"), str):
            if not (isinstance(m, dict) and ("result" in m or "error" in m)):
                self.fail(None, -32600, "not a JSON-RPC 2.0 request; one object a line")
            return
        params = m.get("params", {})
        if "id" not in m:
            if m["method"] == "notifications/cancelled" and isinstance(params, dict):
                with self.guard:
                    k = json.dumps(params.get("requestId"))
                    if k in self.open:
                        self.open[k] = True
            return
        rid = m["id"]
        if isinstance(rid, bool) or not isinstance(rid, (str, int)):
            return self.fail(None, -32600, "a request's id is text or a whole number")
        try:
            if not isinstance(params, dict):
                raise _Fault(-32602, "params is an object")
            modern = self.era(m["method"], params)
            if m["method"] != "tools/call":
                return self.send({"id": rid, "result": self.wrap(self.simple(m["method"], params, modern), modern)})
            name, args = params.get("name"), params.get("arguments", {})
            if name not in [t["name"] for t in TOOLS]:
                raise _Fault(-32602, f"Unknown tool: {str(name)[:100]}")
            if not isinstance(args, dict):
                raise _Fault(-32602, "arguments is an object")
            k = json.dumps(rid)
            with self.guard:
                if k in self.open:
                    raise _Fault(-32600, "that id is already in use")
                if len(self.open) >= MAX_CALLS:
                    raise _Fault(-32603, "too many calls at once")
                self.open[k] = False
        except _Fault as e:
            return self.fail(rid, e.code, str(e), e.data)
        # Off this thread, so that a cancellation or another question gets through meanwhile.
        threading.Thread(target=self.call, args=(rid, k, name, args, modern), daemon=True).start()

    # -- which protocol

    def era(self, method: str, params: dict) -> bool:
        meta = params.get("_meta")
        v = meta.get(META + "protocolVersion") if isinstance(meta, dict) else None
        if v is None:
            if method == "initialize" or method == "ping" or self.legacy:
                return False
            raise _Fault(-32602, f"_meta needs {META}protocolVersion (one of {', '.join(MODERN)}), or start with initialize")
        if v not in MODERN:
            raise _Fault(-32022, "Unsupported protocol version", {"supported": list(MODERN), "requested": str(v)[:100]})
        if not isinstance(meta.get(META + "clientCapabilities"), dict):
            raise _Fault(-32602, f"_meta needs {META}clientCapabilities")
        return True

    @staticmethod
    def wrap(result: dict, modern: bool) -> dict:
        return {"resultType": "complete", **result, "_meta": {META + "serverInfo": INFO}} if modern else result

    def simple(self, method: str, params: dict, modern: bool) -> dict:
        kept = {"ttlMs": 3_600_000, "cacheScope": "public"} if modern else {}
        if method == "tools/list":
            return {"tools": TOOLS, **kept}
        if modern and method == "server/discover":
            return {"supportedVersions": list(MODERN), "capabilities": {"tools": {}}, "instructions": INSTRUCTIONS, **kept}
        if not modern and method == "initialize":
            self.legacy = True
            v = params.get("protocolVersion")
            return {"protocolVersion": v if v in LEGACY else LEGACY[0], "capabilities": {"tools": {}}, "serverInfo": INFO, "instructions": INSTRUCTIONS}
        if not modern and method == "ping":
            return {}
        raise _Fault(-32601, f"Method not found: {method[:100]}")

    # -- the tools

    def call(self, rid, k, name, args, modern) -> None:
        try:
            bad = False
            try:
                out = getattr(self, name)(**self.checked(name, args))
            except JobError as e:
                bad, out = True, {"error": str(e)}
            except Exception as e:  # noqa: BLE001 - the client gets a sentence, stderr the kind
                print(f"ocompute.mcp: {name}: {type(e).__name__}: {scrub(str(e))}", file=sys.stderr, flush=True)
                bad, out = True, {"error": f"internal error ({type(e).__name__})"}
            out = json.loads(json.dumps(out, default=str))
            with self.guard:
                gone = self.open.pop(k)
            if not gone:  # nothing may be said of a cancelled request
                self.send({"id": rid, "result": self.wrap({"content": [{"type": "text", "text": json.dumps(out)}], "structuredContent": out, "isError": bad}, modern)})
        finally:
            with self.guard:
                self.open.pop(k, None)

    @staticmethod
    def checked(name: str, args: dict) -> dict:
        schema = next(t for t in TOOLS if t["name"] == name)["inputSchema"]
        want = schema.get("properties", {})
        if extra := set(args) - set(want):
            raise JobError(f"{name} does not take {', '.join(sorted(extra))[:200]}" + ("; a job does not name hardware" if name == "submit_job" else ""))
        if missing := set(schema.get("required", ())) - set(args):
            raise JobError(f"{name} needs {', '.join(sorted(missing))}")
        kinds = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "object": dict}
        for key, v in args.items():
            t = want[key]["type"]
            if not isinstance(v, kinds[t]) or (isinstance(v, bool) and t != "boolean"):
                raise JobError(f"{key} must be of type {t}")
        return args

    @staticmethod
    def seconds(s) -> float:
        if not 0 <= s <= 50:
            raise JobError("wait_s is from 0 to 50")
        return float(s)

    def submit_job(self, program, inputs=None, verify=False, fresh=False, wait_s=20) -> dict:
        wait_s = self.seconds(wait_s)
        jid, known = self.jobs.add({"program": program, "inputs": inputs or {}, "verify": verify, "fresh": fresh})
        s = self.jobs.wait(jid, wait_s)
        if s["state"] == "done":
            return {**self.job_result(jid), "reused": known}
        if s["state"] == "failed":
            raise JobError(s["error"])
        return {**s, "reused": known, "next": "not finished yet: ask job_status, then job_result, with this id"}

    def job_status(self, id=None, wait_s=0) -> dict:  # noqa: A002 - the name in the schema
        if id is None:
            all_ = self.jobs.list()
            return {**all_, "jobs": all_["jobs"][:SHOWN_JOBS], "total": len(all_["jobs"])}
        return self.jobs.wait(id, self.seconds(wait_s))

    def job_result(self, id, output=None, slice=None) -> dict:  # noqa: A002
        return self.jobs.result(id, output, slice, limit=SHOWN)

    def cluster_status(self) -> dict:
        return cluster_status(self.jobs.runtime)


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if set(argv) - {"--lan"}:
        sys.exit("usage: python3 -m ocompute.mcp [--lan]")
    # Keep the stream clean: anything a library prints goes to stderr.
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    from .runtime import Runtime

    rt = Runtime()
    if "--lan" in argv:
        from .backends.remote import lan_nodes

        try:
            for n in lan_nodes():
                rt.register(n)
        except BackendError as e:
            print(f"ocompute.mcp: no LAN machines: {e}", file=sys.stderr, flush=True)
    jobs = Jobs(rt)
    try:
        Server(sys.stdin.buffer, out, jobs).serve()
    except KeyboardInterrupt:
        pass
    finally:
        jobs.close()
        busy = jobs.busy
        if not busy:
            rt.close()
    if busy:  # the client has gone, so nobody will read the answer: do not finish the kernel first
        for b in rt.router.backends.values():
            if not b.local:
                b.close()
        os._exit(0)


if __name__ == "__main__":
    main()
