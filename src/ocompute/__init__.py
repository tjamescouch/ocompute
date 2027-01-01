"""ocompute: say what to compute once; run it on whatever hardware fits."""
from . import sel
from .backends.base import Backend, BackendError
from .backends.remote import CloudBackend, LanBackend, RemoteBackend, TcpBackend, lan_nodes, local_workers
from .dual import Dual, derivative
from .ir import (Graph, IRError, ShardSpec, analyze_shards, arg_reduce, binary, broadcast, cast, concat, const, contract, divide, dtype_of, equal, f16, f32,
                 f64, fixed, gf, i32, i64, iota, iterate, partition, reduce, reshape, roll, stack, take, trace, transpose, u1, u32, u64, unary, where)
from .router import OffLanError, Policy, Router, RoutingError
from .runtime import Array, Runtime, array, omnijit, runtime
from .witness import Evidence, Record, Witness, pure

__version__ = "0.1.0"


def browser_ring(**serve) -> str:
    """Start the browser ring and return the address to open in each tab.

    The address is the same every time on this machine, so it can be
    bookmarked. The dashboard is at `/dashboard` on it.
    """
    from .backends.browser import PORT, saved_room

    rt = runtime()
    ring = rt.router.backends["browser-ring"]
    ring.watched = rt
    return ring.serve(**{"port": PORT, "room": serve.get("room") or saved_room(), **{k: v for k, v in serve.items() if k != "room"}})


def dashboard(**serve) -> str:
    """Start the browser ring if need be and return the dashboard's address."""
    return browser_ring(**serve).replace("/#", "/dashboard#", 1)
