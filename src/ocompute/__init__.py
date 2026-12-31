"""ocompute: say what to compute once; run it on whatever hardware fits."""
from . import sel
from .backends.base import Backend, BackendError
from .backends.remote import CloudBackend, LanBackend, RemoteBackend, lan_nodes, local_workers
from .dual import Dual, derivative
from .ir import (Graph, IRError, ShardSpec, analyze_shards, arg_reduce, binary, broadcast, cast, concat, const, contract, divide, dtype_of, equal, f16, f32,
                 f64, fixed, gf, i32, i64, iota, iterate, partition, reduce, reshape, roll, stack, take, trace, transpose, u1, u32, u64, unary, where)
from .router import OffLanError, Policy, Router, RoutingError
from .runtime import Array, Runtime, array, omnijit, runtime
from .witness import Evidence, Record, Witness, pure

__version__ = "0.1.0"


def browser_ring(**serve) -> str:
    """Start the browser ring and return the address to open in each tab."""
    return runtime().router.backends["browser-ring"].serve(**serve)
