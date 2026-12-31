"""Benchmark every ocompute back end against NumPy, C++, JAX, PyTorch and MLX.

    python bench.py --ocompute PATH/TO/ocompute/src --out results.json [--only impl,...] [--problems p,...]

Each implementation runs in its own process, one at a time, so thread pools do not
compete. A time is one whole call: NumPy arrays in, NumPy arrays out, so GPU copies
count. The first call (compilation) is reported apart. Every answer is compared
with the NumPy one: exact for integers, relative error for floats
(Mandelbrot: under 1% of pixels may differ, since rounding moves its boundary).
"""
import argparse, ctypes, json, os, platform, shutil, statistics, subprocess, sys, tempfile, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P = 2147483647
MAC = sys.platform == "darwin"
PROBLEMS = {
    "matmul": "Matrix product, 1024x1024, f32",
    "gf": "Matrix product over GF(2^31-1), 512x512, exact",
    "minplus": "Shortest-path (min-plus) product, 512x512, f32",
    "sumsq": "Sum of squares, 8M f32",
    "life": "Game of Life, 2048x2048, 64 steps",
    "grayscott": "Gray-Scott reaction-diffusion, 16x256x256, 32 steps, f32",
    "mandel": "Mandelbrot, 1024x1024, 100 iterations, f32",
    "nbody": "N-body forces, 4096 bodies, f32",
    "blackscholes": "Black-Scholes, 4M options, f32",
    "rule110": "Rule 110, 1024x64 cells, 6 steps (small)",
}
STEPS = {"life": 64, "grayscott": 32, "mandel": 100, "rule110": 6}
EXACT = {"gf", "life", "rule110"}  # mandel is judged by the share of pixels that differ: FMA moves a few on the boundary


def data(name):
    r = np.random.default_rng(1)
    f = lambda lo, hi, s: r.uniform(lo, hi, s).astype(np.float32)
    if name == "matmul":
        return f(-1, 1, (1024, 1024)), f(-1, 1, (1024, 1024))
    if name == "gf":
        return tuple(r.integers(0, P, (512, 512)).astype(np.uint32) for _ in "ab")
    if name == "minplus":
        return f(0, 1, (512, 512)), f(0, 1, (512, 512))
    if name == "sumsq":
        return (f(-1, 1, 8 << 20),)
    if name == "life":
        return (r.integers(0, 2, (2048, 2048)).astype(bool),)
    if name == "rule110":
        return (r.integers(0, 2, (1024, 64)).astype(bool),)
    if name == "grayscott":
        u, v = np.ones((16, 256, 256), np.float32), np.zeros((16, 256, 256), np.float32)
        u[:, 112:144, 112:144], v[:, 112:144, 112:144] = 0.5, 0.25
        return u + f(-0.02, 0.02, u.shape), v
    if name == "mandel":
        x, y = np.meshgrid(np.linspace(-2, 0.6, 1024, dtype=np.float32), np.linspace(-1.3, 1.3, 1024, dtype=np.float32))
        return np.ascontiguousarray(x), np.ascontiguousarray(y)
    if name == "nbody":
        return f(-1, 1, (3, 4096)), f(0.1, 1, 4096)
    if name == "blackscholes":
        n = 4 << 20
        return f(50, 150, n), f(50, 150, n), f(0.1, 2, n)


# ---- formulas shared by the array libraries. x = namespace, roll/where/etc. come from it.

def cdf(m, x):
    a = m.abs(x)
    k = 1.0 / (1.0 + 0.2316419 * a)
    w = 0.39894228 * m.exp(-0.5 * a * a) * k * (0.31938153 + k * (-0.356563782 + k * (1.781477937 + k * (-1.821255978 + k * 1.330274429))))
    return m.where(x < 0, w, 1.0 - w)


def blackscholes(m, s, k, t):
    q = m.sqrt(t)
    d1 = (m.log(s / k) + 0.065 * t) / (0.3 * q)
    return s * cdf(m, d1) - k * m.exp(-0.02 * t) * cdf(m, d1 - 0.3 * q)


def life_step(roll, u):  # u is uint8
    s = u + roll(u, 1, 0) + roll(u, -1, 0)
    n = s + roll(s, 1, 1) + roll(s, -1, 1)
    return (n == 3) | ((n == 4) & (u == 1))


def rule_step(roll, s):
    l, r = roll(s, 1, 1), roll(s, -1, 1)
    return (s | r) & ~(l & s & r)


def gs_step(roll, u, v):
    lap = lambda z: roll(z, 1, 1) + roll(z, -1, 1) + roll(z, 1, 2) + roll(z, -1, 2) - 4.0 * z
    w = u * v * v
    return u + (0.16 * lap(u) - w + 0.035 * (1.0 - u)), v + (0.08 * lap(v) + w - 0.095 * v)


def mandel_step(where, x, y, c, cr, ci):
    xx, yy = x * x, y * y
    live = xx + yy <= 4.0
    return where(live, xx - yy + cr, x), where(live, 2.0 * x * y + ci, y), c + live


def nbody(m, p, w):
    d = p[:, None, :] - p[:, :, None]
    r2 = (d * d).sum(0) + 1e-3
    return (d * (w / (r2 * m.sqrt(r2)))).sum(2)


def gf_join(parts, w):  # parts: wide-integer matrices, weights already reduced mod P
    acc = 0
    for x, k in zip(parts, w):
        acc = acc + (x % P) * k % P
    return acc % P


# ---- implementations: name -> dict(problem -> callable(*numpy) -> numpy)

def impl_numpy():
    m, roll = np, np.roll
    def gf(a, b):
        a, b = a.astype(np.int64), b.astype(np.float64)
        return gf_join([(((a >> s) & 2047).astype(np.float64) @ b).astype(np.int64) for s in (0, 11, 22)], [1, 1 << 11, 1 << 22]).astype(np.uint32)
    def minplus(a, b):
        return np.stack([(r[:, None] + b).min(0) for r in a])
    def loop(step, *s, n):
        for _ in range(n):
            s = step(*s)
        return s
    def life(u):
        for _ in range(64):
            u = life_step(roll, u.astype(np.uint8))
        return u
    def rule(s):
        for _ in range(6):
            s = rule_step(roll, s)
        return s
    def mandel(cr, ci):
        x, y, c = np.zeros_like(cr), np.zeros_like(cr), np.zeros(cr.shape, np.int32)
        for _ in range(100):
            x, y, c = mandel_step(np.where, x, y, c, cr, ci)
        return c
    def nb(p, w):  # in blocks, or the pairwise table is 200 MB per term
        out = np.empty_like(p)
        for i in range(0, p.shape[1], 256):
            d = p[:, None, :] - p[:, i:i + 256, None]
            r2 = (d * d).sum(0) + np.float32(1e-3)
            out[:, i:i + 256] = (d * (w / (r2 * np.sqrt(r2)))).sum(2)
        return out
    return dict(matmul=lambda a, b: a @ b, gf=gf, minplus=minplus, sumsq=lambda a: np.dot(a, a), life=life, rule110=rule,
                grayscott=lambda u, v: loop(lambda a, b: gs_step(roll, a, b), u, v, n=32)[0], mandel=mandel, nbody=nb,
                blackscholes=lambda *a: blackscholes(np, *a))


def impl_cpp():
    d = tempfile.mkdtemp()
    so = os.path.join(d, "k.so")
    cxx = "clang++" if MAC else "g++"
    cmd = [cxx, "-std=c++17", "-O3", "-mcpu=native" if MAC else "-march=native", "-ffast-math", "-fPIC", "-shared", *([] if MAC else ["-fopenmp"]), os.path.join(HERE, "kernels.cpp"), "-o", so]
    subprocess.run(cmd, check=True)
    L = ctypes.CDLL(so)
    L.sumsq.restype = ctypes.c_float
    def call(fn, out, *args):
        getattr(L, fn)(*[a.ctypes.data_as(ctypes.c_void_p) if isinstance(a, np.ndarray) else ctypes.c_long(a) for a in args])
        return out
    def w(fn, dt, shape, *extra):
        def f(*a):
            o = np.empty(shape, dt)
            return call(fn, o, *a, o, *extra)
        return f
    f4 = np.float32
    return dict(matmul=w("matmul", f4, (1024, 1024), 1024), gf=w("gfmul", np.uint32, (512, 512), 512), minplus=w("minplus", f4, (512, 512), 512),
                sumsq=lambda a: np.float32(L.sumsq(a.ctypes.data_as(ctypes.c_void_p), ctypes.c_long(a.size))),
                life=w("life", bool, (2048, 2048), 2048, 64), rule110=w("rule110", bool, (1024, 64), 1024, 6),
                grayscott=w("grayscott", f4, (16, 256, 256), 16, 256, 32), mandel=w("mandel", np.int32, (1024, 1024), 1024, 100),
                nbody=w("nbody", f4, (3, 4096), 4096), blackscholes=w("blackscholes", f4, 4 << 20, 4 << 20))


def impl_jax():
    import jax, jax.numpy as jnp
    from jax import lax
    jax.config.update("jax_enable_x64", True)  # GF needs 64-bit; every f32 problem stays f32
    J = lambda f: (lambda g: lambda *a: np.asarray(g(*a)))(jax.jit(f))
    rep = lambda n, step, s: lax.fori_loop(0, n, lambda _, s: step(*s), s)
    def gf(a, b):
        a, b = a.astype(jnp.int64), b.astype(jnp.float64)
        return gf_join([(((a >> s) & 2047).astype(jnp.float64) @ b).astype(jnp.int64) for s in (0, 11, 22)], [1, 1 << 11, 1 << 22]).astype(jnp.uint32)
    def mandel(cr, ci):
        z = jnp.zeros_like(cr)
        return rep(100, lambda x, y, c: mandel_step(jnp.where, x, y, c, cr, ci), (z, z, jnp.zeros(cr.shape, jnp.int32)))[2]
    return dict(matmul=J(lambda a, b: a @ b), gf=J(gf), minplus=J(lambda a, b: jax.vmap(lambda r: (r[:, None] + b).min(0))(a)),
                sumsq=J(lambda a: jnp.dot(a, a)), life=J(lambda u: rep(64, lambda u: (life_step(jnp.roll, u.astype(jnp.uint8)),), (u,))[0]),
                rule110=J(lambda u: rep(6, lambda u: (rule_step(jnp.roll, u),), (u,))[0]),
                grayscott=J(lambda u, v: rep(32, lambda a, b: gs_step(jnp.roll, a, b), (u, v))[0]), mandel=J(mandel),
                nbody=J(lambda p, w: nbody(jnp, p, w)), blackscholes=J(lambda *a: blackscholes(jnp, *a)))


def impl_torch(dev="cpu", compiled=False):
    import torch
    torch.set_grad_enabled(False)
    if dev == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available")
    C = (lambda f: torch.compile(f)) if compiled else (lambda f: f)
    roll = lambda x, s, a: torch.roll(x, s, a)
    def T(f):
        def g(*a):
            r = f(*[torch.from_numpy(x).to(dev) for x in a])
            return r.cpu().numpy()
        return g
    def gf(a, b):
        a, b = a.to(torch.int64), b.to(torch.int64)
        if dev == "cpu":
            b = b.to(torch.float64)
            return gf_join([(((a >> s) & 2047).to(torch.float64) @ b).to(torch.int64) for s in (0, 11, 22)], [1, 1 << 11, 1 << 22]).to(torch.uint32)
        A = [((a >> 7 * i) & 127).float() for i in range(5)]
        B = [((b >> 7 * i) & 127).float() for i in range(5)]
        return gf_join([(A[i] @ B[j]).to(torch.int64) for i in range(5) for j in range(5)], [pow(2, 7 * (i + j), P) for i in range(5) for j in range(5)]).to(torch.int32)
    mp = C(lambda r, b: (r[:, :, None] + b[None]).amin(1))
    ls, rs, gs = C(lambda u: life_step(roll, u.to(torch.uint8))), C(lambda u: rule_step(roll, u)), C(lambda u, v: gs_step(roll, u, v))
    ms = C(lambda x, y, c, cr, ci: mandel_step(torch.where, x, y, c, cr, ci))
    def life(u):
        for _ in range(64): u = ls(u)
        return u
    def rule(u):
        for _ in range(6): u = rs(u)
        return u
    def gray(u, v):
        for _ in range(32): u, v = gs(u, v)
        return u
    def mandel(cr, ci):
        x, y, c = torch.zeros_like(cr), torch.zeros_like(cr), torch.zeros(cr.shape, dtype=torch.int32, device=dev)
        for _ in range(100): x, y, c = ms(x, y, c, cr, ci)
        return c
    def nb(p, w):
        def part(q):
            d = p[:, None, :] - q[:, :, None]
            r2 = (d * d).sum(0) + 1e-3
            return (d * (w / (r2 * torch.sqrt(r2)))).sum(2)
        return torch.cat([part(q) for q in p.split(256 if dev == "cpu" else 4096, 1)], 1)
    fns = dict(matmul=C(lambda a, b: a @ b), gf=gf, minplus=lambda a, b: torch.cat([mp(r, b) for r in a.split(8 if dev == "cpu" else 64)]),
               sumsq=C(lambda a: torch.dot(a, a)), life=life, rule110=rule, grayscott=gray, mandel=mandel, nbody=C(nb),
               blackscholes=C(lambda *a: blackscholes(torch, *a)))
    return {k: T(f) for k, f in fns.items()}


def impl_mlx():
    import mlx.core as mx
    mx.set_default_device(mx.gpu)
    roll = lambda x, s, a: mx.roll(x, s, a)
    def T(f):
        g = mx.compile(f)
        return lambda *a: np.array(g(*[mx.array(x) for x in a]))
    def gf(a, b):
        A = [((a >> 7 * i) & 127).astype(mx.float32) for i in range(5)]
        B = [((b >> 7 * i) & 127).astype(mx.float32) for i in range(5)]
        return gf_join([(A[i] @ B[j]).astype(mx.int64) for i in range(5) for j in range(5)], [pow(2, 7 * (i + j), P) for i in range(5) for j in range(5)]).astype(mx.uint32)
    def rep(step, s, n):
        for _ in range(n): s = step(*s)
        return s
    def mandel(cr, ci):
        z = mx.zeros_like(cr)
        return rep(lambda x, y, c: mandel_step(mx.where, x, y, c, cr, ci), (z, z, mx.zeros(cr.shape, mx.int32)), 100)[2]
    return dict(matmul=T(lambda a, b: a @ b), gf=T(gf), minplus=T(lambda a, b: mx.concatenate([(r[:, :, None] + b[None]).min(1) for r in mx.split(a, 8)])),
                sumsq=T(lambda a: (a * a).sum()), life=T(lambda u: rep(lambda u: (life_step(roll, u.astype(mx.uint8)),), (u,), 64)[0]),
                rule110=T(lambda u: rep(lambda u: (rule_step(roll, u),), (u,), 6)[0]),
                grayscott=T(lambda u, v: rep(lambda a, b: gs_step(roll, a, b), (u, v), 32)[0]), mandel=T(mandel),
                nbody=T(lambda p, w: nbody(mx, p, w)), blackscholes=T(lambda *a: blackscholes(mx, *a)))


def impl_oc(via):
    import ocompute as oc
    from ocompute.runtime import Runtime, default_backends
    rt = Runtime(default_backends())
    keep = []
    if via.startswith("browser-ring"):
        ring = rt.router.backends["browser-ring"]
        url = ring.serve()
        chrome = os.environ.get("CHROME") or next(p for p in ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "/opt/pw-browsers/chromium", shutil.which("chromium")) if p and os.path.exists(p))
        for i in range(3):
            d = tempfile.mkdtemp(prefix="ocbench-")
            keep.append(subprocess.Popen([chrome, "--headless=new", f"--user-data-dir={d}", "--no-first-run", "--no-default-browser-check", "--enable-unsafe-webgpu", *([] if MAC else ["--no-sandbox"]),
                                          "--disable-features=WebRtcHideLocalIpsWithMdns", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True))
            ring.wait_for(i + 1, 40)
        impl_oc.info = {"webgpu": [bool(p.info.get("gpu")) for p in ring.peers.values()]}
    if via == "remote":
        from ocompute.backends.remote import RemoteBackend
        rt.register(RemoteBackend("remote", [sys.executable, "-m", "ocompute.worker"]))
    impl_oc.keep = keep
    policy = {"browser-ring": "browser-ring(peers=3, strict=true)", "shard-cpu": f"shard(cpu, k={min(4, os.cpu_count())}, strict=true)",
              "shard-metal-cpu": "shard(metal, cpu, strict=true)"}.get(via, f"({via}, strict=true)")
    F, f4 = oc.gf(P), np.float32
    M = type("M", (), dict(abs=lambda x: oc.unary("abs", x), exp=lambda x: oc.unary("exp", x), log=lambda x: oc.unary("log", x), sqrt=lambda x: oc.unary("sqrt", x), where=oc.where))
    def life(u):
        def turn(t, s):
            n = sum(oc.cast(oc.roll(oc.roll(s, i, 0), j, 1), oc.i32) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j)
            return (n == 3) | ((n == 2) & s)
        return oc.iterate(turn, u, 64)
    def rule(s):
        for _ in range(6): s = rule_step(oc.roll, s)
        return s
    def mandel(cr, ci):
        z = oc.const(np.zeros((1024, 1024), f4))
        def step(t, x, y, c):
            xx, yy = x * x, y * y
            live = xx + yy <= 4.0
            return oc.where(live, xx - yy + cr, x), oc.where(live, 2.0 * x * y + ci, y), c + oc.cast(live, oc.i32)
        return oc.iterate(step, (z, z, oc.const(np.zeros((1024, 1024), np.int32))), 100)[2]
    def nb(p, w):
        n = p.shape[1]
        d = oc.reshape(p, (3, 1, n)) - oc.reshape(p, (3, n, 1))
        r2 = (d * d).sum(0) + 1e-3
        return (d * (w / (r2 * oc.unary("sqrt", r2)))).sum(2)
    fns = dict(matmul=lambda a, b: a @ b, gf=lambda a, b: a @ b, minplus=lambda a, b: oc.contract(a, b, "min_plus"), sumsq=lambda a: (a * a).sum(),
               life=life, rule110=rule, grayscott=lambda u, v: oc.iterate(lambda t, a, b: gs_step(oc.roll, a, b), (u, v), 32)[0], mandel=mandel, nbody=nb,
               blackscholes=lambda *a: blackscholes(M, *a))
    def W(name, f):
        g = oc.omnijit(f, via=policy, rt=rt)
        def call(*a):
            if name == "gf":
                a = [oc.array(x, F) for x in a]
            w = g(*a)
            call.info = {"label": "+".join(dict.fromkeys(r.label for r in w.provenance)), "device": w.provenance[0].device, "kernel_s": max(r.kernel_s for r in w.provenance),
                         "counters": {k: v for k, v in dict(w.provenance[0].counters).items() if isinstance(v, (int, float, str))}}
            return np.asarray(w.value)
        return call
    return {k: W(k, f) for k, f in fns.items()}


IMPLS = {
    "numpy": impl_numpy, "cpp": impl_cpp, "jax-cpu": impl_jax, "torch-cpu": impl_torch, "torch-cpu-compile": lambda: impl_torch("cpu", True),
    "torch-mps": lambda: impl_torch("mps"), "mlx-gpu": impl_mlx,
    "oc-cpu": lambda: impl_oc("cpu"), "oc-oracle": lambda: impl_oc("oracle"), "oc-metal": lambda: impl_oc("metal"), "oc-cuda": lambda: impl_oc("cuda"),
    "oc-shard-cpu": lambda: impl_oc("shard-cpu"), "oc-shard-metal-cpu": lambda: impl_oc("shard-metal-cpu"), "oc-remote-pipe": lambda: impl_oc("remote"),
    "oc-browser-ring": lambda: impl_oc("browser-ring"), "oc-fpga-sim": lambda: impl_oc("fpga"),
}


def measure(fn, args, budget):
    t0 = time.perf_counter()
    out = fn(*args)
    first = time.perf_counter() - t0
    ts, end = [], time.perf_counter() + budget
    while len(ts) < 3 or (len(ts) < 50 and time.perf_counter() < end):
        t0 = time.perf_counter()
        out = fn(*args)
        ts.append(time.perf_counter() - t0)
        if len(ts) >= 1 and sum(ts) > 4 * budget:
            break
    return out, dict(first_ms=first * 1e3, median_ms=statistics.median(ts) * 1e3, min_ms=min(ts) * 1e3, max_ms=max(ts) * 1e3, runs=len(ts))


def child(impl, problems, refs, budget):
    fns, res = None, {}
    try:
        fns = IMPLS[impl]()
        for p in problems:
            try:
                out, r = measure(fns[p], data(p), budget)
                ref, out = np.load(os.path.join(refs, p + ".npy")), np.asarray(out)
                if p in EXACT:
                    r["ok"] = bool(np.array_equal(ref.astype(np.int64), out.astype(np.int64)))
                elif p == "mandel":
                    r["pixels_differ"] = float(np.mean(ref != out))
                    r["ok"] = r["pixels_differ"] < 0.01
                else:
                    r["rel_err"] = float(np.linalg.norm((out.astype(np.float64) - ref).ravel()) / np.linalg.norm(ref.astype(np.float64).ravel()))
                    r["ok"] = r["rel_err"] < 1e-3
                r.update(getattr(fns[p], "info", {}))
            except Exception as e:
                r = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
            res[p] = r
            print(f"  {impl:20s} {p:13s} " + (f"{r['median_ms']:10.3f} ms  first {r['first_ms']:9.1f}  {'ok' if r['ok'] else 'WRONG'}" if "median_ms" in r else r["error"][:140]), file=sys.stderr, flush=True)
        res["_info"] = getattr(impl_oc, "info", {})
    except Exception as e:
        res["_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        print(f"  {impl:20s} unavailable: {res['_error']}", file=sys.stderr, flush=True)
    for pr in getattr(impl_oc, "keep", []):
        os.killpg(pr.pid, 9)
    print("RESULT" + json.dumps(res), flush=True)
    os._exit(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ocompute"); ap.add_argument("--out", default="results.json"); ap.add_argument("--only"); ap.add_argument("--problems")
    ap.add_argument("--budget", type=float, default=1.0); ap.add_argument("--timeout", type=float, default=240); ap.add_argument("--child"); ap.add_argument("--refs")
    a = ap.parse_args()
    probs = a.problems.split(",") if a.problems else list(PROBLEMS)
    if a.child:
        return child(a.child, probs, a.refs, a.budget)
    env = {**os.environ, "PYTHONPATH": os.path.abspath(a.ocompute) if a.ocompute else os.environ.get("PYTHONPATH", "")}
    refs = tempfile.mkdtemp()
    ref = impl_numpy()
    for p in probs:
        np.save(os.path.join(refs, p + ".npy"), ref[p](*data(p)))
    out = {"host": {"platform": platform.platform(), "machine": platform.machine(), "cores": os.cpu_count(), "python": platform.python_version(), "load_before": os.getloadavg()}, "results": {}}
    for i in a.only.split(",") if a.only else IMPLS:
        try:
            r = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", i, "--refs", refs, "--problems", ",".join(probs), "--budget", str(a.budget)], env=env, stdout=subprocess.PIPE, text=True, timeout=a.timeout)
            line = [x for x in r.stdout.splitlines() if x.startswith("RESULT")]
            out["results"][i] = json.loads(line[-1][6:]) if line else {"_error": f"exit {r.returncode}"}
        except subprocess.TimeoutExpired:
            out["results"][i] = {"_error": "timed out"}
        json.dump(out, open(a.out, "w"), indent=1)
    shutil.rmtree(refs)


if __name__ == "__main__":
    main()
