"""Dual numbers over any carrier: K[e]/(e^2), so also GF(p)[e]/(e^2).

The derivative of a polynomial program is exact here, in a finite field too,
where no difference quotient exists.
"""
from __future__ import annotations

from .ir import IRError, Node, const, contract


class Dual:
    """`val + eps * e` with e*e = 0."""

    def __init__(self, val: Node, eps: Node):
        self.val, self.eps = val, eps

    shape = property(lambda s: s.val.shape)
    dtype = property(lambda s: s.val.dtype)
    T = property(lambda s: Dual(s.val.T, s.eps.T))

    def _lift(self, o) -> "Dual":
        if isinstance(o, Dual):
            return o
        n = o if isinstance(o, Node) else const(o, self.dtype)
        return Dual(n, n * const(0, n.dtype))

    def __add__(self, o):
        o = self._lift(o)
        return Dual(self.val + o.val, self.eps + o.eps)

    def __sub__(self, o):
        o = self._lift(o)
        return Dual(self.val - o.val, self.eps - o.eps)

    def __rsub__(self, o):
        return self._lift(o) - self

    def __mul__(self, o):
        o = self._lift(o)
        return Dual(self.val * o.val, self.val * o.eps + self.eps * o.val)

    __radd__, __rmul__ = __add__, __mul__

    def __neg__(self):
        return Dual(-self.val, -self.eps)

    def __matmul__(self, o):
        o = self._lift(o)
        return Dual(contract(self.val, o.val), contract(self.val, o.eps) + contract(self.eps, o.val))

    def __rmatmul__(self, o):
        return self._lift(o) @ self

    def __pow__(self, n: int):
        if not isinstance(n, int) or n < 0:
            raise IRError("a power is a non-negative integer")
        out = self._lift(1)
        for _ in range(n):
            out = out * self
        return out

    def __getitem__(self, i):
        return Dual(self.val[i], self.eps[i])

    def sum(self, axis=None):
        return Dual(self.val.sum(axis), self.eps.sum(axis))


def derivative(fn):
    """`g(x..., dx...) -> (fn(x), directional derivative along dx)`, traceable."""

    def g(*xs):
        k = len(xs) // 2
        if len(xs) != 2 * k or not k:
            raise IRError("derivative: pass every input, then a direction for each")
        out = fn(*[Dual(x, d) for x, d in zip(xs[:k], xs[k:])])
        if not isinstance(out, Dual):
            raise IRError("derivative: the function must return one value that depends on its inputs")
        return out.val, out.eps

    return g
