"""Public arithmetic checks for the first three product-leaf messages.

Each test challenge is fixed for reproducibility. No prover can use an
unseen challenge to change the previous message in an actual transcript.
"""
from hashlib import sha256
import struct


P = 2**64-59


class E:
    __slots__ = ("a", "b")

    def __init__(self, a, b=0):
        self.a, self.b = a % P, b % P

    def __add__(self, z):
        if isinstance(z, int):
            return E(self.a + z, self.b)
        return E(self.a + z.a, self.b + z.b)

    __radd__ = __add__

    def __neg__(self):
        return E(-self.a, -self.b)

    def __sub__(self, z):
        return self + -z

    def __rsub__(self, z):
        return -self + z

    def __mul__(self, z):
        if isinstance(z, int):
            return E(self.a*z, self.b*z)
        return E(self.a*z.a + 2*self.b*z.b, self.a*z.b + self.b*z.a)

    __rmul__ = __mul__

    def __eq__(self, z):
        if isinstance(z, int):
            return self.a == z % P and not self.b
        return self.a == z.a and self.b == z.b

    def __repr__(self):
        return f"({self.a},{self.b})"


def encode(v):
    return b"".join(struct.pack("<QQ", x.a, x.b) for x in v)


def decode(b):
    assert all(t < P for (t,) in struct.iter_unpack("<Q", b))
    return [E(a, c) for a, c in struct.iter_unpack("<QQ", b)]


def eq(x):
    v = [E(1)]
    for r in x:
        v = [s*(1-r) for s in v] + [s*r for s in v]
    return v


def setup(n, groups, salt):
    assert n >= 13 and groups in (1, 2, 4) and (1 << (n-13)) % groups == 0
    def field(j):
        h = sha256(f"atlas/i0198/{n}/{groups}/{salt}/{j}".encode()).digest()
        return E(int.from_bytes(h[:16], "little"), int.from_bytes(h[16:], "little"))
    old = [field(i) for i in range(n-1)]
    new = [field(i+n) for i in range(3)]
    z = [field(i+2*n) for i in range(groups)]
    if salt < 4:
        old[salt%3] = E(0)
        old[(salt+1)%3] = E(1)
        new[salt%3] = E(salt%2)
        if salt == 0:
            z[0] = E(65535)
        if salt == 1:
            new = [E(1), E(0), E(1)]
        if salt == 2:
            old[:3] = [E(1), E(0), E(0)]
    return old, new, z


def words(n, salt):
    for j in range(1 << (n-1)):
        if salt == 0:
            v = 0xffffffff
        elif salt == 1:
            v = (0xffffffff if j & 2 else 0) if j & 4 else (0xffff0000 if j & 1 else 65535)
        else:
            v = j ^ salt
            v = (v ^ (v >> 16)) * 0x7feb352d & 0xffffffff
            v = (v ^ (v >> 15)) * 0x846ca68b & 0xffffffff
            v ^= v >> 16
        yield v & 65535
        yield v >> 16


def line(r, a, b):
    return a + r*(b-a)


def quad(r, a, b, k):
    return line(r, a, b) + r*(r-1)*k


def literal(data, old, new, z):
    """Ordinary adjacent folds with no mixed differences or moment grid."""
    count = len(data) // len(z)
    v = [z[j//count]-a for j, a in enumerate(data)]
    messages = []
    pairs = []
    for i, r in enumerate(new):
        parent = [v[j]*v[j+1] for j in range(0, len(v), 2)]
        w = eq(old[i+1:])
        a = sum(vv*p for vv, p in zip(w, parent[::2], strict=True))
        b = sum(vv*p for vv, p in zip(w, parent[1::2], strict=True))
        k = sum(t*(v[j+2]-v[j])*(v[j+3]-v[j+1])
                for j, t in zip(range(0, len(v), 4), w, strict=True))
        if pairs:
            assert line(old[i], a, b) == quad(new[i-1], *pairs[-1])
        pairs.append((a, b, k))
        if i:
            messages.append(b-a)
        messages.append(k)
        v = [line(r, v[j+s], v[j+s+2]) for j in range(0, len(v), 4) for s in (0, 1)]
    final = sum(t*a*b for t, a, b in zip(eq(old[len(new):]), v[::2], v[1::2], strict=True))
    assert final == quad(new[-1], *pairs[-1])
    return messages, pairs, v


def chunks(xs, n):
    assert len(xs) % n == 0
    return [xs[j:j+n] for j in range(0, len(xs), n)]


def from_planes(v):
    return [v[j+s] for block in range(0, len(v), 1024)
            for j in range(block, block+512) for s in (0, 512)]


def unpack_warp(m):
    # Product, sum and curvature lanes in the same order as the quad kernel.
    return [m[j] for j in (12, 13, 2, 0, 3, 1, 14, 15, 24,
                           16, 17, 6, 29, 7, 30, 18, 19, 25,
                           8, 9, 10, 11, 20, 21, 22, 23, 26, 4, 27, 5, 28)]


def face(r, y, z, v):
    a, b, p, i, q, j, c, d, h = v
    return [line(y, a, b), quad(r, p-z*i, q-z*j, b-a), quad(r, c, d, h)]


def third(old, new, z, v):
    r, t = new[:2]
    a = face(r, old[1], z, v[:9])
    b = face(r, old[1], z, v[9:18])
    low = quad(r, v[27]-z*v[28], v[29]-z*v[30], v[9]-v[0])
    slope = low + t*(b[1]-a[1]) + t*(t-1)*(b[2]-a[2])
    k = quad(t, quad(r, v[18], v[19], v[22]), quad(r, v[20], v[21], v[23]),
             quad(r, v[24], v[25], v[26]))
    return [line(old[2], x, y) for x, y in zip(a, b, strict=True)] + [slope, k]


def messages(old, new, z, grid, width):
    blocks = chunks(grid, width)
    items = [third(old, new, shift, v) if width == 31 else face(new[0], old[1], shift, v)
             for shift, v in zip(z, blocks, strict=True)]
    return [sum(a) for a in zip(*items, strict=True)]
