"""Exact Q4 SwiGLU certificate. Each entry is 19 signed octal cells."""

import numpy as np

LOW = np.array([0, 2, 4, 7, 11, 36, 46, 59, 82, 4096])
WIDTH = np.array([1, 1, 2, 3, 24, 9, 12, 22, 0, 0])
CORR = np.array([0, 1, 2, 3, 4, 3, 2, 1, 0, 0])


def encode(g, u, table):
    assert g.min() >= -8192 and g.max() < 8192 and u.min() >= -524288 and u.max() < 524288
    m = abs(g)
    s = (g < 0).astype(np.int64)
    key = np.where(m >= 4096 + s, 9, np.searchsorted(LOW[1:9], m, side="right"))
    t = key // 2
    j = key % 2
    r = m - LOW[key] - (key == 9) * s
    a = r % 64
    b = np.where(t == 4, r // 64, WIDTH[key] - a)
    assert a.min() >= 0 and b.min() >= 0 and b.max() < 64
    mag = LOW[key] + a + (t == 4) * (64 * b + j * s)
    assert np.array_equal((1 - 2 * s) * mag, g)
    act = table[g.clip(-256, 256) + 256] + np.maximum(0, g - 256)
    assert np.array_equal(act, (1 - s) * mag - CORR[key])
    local = (1 - s) * (LOW[key] % 16 + a) - CORR[key]
    z = (act * u + 8) % 16 - 8
    carry = (local * (u % 64) + 8) // 16
    assert np.array_equal(local * (u % 64), carry * 16 + z)
    assert carry.min() >= -64 and carry.max() < 448

    def cells(v, n):
        return [(v >> i) & 7 for i in range(0, 3 * n, 3)]

    digits = [
        s,
        t,
        j,
        *cells(a, 2),
        *cells(b, 2),
        *cells(u + 524288, 7),
        *cells(z + 8, 2),
        *cells(carry + 64, 3),
    ]
    return (np.stack(digits) - 4).astype(np.int8)


class GateTables:
    def __init__(self, rows, table, paired=False):
        if rows > 27:
            raise ValueError("at most 27 rows in this schedule")
        self.rows = rows
        self.table = table
        self.data = np.zeros((3, 64, 256, 1024), np.int8)
        # The last unused planes are physically zero. Every active piece
        # is initialized with a valid code, even beyond the last token.
        self.lanes = 21 if paired else 19
        x = np.zeros(1, np.int64)
        for piece in range(3):
            start = piece * self.lanes
            self.data[:, start : start + 19] = encode(x, x, table)[:, None, :]
            self.data[:, start + 19 : start + self.lanes] = -1

    def emit(self, layer, raw):
        g = (raw[:, 5 * 1024 : 8 * 1024] + 32768) >> 16
        u = (raw[:, 8 * 1024 : 11 * 1024] + 512) >> 10
        for tile in range(3):
            segment = slice(tile * 1024, (tile + 1) * 1024)
            packed = encode(g[:, segment], u[:, segment], self.table)
            for i in range(self.rows):
                piece, slot = divmod(layer * self.rows + i, 256)
                start = piece * self.lanes
                self.data[tile, start : start + 19, slot] = packed[:, i]

    def tops(self, layer, pair, x, y):
        tile, lane = divmod(pair, 2)
        piece, slot = divmod(layer * self.rows + np.arange(self.rows), 256)
        self.data[tile, piece * 21 + 19 + lane, slot] = x + 2 * y - 1


def check(table):
    # Enumerate every valid sign, interval and distance tuple, including
    # every redundant spelling on the two tails and negative zero.
    table = np.asarray(table, dtype=np.int64)
    s, i, a, b = np.indices((2, 10, 64, 64))
    use = (i >= 8) | (a + b == WIDTH[i])
    s, i, a, b = [v[use] for v in (s, i, a, b)]
    mag = LOW[i] + a + (i >= 8) * (64 * b + (i % 2) * s)
    g = (1 - 2 * s) * mag
    assert np.array_equal(np.unique(g), np.arange(-8192, 8192))
    act = (1 - s) * mag - CORR[i]
    assert np.array_equal(act, table[g.clip(-256, 256) + 256] + np.maximum(0, g - 256))
    local = (1 - s) * (LOW[i] % 16 + a) - CORR[i]
    u = np.arange(64)[:, None]
    carry = (local * u + 8) // 16
    residue = local * u - 16 * carry
    assert np.array_equal(residue, (act * u + 8) % 16 - 8)
    assert -64 <= carry.min() <= carry.max() < 448
    print(
        "legal gate codes",
        len(g),
        "gates",
        len(np.unique(g)),
        "low products",
        carry.size,
        "carry range",
        int(carry.min()),
        int(carry.max()),
    )


if __name__ == "__main__":
    import sys
    from pathlib import Path

    check(np.frombuffer(Path(sys.argv[1]).read_bytes()[-1026:], "<i2"))
