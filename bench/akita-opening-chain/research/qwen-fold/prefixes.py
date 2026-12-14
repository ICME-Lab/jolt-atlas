"""Split the same causal trace into independent one-label prefix statements."""

import os
import struct
import sys
from pathlib import Path

root = Path(sys.argv[1])
req = (root / "request").read_bytes()
p, r = struct.unpack("<II", req[:8])
n = p + r - 1
hints = (root / "hints").read_bytes()
digits = (root / "digits.i8").read_bytes()
bridges = []
limbs = []
i, j = n * 2048, 0
for layer in range(28):
    for c in range(12):
        start = i
        cuts = []
        for s in range(n):
            for _ in range(1024):
                i += 6 if hints[i : i + 2] == b"\x00\x80" else 2
            cuts.append(i)
        bridges.append((start, cuts))
        step = (6 if 5 <= c < 8 else 4) * 1024
        limbs.append((j, step))
        j += n * step
assert i + 4 * r == len(hints) and j + 149 * r * 9 * 1024 <= len(digits)
for case in range(r):
    length = p + case
    d = root / f"single{case + 1}"
    d.mkdir(exist_ok=True)
    for name in ["matrix.akita", "joint.akita", "model", "registered"] + [
        f"w{k:02}.i16" for k in range(38)
    ]:
        if not (d / name).exists():
            os.link(root / name, d / name)
    (d / "request").write_bytes(struct.pack("<II", length, 1) + req[8 : 8 + (length + 1) * 4])
    data = (
        hints[: length * 2048]
        + b"".join(hints[start : cuts[length - 1]] for start, cuts in bridges)
        + hints[i + case * 4 : i + case * 4 + 4]
    )
    (d / "hints").write_bytes(data)
    cells = b"".join(digits[start : start + length * step] for start, step in limbs)
    cells += b"".join(
        digits[j + (t * r + case) * 9216 : j + (t * r + case + 1) * 9216] for t in range(149)
    )
    assert len(cells) == (length * 1512 + 1341) * 1024
    (d / "digits.i8").write_bytes(cells.ljust(2**24, b"\0"))
    print("single", case + 1, "tokens", length, "bridges", len(data), "cells", len(cells))
