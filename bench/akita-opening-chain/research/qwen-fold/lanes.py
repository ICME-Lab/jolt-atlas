"""Exact worst-case sums per ring lane, independent of sparse signs and shifts."""

import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
cells = [np.memmap(root / f"w{i:02}.i16", "<i2", "r", shape=(16, 1024, 1024)) for i in range(38)]
live = [cells[i // 15][i % 15] for i in range(420)] + [cells[28 + i // 16][i % 16] for i in range(149)]
assert len(live) == 569 and not live[-1][384:].any()
print(
    "column,abs_max,block_abs,block_top31,column_abs,column_top31,abs_violations,top31_violations,cap32,cap48,cap64,cap80,cap96"
)
for i in range(36):
    rows = np.zeros((8, 1024, 2, 1024), np.int16)
    for k, a in enumerate(live[16 * i : 16 * (i + 1)]):
        rows[k // 2, :, k % 2] = a
    assert rows.min() >= -2048 and rows.max() < 2048
    values = np.abs(rows.reshape(8, 1024, 128, 16).swapaxes(-1, -2)).copy(order="C")
    full = values.sum(-1, dtype=np.int32)
    envelopes = [
        8 * 31 * c + np.maximum(values - c, 0).sum((0, 3), dtype=np.int32).max() for c in (32, 48, 64, 80, 96)
    ]
    values.partition(97, axis=-1)
    tight = values[..., 97:].sum(-1, dtype=np.int32)
    u, v = full.sum(0), tight.sum(0)
    print(
        i,
        values.max(),
        full.max(),
        tight.max(),
        u.max(),
        v.max(),
        (u > 32767).sum(),
        (v > 32767).sum(),
        *envelopes,
        sep=",",
        flush=True,
    )
