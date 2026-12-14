"""Prepare position-only bit masks once. Check all signed Q10 values."""

import hashlib
import sys
from pathlib import Path

import numpy as np

src, dest = (Path(s) for s in sys.argv[1:])
dest.mkdir(exist_ok=True)
total = 0
digest = hashlib.sha256()
for group in range(38):
    n = (15 * 1024 if group < 28 else min(16384, 151936 - (group - 28) * 16384)) * 1024
    x = np.memmap(src / f"w{group:02}.i16", "<i2", mode="r")
    assert x.size == 1 << 24 and not x[n:].any()
    x = x[:n]
    assert x.min() >= -2048 and x.max() < 2048
    hi = ((x + 128) >> 8).astype(np.int8)
    j = np.flatnonzero(hi).astype(np.uint32)
    extra = j | (hi[j].astype(np.uint32) << 24)
    # Eight bits for each of eight rows of a fixed column.
    low = x.astype(np.uint8).reshape(-1, 8, 1024)
    masks = np.zeros((len(low), 1024, 8), np.uint8)
    for r in range(8):
        masks |= np.unpackbits(low[:, r, :, None], axis=-1, bitorder="little") << r
    test = np.empty_like(low)
    for r in range(8):
        test[:, r, :] = np.packbits((masks >> r) & 1, axis=-1, bitorder="little")[:, :, 0]
    rec = test.view(np.int8).astype(np.int16).reshape(-1)
    rec[extra & 0xFFFFFF] += 256 * (extra >> 24).astype(np.int8).astype(np.int16)
    assert np.array_equal(rec, x)
    blob = masks.tobytes() + extra.astype("<u4").tobytes()
    total += len(blob)
    digest.update(blob)
    (dest / f"w{group:02}.mask").write_bytes(blob)
print("all signed weights restored, mask and correction bytes", total, "sha256", digest.hexdigest())
