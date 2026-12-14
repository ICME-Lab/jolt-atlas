"""Count the two bottom passes in the verified I0156 and I0158 layouts."""
from pathlib import Path
import csv
import hashlib
import struct
import sys


def maxima(data, t):
    # Pinned grouped examples. Their interval codes all fit in three bytes.
    at = 4 * 65536 * (5 if t == 1024 else 2)
    for _ in range(28):
        labels = data[at:at+72*t]
        assert all(x[0] != b"\xff\xff\xff" for x in struct.iter_unpack("3s", labels))
        at += len(labels)
        peaks = struct.unpack_from(f"<{16*t}H", data, at)
        assert all(v <= k % t for k, v in enumerate(peaks))
        at += 32*t
        for _ in range(120):
            at += 4 + 4*struct.unpack_from("<I", data, at)[0]
        yield peaks
    # The rest is the verified Akita commitment, encoded in Fp64.
    assert len(data)-at == 256


def counts(data, t):
    # Each pair index below stands for two adjacent key columns in two layers.
    m = t//2
    by_count = [0]*4
    peaks = maxima(data, t)
    for a, b in zip(peaks, peaks):
        for h in range(16):
            for r in range(m):
                k = (h+1)*t-1-r
                # Right of r, each winning key may move once. At the
                # boundary, count a split pair only once across both layers.
                cut = {r//2} if r % 2 == 0 else set()
                for key in (a[k], b[k]):
                    s = t-1-key
                    if s > r:
                        cut.add(s//2)
                by_count[len(cut)] += 1
    rows = 14*16*m
    assert sum(by_count) == rows
    total = rows*m
    exc = sum(i*n for i, n in enumerate(by_count))
    reg = total-exc
    # Count explicit extension products at the source level. Include equality
    # generation and recombination for the curvature, excluding operations
    # only on the old endpoints or prefix and other scalar bookkeeping.
    inner = min(256, 4*t*t)
    outer = 4*t*t//inner
    old = 16*total + 14*(inner+outer-2+outer)
    # Per paired tree, each of the two caches holds 4*t*2*2 values.
    table = 16*t
    new = 2*reg + 17*exc + 14*(m+16*m-2+2*table) + 7*rows
    assert new < old
    return [total, exc, *by_count, 6*reg, old, new, 4*reg, 6*reg, reg,
            12*rows, 16*total, 16*table, 16*(table+2*m+16*m)]


root, out = (Path(s) for s in sys.argv[1:3])
base = Path(__file__).resolve().parents[2] / "results/grouped/compare.csv"
with base.open() as f:
    cases = {r["case"]: r for r in csv.DictReader(f)}
with out.open("x") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(("case height pairs fallback rows_0 rows_1 rows_2 rows_3 saved_numerators "
                     "old_ext_mult new_ext_mult new_base_mult new_wide_mult new_word_mult "
                     "signed_reductions word_read_B projection_B leading_tables_B").split())
    for name in sys.argv[3:] or cases.keys():
        row = cases[name]
        data = (root / name / "public/qa").read_bytes()
        assert hashlib.sha256(data).hexdigest() == row["qa_sha256"]
        height = {"54": 64, "216": 256}.get(row["panel"], 1024)
        writer.writerow([name, height, *counts(data, height)])
