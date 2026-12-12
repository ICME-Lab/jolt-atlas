"""Partial interactive error accounting for the stored full-layout inventory."""

import csv
from collections import Counter
from fractions import Fraction
from math import log2
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "results"
p = 2**64 - 59


def read(name):
    with (root / f"flashprove-{name}.csv").open() as f:
        return list(csv.DictReader(f))


segments = read("segments")
arrays = read("arrays")
# Each table uses row and column padding separately. Cubic coordinates
# use three parallel base tables with identical index dimensions.
bits = {}
for r in arrays:
    n = sum((int(r[k]) - 1).bit_length() for k in ("rows", "cols"))
    key = int(r["reader"])
    bits[key] = max(n, bits.get(key, 0))
assert set(bits) == set(range(1, 26)) and len(segments) == len(bits)
q = sum(int(s["Q"]) for s in segments)
N = max(bits.values())
print(
    "segments",
    len(bits),
    "max_index_bits_histogram",
    sorted(Counter(bits.values()).items()),
)
print("Q_only", q, "max_bits", N)
# The SMALL bound assumes original ordering and the two-bit distribution.
small = Fraction(len(bits), 2**128)
chi = Fraction(q, p**3)
print(
    "old_byte_mod_3 worst_subset_mass=171/256 bits_for_128=%.4f"
    % (-128 * log2(171 / 256))
)
print("two_bit worst_subset_mass=1/2 bits_for_128=128")
for batches in [25, 5, 4, 3, 2, 1]:
    # Each batch is normalized to its maximum dimension. Sorting by
    # dimension and equal counts is a hypothetical grouping, not a schedule.
    groups = [
        sorted(bits.values())[i * len(bits) // batches : (i + 1) * len(bits) // batches]
        for i in range(batches)
    ]
    cost = sum(1 + 2 * max(g) for g in groups)
    extra = sum(len(g) - 1 for g in groups)
    error = small + chi + Fraction(extra, p**3) + Fraction(cost, p**2)
    print(
        f"batches={batches} direct_units={cost} partial_bits={-log2(error):.5f} fraction_of_120_budget={float(error * 2**120):.5f}"
    )
print(
    "excluded: NCm, other model checks, PCS, Fiat-Shamir, masking and any further reductions"
)
