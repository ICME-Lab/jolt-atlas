"""Logical source bytes only. No GPU allocation, model weights or workspace."""
import csv
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parents[1]
unit = 1 << 30
chunk = 1 << 24
sizes = Counter()
moments = Counter()
packed = Counter()
borrowed = 0
with (root / "results/flashprove-arrays.csv").open() as f:
    for row in csv.DictReader(f):
        link = int(row["owner"])
        if link != int(row["reader"]):
            borrowed += 1
            continue
        name = row["array"]
        kind = name if name in ("U3", "ZZ", "BZ") else "M"
        moment = {"M": 0, "U3": 1, "ZZ": 2, "BZ": 2}[kind]
        cells = int(row["rows"]) * int(row["cols"])
        sizes[kind] += cells
        moments[link, moment] += cells * (3 if kind == "U3" else 1)
        packed[link] += cells * {"M": 3, "U3": 24, "ZZ": 2, "BZ": 2}[kind]
assert len(moments) == 75 and borrowed == 24
print("Full layout, one request, logical source sizes only")
for kind, width in [("M", 3), ("ZZ", 2), ("BZ", 2), ("U3", 24)]:
    n = sizes[kind]
    words = n * (3 if kind == "U3" else 1)
    print(f"{kind} cells={n} words={words} dense_GiB={words*8/unit:.6f} narrow_GiB={n*width/unit:.6f}")
padded = Counter()
for (link, _), n in moments.items():
    padded[link] += (n + chunk - 1) // chunk * chunk * 8
n = sum(moments.values())
assert n == 10585335373 and sum(padded.values()) == 681 * chunk * 8
print(f"dense_GiB={n*8/unit:.6f} padding_GiB={(sum(padded.values())-n*8)/unit:.6f}")
for label, sizes in [("narrow_unpadded", packed), ("dense_padded", padded)]:
    print(f"{label} total_GiB={sum(sizes.values())/unit:.6f} largest_link_GiB={max(sizes.values())/unit:.6f}")
print("one_chunk_MiB=128")
