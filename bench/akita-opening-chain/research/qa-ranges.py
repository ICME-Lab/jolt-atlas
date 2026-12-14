"""Check FlashProve §11.3's input range against the Q10 tensors used for I0144."""
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "attention"))
from measure import public

root, out = map(Path, sys.argv[1:])
data = Path(__file__).resolve().parents[1] / "results/attention"
with (data / "public.csv").open() as f:
    sizes = {(r["case"], int(r["layer"])): [int(r[j]) for j in ("Q0", "Q1", "K", "V", "O", "down")]
             for r in csv.DictReader(f)}
with (out / "ranges.csv").open("w") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["case", "T", "layer", "tensor", "count", "min", "max", "outside2047", "outside_i16"])
    for name in dict.fromkeys(n for n, _ in sizes):
        for layer, t, q, k, v, _, escapes in public(root, name):
            assert sizes[name, layer] == [2048 * t + 4 * e for e in escapes]
            for key, values in zip(("q", "kx", "v"), (q, k, v)):
                writer.writerow([name, t, layer, key, values.size, values.min(), values.max(),
                                 np.count_nonzero(abs(values) > 2047),
                                 np.count_nonzero((values < -32768) | (values > 32767))])
