"""Replay the 4B registration directly from the old disjoint BF16 ranges."""
from contextlib import redirect_stdout
import csv
import sys
from pathlib import Path

import numpy as np

here = Path(__file__).resolve()
sys.path[:0] = [str(here.parents[1] / "qwen35-transfer"), str(here.parents[4] / "qwen3-4b-proof")]
import four_data
import register

work, out = map(Path, sys.argv[1:3])
with redirect_stdout(sys.stderr):
    get, _ = four_data.assemble(work)


def tensor(key):
    [(suffix, shape, raw)] = get("model."+key+".weight")
    assert not suffix
    return np.frombuffer(raw, "<u2").reshape(shape)


report = register.convert(tensor, sys.stdout.buffer, out)
folder = here.parents[2] / "results/qwen4b"
expected = list(csv.DictReader((folder / "headbounds4.csv").open()))
channels = [r for r in csv.DictReader((folder / "channels.csv").open()) if r["model"] == four_data.model]
scale = [r for r in csv.DictReader((folder / "scale.csv").open())
         if r["model"] == four_data.model and r["arm"] == "fine8"]
for row, old, widths, bound in zip(report["bounds"], expected, channels, scale, strict=True):
    for key, val in row.items():
        target = {**old, **widths, "multiply_cap": widths["fine_multiply"], "down_cap": bound["envelope"]}
        assert str(val) == target[key], (row["layer"], key, val, target.get(key))
sys.stdout.buffer.write((out / "constants.bin").read_bytes())
print(report["weights"], report["constants"], file=sys.stderr)
