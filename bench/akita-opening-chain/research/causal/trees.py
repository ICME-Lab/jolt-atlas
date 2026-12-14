"""Compare both tree streams with the interval format on the identical side tables."""
import csv
from pathlib import Path
import sys

src = Path(__file__).resolve().parents[2] / "results"
out = Path(sys.argv[1])


def parts(bits):
    # After the root there are 1, 2, ..., bits-1 variables at successive layers.
    return 16 * (bits * (bits - 1) // 2), 16 * (bits - 1)


def size(height):
    b = height.bit_length() - 1
    state = [b + 12] * 57
    # Per layer: 3 scalar ranges, gap remainders and a fraction tree.
    blocks = 4 if height == 1024 else 1
    intervals = 1 + b + (24 * 28 // blocks - 1).bit_length()
    qa = [b + 14, b + 13, b + 10, 2 * b + 3, 2 * b + 3] * 28 + [intervals] * blocks
    return [[sum(xs) for xs in zip(*(parts(v) for v in trees))] for trees in [state, qa]]


with (src / "interval/compare.csv").open() as f:
    prev = {r["case"]: r for r in csv.DictReader(f)}
with (src / "interval/transport.csv").open() as f:
    shuffle = {r["case"]: int(r["transport_B"]) for r in csv.DictReader(f)
               if r["scheme"] == "interval" and r["method"] == "shuffle"}
with (out / "compare.csv").open() as f, (out / "trees.csv").open("x") as dest:
    writer = csv.writer(dest, lineterminator="\n")
    writer.writerow("case height state_eq_B state_first_B qa_eq_B qa_first_B opening_savings_B tree_savings_B packet_savings_B packet_B shuffled_B".split())
    for r in csv.DictReader(f):
        name = r["case"]
        ref = prev[name]
        for key in ("request", "hints", "bits", "state", "qa"):
            assert ref[key + "_sha256"] == r[key + "_sha256"], (name, key)
        assert ref["reduction_B"] == r["reduction_B"]
        assert ref["nonempty_bins"] == r["nonempty_bins"] == r["checked_bins"]
        height = {"54": 64, "216": 256}.get(r["panel"], 1024)
        state, qa = size(height)

        def delta(key):
            return int(ref[key + "_B"]) - int(r[key + "_B"])

        assert delta("products") == sum(state) and delta("qa-products") == sum(qa)
        trees = sum(state) + sum(qa)
        opens = sum(delta(k) for k in ("opening", "state-opening", "qa-opening"))
        assert delta("packet") == trees + opens
        # The three compressed files match by hash, all others count at full length.
        writer.writerow([name, height, *state, *qa, opens, trees, delta("packet"),
                         r["packet_B"], shuffle[name] - delta("packet")])
