"""Check the four sources of wire savings and reconcile all ten packet files."""
import csv
from pathlib import Path
import sys

out = Path(sys.argv[1])
base = Path(__file__).resolve().parents[2] / "results"


def load(scheme, file):
    with (base / scheme / file).open() as f:
        return {r["case"]: r for r in csv.DictReader(f)}


def scalar(b):
    return 16 * (b*b + 2)


def fraction(b):
    return 16 * (b*b + 2*b + 3)


def saved(t):
    n = t.bit_length() - 1
    assert 1 << n == t and t in (64, 256, 1024)
    state = 56*scalar(n+12) - 14*scalar(n+14)
    gap = 28 * (2*scalar(n+13) - scalar(n+14)) if n == 10 else 0
    # The last eight planes of each layer have 1024*t entries together.
    extra = [2, 1, 0]*4 if n == 10 else [4, 3, 2]
    tail = 28*scalar(n+10) - sum(scalar(n+10+i) for i in extra)
    pairs = 14 * (2*fraction(2*n+3) - fraction(2*n+4))
    return state, gap, tail, pairs


previous = load("linked", "compare.csv")
previous["pmax"] = load("weighted", "compare.csv")["pmax"]
sizes = load("linked", "projection.csv")
sizes["pmax"] = load("weighted", "trees.csv")["pmax"]
with (out / "compare.csv").open() as f, (out / "grouped.csv").open("x") as dest:
    table = csv.writer(dest, lineterminator="\n")
    table.writerow("case height state_B gap_B tail_B fraction_B tree_savings_B opening_savings_B packet_savings_B packet_B shuffled_B old_fraction_ns new_fraction_ns old_peak_B new_peak_B".split())
    for r in csv.DictReader(f):
        name = r["case"]
        old = previous[name]
        for k in ("request", "bits", "hints", "state", "qa"):
            assert old[k + "_sha256"] == r[k + "_sha256"], (name, k)
        for k in ("panel", "T", "R", "reduction_B", "nonempty_bins", "checked_bins"):
            assert old[k] == r[k], (name, k)
        t = {"54": 64, "216": 256}.get(r["panel"], 1024)
        state, gap, tail, pairs = saved(t)

        def delta(k):
            return int(old[k + "_B"]) - int(r[k + "_B"])

        assert state == delta("products")
        assert gap + tail + pairs == delta("qa-products")
        trees = state + gap + tail + pairs
        opens = sum(delta(k) for k in ("opening", "state-opening", "qa-opening"))
        assert delta("packet") == trees + opens
        # The only compressed files are hints, state and qa. All three match by hash.
        table.writerow([name, t, state, gap, tail, pairs, trees, opens, delta("packet"), r["packet_B"],
                        int(sizes[name]["shuffled_B"]) - delta("packet"), old["qa_fractions_ns"], r["qa_fractions_ns"],
                        old["prover_peak_B"], r["prover_peak_B"]])
