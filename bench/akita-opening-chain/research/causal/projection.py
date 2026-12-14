"""Account for the projection shared between the model and residual proofs."""
import csv
from pathlib import Path
import struct
import sys
import tempfile

import blosc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "attention"))
from traffic import trial

root, out = (Path(arg).resolve() for arg in sys.argv[1:3])
src = Path(__file__).resolve().parents[2] / "results"
blosc.set_nthreads(4)
with (src / "weighted/compare.csv").open() as f:
    previous = {r["case"]: r for r in csv.DictReader(f)}
with (src / "weighted/trees.csv").open() as f:
    sizes = {r["case"]: r for r in csv.DictReader(f)}
with (src / "interval/transport.csv").open() as f:
    old = {r["case"]: r for r in csv.DictReader(f) if r["scheme"] == "interval" and r["method"] == "shuffle"}
with tempfile.TemporaryDirectory() as tmp, (out / "compare.csv").open() as f, (out / "projection.csv").open("x") as dest:
    table = csv.writer(dest, lineterminator="\n")
    table.writerow("case prompt predictions rows padding unique_tokens removed_B scalar_B opening_savings_B packet_savings_B packet_B shuffle_savings_B shuffled_B".split())
    for r in csv.DictReader(f):
        case = r["case"]
        ref = previous[case]
        for k in ("request", "bits", "state", "qa"):
            assert r[k + "_sha256"] == ref[k + "_sha256"]
        for k in ("products_B", "qa-products_B", "T", "R", "nonempty_bins"):
            assert r[k] == ref[k]
        d = root / case / "public"
        req = (d / "request").read_bytes()
        p, n = struct.unpack_from("<II", req)
        t = p + n - 1
        assert (t, n) == (int(r["T"]), int(r["R"]))
        tokens = struct.unpack_from(f"<{t}I", req, 8)
        assert int(r["hints_B"]) == 4 * n
        assert int(ref["hints_B"]) == 2048 * t + 4 * n
        assert int(r["reduction_B"]) == int(ref["reduction_B"]) + 16
        opens = sum(int(ref[k]) - int(r[k]) for k in ("opening_B", "state-opening_B", "qa-opening_B"))
        total = int(r["packet_B"])
        delta = int(ref["packet_B"]) - total
        assert delta == 2048 * t - 16 + opens
        compressed, _, _, check = trial(d / "hints", "shuffle", Path(tmp) / "restored")
        assert check == r["hints_sha256"]
        kept = old[case]
        shuffled = total - 4*n + compressed + sum(int(kept[k]) - int(r[k]) for k in ("state_B", "qa_B"))
        header = sizes[case]
        table.writerow([case, p, n, t, int(header["height"]) - t, len(set(tokens)), 2048*t, 16, opens,
                         delta, total, int(header["shuffled_B"]) - shuffled, shuffled])
