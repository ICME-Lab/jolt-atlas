"""Separate the effect of grouping openings from re-planning the outer commitment."""
from pathlib import Path
import csv
import hashlib
import sys

from portable import FILES

out, work = map(Path, sys.argv[1:3])
pairs = sys.argv[3:] or ["batched,single", "late,lateall", "split,joined", "wide,wideall"]
cases = ["p54", "p54-jp", "p216", "wiki00", "p1001", "wiki23", "p1024", "pmax"]


def collect(mode, name):
    d = work/mode/name/"public"
    assert d.is_dir() and all(p.is_file() and not p.is_symlink() for p in d.iterdir())
    return {p.name: p.read_bytes() for p in d.iterdir()}


rows = []
for combo in pairs:
    a, b = combo.split(",")
    for name in cases:
        x, y = collect(a, name), collect(b, name)
        assert x.keys()-y.keys() == {"opening"} and len(y) == 13 and y.keys() < x.keys()
        catalog, = (k for k in y if k.startswith("state-") and k.endswith(".akita"))
        rest = y.keys()-{"state-opening", catalog}
        changed = {k for k in rest if x[k] != y[k]}
        assert all(len(x[k]) == len(y[k]) for k in rest)
        assert x["state"][:-256] == y["state"][:-256]
        assert changed == (set() if catalog == "state-20.akita" else
                           {"state", "products", "qa-products", "reduction"}), (a, b, name, changed)
        kept = sorted(rest-changed)
        h = hashlib.sha256()
        for k in kept:
            h.update(k.encode()+b"\0"+len(x[k]).to_bytes(8, "little")+x[k])
        arithmetic = sum(len(y[k]) for k in rest if k in FILES)
        before, after = len(x["opening"])+len(x["state-opening"]), len(y["state-opening"])
        extra = len(y[catalog])-len(x[catalog])
        saved = sum(map(len, x.values()))-sum(map(len, y.values()))
        assert saved == before-after-extra
        rows.append([name, a, b, len(kept), "+".join(sorted(changed)), arithmetic, before, after,
                     before-after, extra, saved, h.hexdigest()])
with out.open("x") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(("case separate joint identical_files changed_files arithmetic_B separate_openings_B "
                "joint_opening_B saved_B catalog_extra_B public_saved_B common_sha256").split())
    w.writerows(rows)
