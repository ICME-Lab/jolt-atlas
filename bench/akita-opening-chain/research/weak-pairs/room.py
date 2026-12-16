#!/usr/bin/env python3
"""I0527. Price sufficient integer rooms, conditional on the specified alignments."""
from pathlib import Path
import csv
import sys

base = Path(sys.argv[1])
P = (1 << 64) - 59
sizes = dict(byte=(8, 2), six=(6, 3), four=(4, 4))
cases = list(csv.DictReader((base / "profiles.csv").open()))
assert len(cases) == 21 and len(set(r["case"] for r in cases)) == 21
with (base / "room.csv").open("w") as out:
    rows = csv.writer(out, lineterminator="\n")
    rows.writerow("case,bits,planes,negative_reach,positive_reach,residues,z_bound,alpha_l1,common_B,common_min_ok,common_K,common_ok,cross_B,cross_min_ok,cross_K,cross_ok".split(","))
    for r in cases:
        tag = r.pop("case")
        short = tag.split("-")[0]
        bits, m = sizes.get(short, (16, 1))
        a = {k: int(v) for k, v in r.items()}
        n = a["carrier"]
        assert n >= 4 and n & (n - 1) == 0 and a["ambient"] % n == 0
        h = a["ambient"] // n
        assert n*h*a["blocks"]*a["positions"] == (1 << a["n"])
        assert a["chunks"] == 1 and a["group"] == 0
        radix = 1 << a["source_log"]
        series = sum(radix**i for i in range(a["digits"]))
        neg, pos = series*int(radix//2), series*int(radix//2-1)
        R = 1 << (bits-1)
        assert series == a["recompose"] and neg >= R and pos >= R-1
        L = a["alpha_l1"]
        Z = a["z_bound"]
        assert L == 2*(a["pm1"] + 2*a["pm2"])
        assert Z == series*((1 << (a["fold_digits"]*a["fold_log"]))-1)
        row = [tag, bits, m, neg, pos, h, Z, L]
        if m > 1:
            K = 1 << {2:32,3:20,4:16}[m]
            for B in (Z+L*R, (Z+L*R)*L**(m-1)):
                def valid(k):
                    return int(B < k and B*sum(k**i for i in range(m)) < P)
                row += [B, valid(B+1), K, valid(K)]
        else:
            row += [""]*8
        rows.writerow(row)
