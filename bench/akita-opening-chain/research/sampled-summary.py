"""Summarize full-shape synthetic H100 trials. All durations below are milliseconds."""

import csv
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

p = Path(__file__).resolve().parents[1] / "results"


def fields(line):
    return {k: float(v) for k, v in re.findall(r"(\w+)=([\d.]+)", line)}


record = {}
walk = defaultdict(float)
for line in (p / "sampled-h100.log").read_text().splitlines():
    f = fields(line)
    if line.startswith("start ./bridge"):
        key = line.split()[2]
        entry = record[key] = {"trials": []}
    if line.startswith("io "):
        assert f["cached_pages"] == 0
        entry["io"] = f
    if line.startswith("bridge ") and f["trial"]:
        entry["trials"].append(f)
    if line.startswith("pow_rounds="):
        entry["pcs"] = f
    if line.startswith("stage=0"):
        entry["reduced"] = f
    if line.startswith("FlashProve "):
        walk[int(f["trial"])] += f["ms"]
    if line.startswith("end "):
        assert not f["status"]
for line in (p / "sampled-verified.log").read_text().splitlines():
    if "views=" in line:
        record[line.split()[0]]["view"] = fields(line)
assert len(record) == 12 and len(walk) == 4
resident = walk.pop(0)
stream = median(walk.values())
print(
    "FlashProve two walks, no-copy single pair / streaming median, range",
    resident,
    round(stream, 3),
    round(min(walk.values()), 3),
    round(max(walk.values()), 3),
)
with (p / "sampled-summary.csv").open("w") as out:
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        "k,B,width,bytes,read,transfer,int8,mix,rounds,bridge,commit,open,wire_pack,subtotal,with_read,pcs_peak_bytes,pcs_proof_bytes,own_view_bytes,open_reduced".split(
            ","
        )
    )
    for key, row in sorted(record.items()):
        t = row["trials"]
        assert len(t) == 5
        k, b, width = 1 << (int(t[0]["n"]) - 22), int(t[0]["B"]), int(t[0]["width"])
        med = lambda field: median(x[field + "_ms"] for x in t)
        pcs = row["pcs"]
        subtotal = med("total") + pcs["commit_ms"] + pcs["opening_ms"] + pcs["pack_ms"]
        read = row["io"]["selected_read_ms"]
        total = subtotal + read
        writer.writerow(
            [
                k,
                b,
                width,
                int(row["io"]["bytes"]),
                read,
                *(med(x) for x in ["transfer", "int8", "mix", "rounds", "total"]),
                pcs["commit_ms"],
                pcs["opening_ms"],
                pcs["pack_ms"],
                round(subtotal, 3),
                round(total, 3),
                int(pcs["sampled_peak_vram_bytes"]),
                int(pcs["proof_bytes"]),
                int(row["view"]["view_bytes"]),
                row.get("reduced", {}).get("opening_ms", ""),
            ]
        )
        print(
            k,
            b,
            width,
            "subtotal / with read / streamed slack / slack per request",
            *(round(x, 3) for x in (subtotal, total, stream - total, (stream - total) / b)),
        )
print("Direct bytes / (one opening + view), excluding common W and public authentication")
for k in [64, 128, 256]:
    for b in (1, 24):
        x = record[f"c{22 + k.bit_length() - 1}b{b}/d11"]
        direct = x["io"]["bytes"]
        shared = x["pcs"]["proof_bytes"]
        own = x["view"]["view_bytes"]
        print(k, b, int(direct), int(shared), int(own), round(direct / (own + shared), 1))
joint = defaultdict(lambda: {"trials": []})
act = defaultdict(list)
for kind in ("joint", "planes"):
    for line in (p / f"sampled-{kind}-h100.log").read_text().splitlines():
        f = fields(line)
        if line.startswith(("start ./bridge", "start ./stdpcs")):
            row = joint[line.split()[2]]
        elif line.startswith("io "):
            assert f["cached_pages"] == 0 and f["bytes"] == 1054459672
            row["read"] = f["selected_read_ms"]
        elif line.startswith("bridge ") and f["trial"]:
            row["trials"].append(f)
        elif line.startswith("pow_rounds="):
            assert f["pow_rounds"] == 438
            row[kind] = f
        elif line.startswith("activation ") and f["trial"]:
            act[int(f["rows"])].append(f["ms"])
        elif line.startswith("end "):
            assert not f["status"]
assert len(joint) == 4
print("Compact 199-column trials, read/bridge from joint host. PCS from annotated host.")
for B, baseline in ((1, 58796), (24, 220944)):
    rows = [joint[f"c29b{B}/r{i}"] for i in (0, 1)]
    assert all(len(r["trials"]) == 5 for r in rows)

    def component(i, x):
        return median(f[x + "_ms"] for f in rows[i]["trials"])

    for kind in ("joint", "planes"):
        total = []
        for i, r in enumerate(rows):
            f = r[kind]
            base = component(i, "total") + f["commit_ms"] + f["opening_ms"] + f["pack_ms"]
            total.append(base + r["read"])
            print(
                f"B={B} {kind} r={i} read={r['read']:.3f} bridge={component(i, 'total'):.3f} commit={f['commit_ms']:.3f} "
                f"open={f['opening_ms']:.3f} pack={f['pack_ms']:.4f} no_read={base:.3f} with_read={total[i]:.3f}"
            )
        print(f"full twice subtotal={sum(total):.3f}")
    second = rows[1]["planes"]
    retained = (
        total[0] + component(1, "mix") + component(1, "rounds") + second["opening_ms"] + second["pack_ms"]
    )
    print(
        f"B={B} retained scenario={retained:.3f} fraction_stream={retained / stream:.5f} fraction_no_copy={retained / resident:.5f}"
    )
    for label, cost in [("repeat", sum(total)), ("retained", retained)]:
        print(
            f"{label} if 100% of the isolated streamed time is visible and no other costs change, "
            f"net={stream - cost:.3f} ratio={baseline / (baseline - stream + cost):.4f} "
            f"extra room at 1.10x={stream - cost - baseline / 11:.3f}"
        )
    print("net needed for 1.10x", round(baseline / 11, 3))
a = {i: median(v) for i, v in act.items()}
assert all(len(act[i]) == 3 for i in (106, 104, 42, 12, 10, 5))
print("EngineGpu main-only medians on planes host", a)
full = a[106] + 11 * a[104] + 12 * a[42]
saved = sum((a[i] - a[j]) * c for i, j, c in [(106, 12, 1), (104, 10, 11), (42, 5, 12)])
direct = 12 * sum(record[f"c{n}b24/d11"]["pcs"]["commit_ms"] for n in [29, 28])
print(
    f"Per-request initial send subtotal={full:.3f} row-count sensitivity={saved:.3f} "
    f"separate dense commits proxy={direct:.3f} proxy/sensitivity={direct / saved:.2f}"
)
# Last host, two repetitions with the g from the published proof.
replay = []
reference = defaultdict(float)
for line in (p / "sampled-final-h100.log").read_text().splitlines():
    f = fields(line)
    if line.startswith("io "):
        assert f["cached_pages"] == 0 and f["bytes"] == 1054459672
        replay.append(dict(read=f["selected_read_ms"], trials=[]))
    elif line.startswith("bridge ") and f["trial"]:
        replay[-1]["trials"].append(f)
    elif line.startswith("pow_rounds="):
        assert f["pow_rounds"] == 438
        replay[-1].update(f)
    elif line.startswith("FlashProve "):
        reference[int(f["trial"])] += f["ms"]
    elif line.startswith("end "):
        assert not f["status"]
print("Published g on the same device as one additional pair of synthetic upstream walks")
assert len(replay) == 2 and len(reference) == 2
retained = full_cost = 0
for i, r in enumerate(replay):
    assert len(r["trials"]) == 5

    def med(x):
        return median(f[x + "_ms"] for f in r["trials"])

    cost = r["read"] + med("total") + r["commit_ms"] + r["opening_ms"] + r["pack_ms"]
    full_cost += cost
    retained += cost if not i else med("mix") + med("rounds") + r["opening_ms"] + r["pack_ms"]
    print(
        f"public g r={i} read={r['read']:.3f} transfer={med('transfer'):.3f} int8={med('int8'):.3f} "
        f"mix={med('mix'):.3f} rounds={med('rounds'):.3f} bridge={med('total'):.3f} commit={r['commit_ms']:.3f} "
        f"open={r['opening_ms']:.3f} pack={r['pack_ms']:.4f} with_read={cost:.3f}"
    )
print(
    f"two full subtotals={full_cost:.3f} retained scenario={retained:.3f} no-copy={reference[0]:.3f} streamed={reference[1]:.3f}"
)
sizes = fields(
    next(l for l in (p / "sampled-published.log").read_text().splitlines() if l.startswith("published bytes"))
)
assert sizes["entire"] == sum(sizes[k] for k in ["through_first", "binding", "shared", "own"])
print(
    "Illustrative B=24 packet with first chain held fixed. Additional framing and changed first proofs excluded."
)
for aux in (0, 199 * (1024 + 19 * 32)):
    proposed = sizes["through_first"] + 244832 + 45984 + 145610 + aux
    print(f"attachment={aux} bytes={int(proposed)} fraction_saved={1 - proposed / sizes['entire']:.5f}")
