"""Reconstruct the shape mix and distinguish estimates from device samples."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
from statistics import median
import sys

root = Path(sys.argv[1])
mix = {(22,4):1, (23,4):1, (24,4):1, (27,2):6, (27,4):1, (28,1):1}
modes = ["keep","fast","joint","replay","four","short","fused","twice"]
names = ("grid_us","third_us","restore_us","fourth_us","finish_us","total_us")


def read(name):
    with (root/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def write(name,rows):
    with (root/(name+".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def key(r):
    return (int(r["depth"]),int(r["shifts"]))


checks = read("checks")
assert len(checks)==14 and Counter(key(r) for r in checks[8:])==Counter(mix.keys())
for r,h in zip(checks[:8],read("host"),strict=True):
    assert key(r)==key(h) and r["salt"]==h["salt"] and r["fourth_fields"]==h["final_fields"] and r["sha256"]==h["sha256"]
    assert r["oracle"]=="literal"
data = defaultdict(dict)
orders = Counter()
for row in read("samples"):
    q, k, m = key(row), int(row["block"]), row["variant"]
    assert q in mix and 1<=k<=16 and m in modes and k not in data[q,m]
    order = int(row["order"])-1
    assert 0<=order<8 and m==modes[(k-1+(0,1,7,2,6,3,5,4)[order])%8]
    assert row["kernels"]==str([8,8,7,7,6,6,5,5][modes.index(m)])
    orders[q,order,m]+=1
    data[q,m][k]=dict((name,float(row[name])) for name in names)
assert len(orders)==384 and set(orders.values())=={2}
stats, total = [], []
for m in modes:
    for q,c in mix.items():
        n,g = q
        s = data[q,m]
        assert set(s)==set(range(1,17))
        def col(x,key="total_us"):
            return [x[k][key] for k in range(1,17)]
        ratios = [v/w for v,w in zip(col(s),col(data[q,"keep"]),strict=True)]
        two = m in modes[:4]
        N = 1<<n
        in_B = (6 if m in ("replay","twice") else 4)*N
        size2 = 4*N if m in ("keep","fast","joint") else 0
        size3 = 0 if m=="twice" else 2*N
        scans = 2*N if m in ("keep","fast","four","short") else 0
        intermediate_B = 2*(size2+size3)+scans
        output_B = N
        part_B = (N//8192)*(13 if two else 33)*16*2
        med = {k:round(median(col(s,k)),4) for k in names}
        stats.append(dict(variant=m,depth=n,shifts=g,calls=c,**med,
            min_us=min(col(s)),max_us=max(col(s)),paired_vs_keep=round(median(ratios),6),
            faster_blocks=sum(r<1 for r in ratios),source_B=in_B,stored_B=intermediate_B,
            final_B=output_B,partial_B=part_B,extra_table_B=size2+size3))
    rows = [r for r in stats if r["variant"]==m]
    def weighted(key):
        return sum(r[key]*r["calls"] for r in rows)
    total.append(dict(variant=m,**{k:round(weighted(k),4) for k in names},
                      source_B=weighted("source_B"),stored_B=weighted("stored_B"),
                      final_B=weighted("final_B"),partial_B=weighted("partial_B"),
                      peak_extra_table_B=max(r["extra_table_B"] for r in rows)))
for r,m in zip(total,[19,19,17,11,11,11,9,7],strict=True):
    assert r["source_B"]+r["stored_B"]+r["final_B"]==m*1237319680
write("medians",stats)
write("mix",total)
for r in total:
    print(r["variant"],*[r[k] for k in names],r["peak_extra_table_B"])
