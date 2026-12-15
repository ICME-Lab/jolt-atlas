"""Reconstruct the shape mix and distinguish estimates from device samples."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
from statistics import median
import sys

root = Path(sys.argv[1])
mix = {(22,4):1, (23,4):1, (24,4):1, (27,2):6, (27,4):1, (28,1):1}
modes = ["keep","replay","four","warp"]
names = ("grid_us","third_us","restore_us","total_us")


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
    assert key(r)==key(h) and r["salt"]==h["salt"] and r["checked_fields"]==h["restored"]
    assert r["oracle"]=="literal"
data = defaultdict(dict)
orders = Counter()
for row in read("samples"):
    q, k, m = key(row), int(row["block"]), row["variant"]
    assert q in mix and 1<=k<=8 and m in modes and k not in data[q,m]
    order = int(row["order"])-1
    assert 0<=order<4 and m==modes[(k-1+(0,1,3,2)[order])%4]
    assert row["kernels"]==("5" if m in modes[:2] else "3")
    orders[q,order,m]+=1
    data[q,m][k]=dict((name,float(row[name])) for name in names)
assert len(orders)==96 and set(orders.values())=={2}
stats, total = [], []
for m in modes:
    for q,c in mix.items():
        n,g = q
        s = data[q,m]
        assert set(s)==set(range(1,9))
        def col(x,key="total_us"):
            return [x[k][key] for k in range(1,9)]
        ratios = [v/w for v,w in zip(col(s),col(data[q,"keep"]),strict=True)]
        two = m in modes[:2]
        # Count a source word once per logical scan. Separately count
        # duplicated lane loads, equalities and the scratch used by reductions.
        N = 1<<n
        in_B = (6 if two else 4)*N
        intermediate_B = (8 if m=="keep" else 0)*N
        output_B = 2*N
        part_B = (N//8192)*(11 if two else 31)*16*2
        med = {k:round(median(col(s,k)),4) for k in names}
        stats.append(dict(variant=m,depth=n,shifts=g,calls=c,**med,
            min_us=min(col(s)),max_us=max(col(s)),paired_vs_keep=round(median(ratios),6),
            faster_blocks=sum(r<1 for r in ratios),source_B=in_B,stored_B=intermediate_B,
            final_B=output_B,partial_B=part_B,extra_table_B=intermediate_B//2))
    rows = [r for r in stats if r["variant"]==m]
    def weighted(key):
        return sum(r[key]*r["calls"] for r in rows)
    total.append(dict(variant=m,**{k:round(weighted(k),4) for k in names},
                      source_B=weighted("source_B"),stored_B=weighted("stored_B"),
                      final_B=weighted("final_B"),partial_B=weighted("partial_B"),
                      peak_extra_table_B=max(r["extra_table_B"] for r in rows)))
assert total[0]["stored_B"]==9898557440 and total[0]["source_B"]-total[2]["source_B"]==2474639360
write("medians",stats)
write("mix",total)
for r in total:
    print(r)
