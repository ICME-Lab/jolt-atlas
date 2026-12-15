"""Recheck the device packets and summarize complete single-level schedules."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import struct
import sys

root = Path(sys.argv[1])
mix = {(22,4):1, (23,4):1, (24,4):1, (27,2):6, (27,4):1, (28,1):1}
timed = {(13,1), (16,1), *mix}
modes = ("two","three","separate","eager")


def read(name):
    with (root/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def write(name,rows):
    with (root/(name+".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def key(r):
    return int(r["depth"]),int(r["shifts"])


def canonical(b):
    return all(x < (1<<64)-59 for x, in struct.iter_unpack("<Q",b))


config=json.loads((root/"cases.json").read_text())
checks, tests = read("checks"),read("verification")
assert len(config["cases"])==14 and len(bytes.fromhex(config["prefix"]))>0
assert Counter(key(r) for r in checks[8:])==Counter(mix.keys())
salts={}
for i,(header,row,test) in enumerate(zip(config["cases"],checks,tests,strict=True)):
    n,g,s=struct.unpack_from("<QQQ",bytes.fromhex(header))
    for r in row,test:
        assert (n,g)==key(r) and s==int(r["salt"]) and int(r["draws"])==n
        assert 16*(2*n-1)==int(r["proof_B"])
    p,r=bytes.fromhex(row["proof"]),bytes.fromhex(row["receipt"])
    assert len(p)==16*(2*n-1) and len(r)==16*(n+1) and canonical(p+r)
    swapped=int(p[-32:-16]!=p[-16:])
    assert int(test["rejected"])==2*(2*n-1)+4+swapped+(s>1)
    if i in (0,7) or i>=8:
        salts[n,g]=s
assert set(salts)==timed
print("checked",len(checks),*[sum(int(t[k]) for t in tests)
                                for k in ("rejected","ordered_reads","external_header")])

data=defaultdict(dict)
orders=Counter()
for r in read("samples"):
    q=key(r)
    assert q in timed and int(r["salt"])==salts[q]
    b,o,m=int(r["block"]),int(r["order"])-1,r["variant"]
    assert 1<=b<=12 and 0<=o<4 and m==modes[(b-1+(0,1,3,2)[o])%4]
    assert b not in data[q,m] and min(float(r[k]) for k in ("device_us","wall_us"))>0
    orders[q,o,m]+=1
    data[q,m][b]=r
assert len(orders)==128 and set(orders.values())=={3}
rows=[]
totals=[]
for m in modes:
    for n,g in sorted(timed):
        q=n,g
        s=data[q,m]
        assert set(s)==set(range(1,13))
        def col(k,method=m):
            return [float(data[q,method][b][k]) for b in range(1,13)]
        def med(k):
            return round(median(col(k)),4)
        us=col("device_us")
        r=[x/y for x,y in zip(us,col("device_us","three"),strict=True)]
        cutoff=1 if m=="separate" else 8
        tail=max(n-1-cutoff-4,0)+1
        launches=(9 if m=="two" else 6)+2*tail+1
        assert set(col("launches"))=={launches} and len(set(col("capture_us")))==1
        # One word scan for the grid, one to predict round four and one to
        # feed the first wide fold. The two-round grid also scans for round three.
        N=1<<n
        raw=N*(8 if m=="two" else 6)
        # Each produced pair array is written and read once including the
        # array consumed by the last thread block. No host transfers here.
        traffic=2*sum(N>>j for j in range(tail))
        rows.append(dict(variant=m,depth=n,shifts=g,calls=mix.get(q,0),draws=n,
                    proof_B=16*(2*n-1),device_us=med("device_us"),wall_us=med("wall_us"),
                    min_us=min(us),max_us=max(us),paired_vs_three=round(median(r),6),
                    faster_blocks=sum(x<1 for x in r),capture_us=med("capture_us"),
                    graph_nodes_or_calls=launches,raw_B=raw,table_B=traffic,
                    resident_word_B=2*N,pair_buffers_B=N+N//2,
                    scratch_partial_B=31*16*(N//8192)))
    def total(key):
        return sum(r[key]*r["calls"] for r in rows if r["variant"]==m)
    totals.append(dict(variant=m,**{k:round(total(k),4) for k in
        ("device_us","wall_us","draws","proof_B","graph_nodes_or_calls","raw_B","table_B")}))
    print(m,*list(totals[-1].values())[1:])
write("medians",rows)
write("mix",totals)
