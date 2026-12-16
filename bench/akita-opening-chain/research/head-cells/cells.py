"""I0476. One exact energy partition for all three weight scales."""
import csv
import math
from pathlib import Path

P, L, B = 2**64-59, 4294639621, 65536
start = 4295*1024**2//32
data = Path(__file__).resolve().parents[2]/"results"


def good():
    sieve = bytearray([1])*B
    primes = []
    for v in range(2,B):
        if sieve[v]:
            primes.append(v)
            sieve[v*v:B:v] = b"\x00"*len(range(v*v,B,v))
    for c in range(32771,B,8):
        q = B+(B-1)*c
        if all(q%i for i in primes):
            r = pow(2,(q-1)//4,q)
            assert q % 8 == 5 and r*r % q == q-1 and 2*q>L
            yield (q,r,c)


def upper(k,s):
    # Largest R with 2^19 R <= (2^k s/2)^2.
    return s*s >> (21-2*k)


def cells(grid):
    assert grid[-1][0] == L and upper(-9,2*L) < start and upper(10,2*L) >= P-1
    lo = start
    for k in range(-8,11):
        for j,(q,r,c) in enumerate(grid):
            u = q + (grid[j+1][0] if j+1 < len(grid) else q)
            hi = min(P-1,upper(k,u))
            if hi < lo:
                continue
            assert upper(k,L) < lo <= hi <= upper(k,2*L)
            t = q+grid[j-1][0] if j else L
            assert upper(k,t) < lo
            assert (720 << max(-k,0))**2*hi <= (q << max(k,0))**2
            yield dict(k=k,q=q,stride=c,lo=lo,hi=hi,width=hi-lo+1,
                       left_num=2*q-t,right_num=u-2*q,den=2*q)
            lo = hi+1
    assert lo == P


def save(name,rows):
    with (data/"head-cells"/(name+".csv")).open("w") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def schedule():
    plans = {}
    for row in csv.DictReader((data/"raw-head/bounds.csv").open()):
        i,h,b = map(int,[row["layer"],row["head"],row["bits"]])
        role = row["role"]
        if b>12:
            continue
        cap = int(row["gram"])
        z = cap+4295*4**b//32
        if z>=P:
            continue
        nu = next(i for i in range(11) if z <= upper(i,2*L))
        plans[i,role,h] = dict(layer=i,role=role,head=h,bits=b,energy_cap=cap,r_cap=z,nu=nu)
    assert len(plans)==672
    return list(plans.values())


if __name__ == "__main__":
    rows = list(good())
    intervals = list(cells(rows))
    plan = schedule()
    save("primes", [dict(q=q,root=r,stride=c) for q,r,c in rows])
    save("schedule", plan)
    from collections import Counter
    print(len(rows),rows[0],rows[-1],len(intervals),max(a["width"] for a in intervals),
          Counter(a["bits"] for a in plan), Counter(a["nu"] for a in plan))
    counts = []
    for k in range(-8,11):
        x = [a for a in intervals if a["k"] == k]
        n = max(a["width"] for a in x)
        row = dict(k=k,count=len(x),lo=x[0]["lo"],hi=x[-1]["hi"],width=n,
                   bits=(n-1).bit_length(),ppm=1e6*max(max(a["left_num"],a["right_num"])/a["den"] for a in x))
        counts.append(row)
    save("bands",counts)
    print(counts[0],counts[-1])
    print(max(a["ppm"] for a in counts))
