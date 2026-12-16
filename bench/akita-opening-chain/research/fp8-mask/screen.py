"""I0402. Exact integer support and probability bounds. No checkpoint data."""
from fractions import Fraction as Q
from itertools import product
from math import expm1, log, prod
from pathlib import Path
import csv
import numpy as np

output = Path(__file__).resolve().parents[2] / "results/fp8-mask"
output.mkdir(parents=True, exist_ok=True)
P = 2**64 - 59
q = P * P
m = 128
radix = 32
# A single base component of a uniform nonzero extension word. The
# balanced digit interval has 2^64 integers. Discard its last 59.
shift = 16 * sum(radix**i for i in range(12)) + 8 * radix**12
tv = Q(59, 2**64) + Q(1, q)
ratio = (Q(2**64, P) * Q(q, q - 1)) ** m
exclude = Q(q - 1, q - 2)**7

def write(name, fields, rows):
    with (output / name).open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(fields.split())
        w.writerows(rows)

def upward(v, digits):
    a = 10**digits
    return -((-v.numerator * a) // v.denominator)

def digits(z):
    out = []
    for _ in range(4):
        d = (z+15) % 32 - 15
        out.append(d)
        z = (z-d) // 32
    assert z == 0
    return tuple(out)

ws = []
for e, f in product(range(16), range(8)):
    if (e, f) == (15, 7):
        continue
    z = f if e == 0 else (8 + f) << (e - 1)
    d = digits(z)
    assert sum(v*32**i for i, v in enumerate(d)) == z
    ws.append((e, f, z, *d, sum(map(abs, d)), (z+4)//8, (z+4)%8-4))
assert len(ws) == len({w[2] for w in ws}) == 127
assert max(w[7] for w in ws) == 23
write("alphabet.csv", "e mantissa magnitude d0 d1 d2 d3 mass quotient8 remainder8", ws)

# For degree h, M is the support function of the 253 signed integers
# evaluated on the up to four active digits in descending degree order.
cache = {}
laws = []
for h in range(16):
    widths = tuple(32 if 0 <= h-i < 12 else 16 if h-i == 12 else 1 for i in range(4))
    if widths not in cache:
        v = np.ogrid[tuple(slice(-(b//2), (b+1)//2) for b in widths)]
        peak = np.zeros(widths, dtype=np.int16)
        for w in ws:
            score = sum(d*x for d, x in zip(w[3:7], v) if d)
            np.maximum(peak, np.abs(score), out=peak)
        count = np.bincount(peak.ravel()).tolist()
        assert sum(count) == prod(widths) and len(count)-1 <= 368
        cache[widths] = count
    laws.append(cache[widths])
write("support.csv", "degree envelope multiplicity", ((h,i,c) for h,law in enumerate(laws)
      for i,c in enumerate(law) if c))

def chernoff(law, t, n):
    # Floating logarithms select a rational r=1+1/b only. All reported
    # tail upper bounds use integer powers and upward rounding.
    def cost(b):
        s = log(1+1/b)
        return n*log(sum(c*expm1(i*s) for i,c in enumerate(law))/sum(law)+1)-s*t
    b = min(range(8, 401), key=cost)
    k = len(law)-1
    num = sum(c*(b+1)**i * b**(k-i) for i,c in enumerate(law))
    den = sum(law)*b**k
    # An exact ceiling at 30 decimals before multiplying by ratio.
    a = num**n * b**t
    d = den**n * (b+1)**t
    return b, Q((a*10**30 + d-1)//d, 10**30)

data, pair, iid = [], Q(0), Q(0)
for h, law in enumerate(laws):
    mu = Q(sum(i*c for i,c in enumerate(law)), sum(law))
    var = Q(sum(i*i*c for i,c in enumerate(law)), sum(law)) - mu*mu
    hi = len(law)-1
    avg = mu + hi*tv
    v = var + hi**2*tv
    gap = 32768 - m*avg
    assert gap > 0
    if hi*m < 32768:
        cant, b, mgf = Q(0), 0, Q(0)
    else:
        cant = m*v/(m*v + gap*gap)
        b, tail = chernoff(law, 32768, m)
        mgf = tail*ratio
    pair += cant
    iid += mgf
    data.append((h, hi, sum(law), upward(avg,9), upward(v,9), upward(cant,12),
                 b, upward(mgf,24)))
write("bounds.csv", "degree max cases mean_1e9 variance_1e9 cantelli_1e12 r_den iid_1e24", data)
union = 2*pair*exclude
independent = 2*iid
summary = [
    ("translation",shift),("max_mass",max(w[7] for w in ws)),
    ("above_15",sum(w[7] > 15 for w in ws)),
    ("nonzero_low_tail",sum(w[9] != 0 for w in ws)),
    ("union_pairwise_two_components_1e12",upward(union,12)),
    ("union_iid_two_components_1e24",upward(independent,24))]
write("summary.csv", "quantity value", summary)
for key,v in summary:
    print(key,v)
