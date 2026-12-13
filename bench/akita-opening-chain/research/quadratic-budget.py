"""Arithmetic bounds for the public layout. No benchmark or prover."""
import csv
from pathlib import Path
from math import log2, ceil
from fractions import Fraction
from collections import Counter
base = Path(__file__).resolve().parents[1] / 'results'
q = (2**64 - 59)**2
def read(name):
    with (base / ('flashprove-' + name + '.csv')).open() as f:
        return list(csv.DictReader(f))
def bits(x):
    return (x-1).bit_length()
def draws(n):
    return sum(2**min(4, n-i) for i in range(0,n,4))
def work(d,t):
    return max(0, ((d*2**t-1)//q).bit_length())
def bound(r):
    return round(-log2(r),4)
segments, arrays = read('segments'), read('arrays')
print('integer d allowed for d/q',[(t,q//(1<<t)) for t in [120,124,125,128]])
hist, total, attempts = Counter(),0,Counter()
for s in segments:
    a = [x for x in arrays if x['reader']==s['reader']]
    z = next(x for x in a if x['array']=='ZZ')
    m = [x for x in a if x['array'] not in ('U3','ZZ','BZ')]
    h = max(bits(int(x['rows'])) for x in m)
    tau, mz = int(z['rows']), int(z['cols'])//2
    v = 1+max(10,bits(tau)+bits(mz))
    assert tau == 128 and tau*(int(s['NX'])+sum(2**bits(int(x['rows'])) for x in m))==int(s['Q'])
    degree = 1+ceil(h/4)+ceil(bits(tau)/4)
    hist[s['kind'],mz,v,h,degree,draws(h)+draws(bits(tau)),work(2**v-1,120),work(2**v-1,124)] += 1
    total+=int(s['U3_length'])
    for t in (120,124):
        attempts[t]+=2**work(2**v-1,t)
print('kind mz v h TIE_degree shared_draws work120 work124 : count')
for k,n in hist.items(): print(*k,':',n)
print('digit lookup only, expected ideal nonce trials',dict(attempts))
print('U3 words in extension',total,'cubic-to-quadratic saving MiB',total*8/2**20)
print('Q-only degree scale G0 bits',bound(Fraction(int(segments[0]['Q']),q)))
print('digit comparison v27 bits',bound(Fraction(2**27-1,q)))
print('v27 product levels, degree-two round sum',sum(2*i for i in range(27)))
print('two independent digit pairs v27 bits',bound(Fraction(2**27-1+2**11,q)**2))
print('TIE degree 7 bits',bound(Fraction(7,q)))
print('all 25 TIE at 7 plus 24 carry and 56 Direct, units',25*7+24+56,'bits',bound(Fraction(25*7+24+56,q)))
print('two independent pairs general v<=31 dL<=31, bits at least',bound(Fraction(2**32,q)**2))
