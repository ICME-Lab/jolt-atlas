"""Price hypothetical classical ideal owners. Never manufacture a native extraction bound."""
import csv
from collections import defaultdict
from fractions import Fraction as F
from math import comb
from ledger import app, bits, dst, height, native, q, save, schedule

def prices(t, a, vectors):
    # Partition at every nonempty absorbed message. A zero-length message
    # continues a group, even if the reader makes separate XOF requests.
    b = max(4,height(t))
    costs = app(t,a)
    groups = []
    seen = defaultdict(int)
    raw = 0
    for phase,(_,inc,cnt,src) in schedule(t,a,1):
        if inc:
            groups.append([src,0,0,0])
        if vectors:
            cnt = {'linear.rs:97':1024,'joint.rs:36':1<<b,'joint.rs:39':1024}.get(src,cnt)
        bulk = (cnt+7)//8 if cnt>6 else 0
        raw += bulk+1
        groups[-1][2] += 1
        groups[-1][3] += bulk
        seen[src] += 1
        if src in ('batch.rs:49','batch.rs:84'):
            charge = 3 if phase in ('row','column') else 2
        elif src in ('gkr.rs:125','gkr.rs:177','gkr.rs:172','gkr.rs:211','gkr.rs:275'):
            charge = 3 if src=='gkr.rs:125' else 1
        elif seen[src] > 1 and src not in ('vocab.rs:278',):
            assert src in ('ranges.rs:276','ranges.rs:316','joint.rs:343','joint.rs:344')
            charge = 0
        else:
            charge = {
                'linear.rs:79':1,'linear.rs:97':2 if vectors else 11,'linear.rs:98':0,
                'ranges.rs:276':F(costs['range_pair']),'ranges.rs:316':1,
                'vocab.rs:240':1,'vocab.rs:278':2,'vocab.rs:283':1,
                'joint.rs:36':3 if vectors else b+11,'joint.rs:39':0,'joint.rs:41':0,'joint.rs:42':0,
                'joint.rs:490':4,'gkr.rs:237':F(costs['fraction_pair'])+1,
                'gkr.rs:238':0,'gkr.rs:239':0,'dictionary.rs:187':1,
                'joint.rs:343':1,'joint.rs:344':0,'joint.rs:525':0,
                'moments.rs:166':1,'moments.rs:167':0,'moments.rs:186':1,
                'matrix.rs:258':1,'matrix.rs:314':1,'device.rs:117':10,'device.rs:118':0,
            }[src]
        groups[-1][1] += charge
    total = sum(g[1] for g in groups)
    assert total == int(costs['all_units'])-1 + F(costs['range_pair']) + F(costs['fraction_pair']) \
                    - 17 - (9+b+8 if vectors else 0)
    assert all(g[1]>0 for g in groups)
    return groups,raw

profiles = []
runs = []
for b in range(4,11):
    for k in range(0,b+1):
        t,a = 2**b,2**k
        for vectors in (False,True):
            groups,raw = prices(t,a,vectors)
            peak = max(g[1] for g in groups)
            kind = 'independent' if vectors else 'equality'
            assert peak == (10 if vectors else max(12,b+(15 if k==0 else 14)))
            profiles.append(dict(sources=t,targets=a,projection=kind,owners=len(groups),
                                 shake=raw,peak=peak,
                                 first_max=next(g[0] for g in groups if g[1]==peak),
                                 peak_bits=bits(F(peak,q)),sum_bits=bits(sum(g[1] for g in groups)/q)))
            if b==10 and k==10:
                stats = defaultdict(int)
                for group in groups:
                    stats[tuple(group)] += 1
                for (src,cost,width,bulk),count in stats.items():
                    runs.append(dict(projection=kind,first=src,calls=width,bulk=bulk,
                                     per_owner=str(cost),occurrences=count))
assert len(profiles)==112
save('owner-prices',profiles)
save('owner-classes',runs)

out = []
# A hypothetical residual budget, charged only once. It is a condition
# to meet and is never inferred from the presence of 256-bit digests.
for e in (0,16,20,23,24,25,26,27,28,32,40,48,52,56,60,62,63,64,65,66,72,80,96,100,104,108,112,116,120):
    n = 2**e+2**20
    for d in (10,24,25):
        charge = F(d,q)
        common = F(20*n*n,q*q)
        single = n*charge
        paired = comb(n,2)*charge**2
        weak = F(n,2**128)
        out.append(dict(log_queries=e,completion_cap=2**20,price=d,
            single=bits(single+common),pairs_only=bits(paired),pair_plus_shared=bits(paired+common),
            pair_if_native_once=bits(paired+common+weak),
            shared_allowance=bits(common),conjunction_meets_120=(paired+common)*2**120<=1))
save('query-scenarios',out)
for r in out:
    if r['log_queries'] in (24,64) and r['price']!=25:
        print(r)
folds = []
for n,entries in sorted(native.items()):
    loss = [u for k,u,g in entries if k=='FoldChallengeWork']
    weights = [int(x['loss']) for x in csv.DictReader((dst/'native.csv').read_text().splitlines())
               if int(x['vars'])==n and x['kind']=='FoldChallengeWork']
    assert len(loss)==len(weights)
    count = 1
    for w in weights:
        count *= (w+1)
    folds.append(dict(variables=n,weights=weights,fold_product=count,log2=-bits(count)))
save('fold-products',folds)
