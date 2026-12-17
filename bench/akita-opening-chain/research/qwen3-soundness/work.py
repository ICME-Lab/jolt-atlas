"""Show the separate work comparison and fixed-budget residuals with exact integer tests."""
from collections import defaultdict
import hashlib, json
from fractions import Fraction as F
from math import comb
from ledger import app, bits, dimension, dst, height, native, q, rows, save

(dst/'work').mkdir(exist_ok=True)
tiny = F(1,2**153)
assert (F(5,4)**2048 / 2**1024 + F(1,4)**77) <= tiny
assert (F(5,4)**2048 / 2**1024) <= tiny/2
# Cross-check the separately instrumented check_grind boundaries.
gates = defaultdict(list)
for x in rows('native'):
    if int(x['grind']):
        gates[int(x['vars'])].append((x['kind'],int(x['grind']),int(x['nonce']),x['site']))
bindings = defaultdict(int)
checked = rows('native-channel/gates')
for gate,frame in zip(checked,rows('native-channel/duplex'),strict=True):
    assert all(gate[k]==frame[k] for k in ('case','lane','group','variables'))
    plan = gates[int(frame['variables'])]
    assert int(frame['streams'])==len(plan)==int(gate['work'])
    assert sum(g for _,g,_,_ in plan)==int(gate['bits'])
    assert sum(g>=2 for _,g,_,_ in plan)==int(gate['heavy'])
    raw = json.dumps(plan,separators=(',',':')).encode()
    assert hashlib.sha256(raw).hexdigest()==gate['order_sha256']
    bindings[frame['case'],frame['lane']] += int(gate['heavy'])
assert len(bindings)==34 and min(bindings.values())>=1100
print('typed',len(checked),sum(int(x['work']) for x in checked),sum(bindings.values()))

sizes = {(int(x['sources']),int(x['targets']),x['projection']):x
         for x in rows('native-channel/logical') if int(x['lanes'])==1}
replay = []
for x in rows('owner-prices'):
    t,a = int(x['sources']),int(x['targets'])
    v = x['projection']
    calls = sizes.pop((t,a,v))
    assert int(calls['application'])==int(x['shake'])+1026
    plan = [site for b in dimension(height(t)) for site in native[b]]
    gates = sum(g>=2 for _,_,g in plan)
    assert gates>=1100 and all(g>=1 for _,_,g in plan)
    assert len(plan)==int(calls['intervals'])<=1217
    assert all(amt/2**g <= F(1,2**128) for _,amt,g in plan)
    # Conservative even with the original high-axis union and no first-fault selection.
    table = app(t,a)
    debit = table['all_units']
    assert debit<=16593
    d = int(x['peak'])
    assert 10<=d<=25
    assert debit+len(plan) <= 2048*(d-1)
    replay.append(dict(sources=t,targets=a,projection=v,peak=d,application_cap=debit,
                       native_sites=len(plan),work_at_least_two=gates,
                       completion=debit+len(plan),credit=2048*(d-1),
                       slack=2048*(d-1)-debit-len(plan),
                       logical_calls=int(calls['separate'])))
assert not sizes and len(replay)==112
save('work/shapes',replay)
for k in ('native_sites','work_at_least_two','completion','slack','logical_calls'):
    print(k,min(x[k] for x in replay),max(x[k] for x in replay))

levels = []
for s in (100,120,121,122,123,124,125,128):
    limit = 2**s
    cap = int(q*(F(1,limit)-tiny))
    assert F(cap,q)+tiny<=F(1,limit)<F(cap+1,q)+tiny
    levels.append(dict(work_bits=s,linear_units=cap,residual_at_64=s-64,
        room_above_10=cap-10,room_above_24=cap-24,room_above_25=cap-25,
        max_native_static=(2048*cap-16593)//(2048+1217) if cap>=10 else None,
        max_native_reached=(2048*cap-16593)//(2048+2) if cap>=10 else None))
save('work/levels',levels)

# Curves are upper bounds. A crossing says only where the bound stops helping.
cases = {
    'linear100':lambda w:F(w,2**100),
    'linear120':lambda w:F(w,2**120),
    'original24':lambda w:F(24*w,q)+tiny,
    'original25':lambda w:F(25*w,q)+tiny,
    'independent10':lambda w:F(10*w,q)+tiny,
    'independent10_plus_once':lambda w:F(10*w,q)+tiny+F(w,2**128),
    'independent10_plus_245':lambda w:F(255*w,q)+tiny,
    'paired_hits_only':lambda w:F(100*comb(w,2),q*q),
}
# Keep the old fixed completion reserve only in the sensitivity cases.
def scenario(d,lanes,other):
    def p(w):
        n = w+2**20
        main = F(d*n,q) if lanes==1 else F(d*d*comb(n,2),q*q)
        return main+F(20*n*n,q*q)+(F(n,2**128) if other else 0)
    return p

for d in (10,24):
    for lanes,other in ((1,False),(2,False),(2,True)):
        name = f'illustration_{d}_{lanes}'+('_once' if other else '')
        cases[name]=scenario(d,lanes,other)
curves = []
summary = []
def crossing(p,target):
    lo,hi = 0,2**130
    assert p(lo)<target<=p(hi)
    while hi-lo>1:
        mid=(hi+lo)//2
        if p(mid)<target:lo=mid
        else:hi=mid
    assert p(hi-1)<target<=p(hi)
    return hi
for name,p in cases.items():
    # F4084 applies to the expanded formulas. In the paired-only case
    # subtracting W from W² merely moves a linear term to the other side.
    half = crossing(p,F(1,2))
    full = crossing(p,1)
    def meets(s):
        return p(1)*2**s<=1 and p(2**s)<=1
    level = max(s for s in range(130) if meets(s))
    assert not meets(level+1)
    e = bits(p(2**64))
    summary.append(dict(case=name,residual_at_64=e,point_ratio_at_64=round(64+e,8),
                        half_log2=-bits(half),one_log2=-bits(full),
                        largest_linear_integer=level,meets100=meets(100),meets120=meets(120)))
    for k in (0,1,8,16,20,24,32,40,48,56,64,72,80,88,96,100,104,108,112,116,120,122,123,124,125,126,128):
        w = 2**k
        b = min(p(w),F(1))
        curves.append(dict(case=name,log2_work=k,residual=bits(b) if b else 'inf',
                           meets100=b*2**100<=w,meets120=b*2**120<=w))
save('work/summary',summary)
save('work/curves',curves)
for row in rows('query-scenarios'):
    if row['log_queries']=='64' and row['price']=='10':
        for label,suffix in [('single','1'),('pair_plus_shared','2'),('pair_if_native_once','2_once')]:
            assert float(row[label])==bits(cases['illustration_10_'+suffix](2**64))
