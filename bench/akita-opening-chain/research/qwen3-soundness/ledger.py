"""Reconcile the device verifier's exact draw boundaries and evaluate conditional budgets."""
from collections import Counter, defaultdict
import csv
from fractions import Fraction as F
import gzip
import hashlib
import math
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError("enable assertions")
dst = Path(sys.argv[1])
if len(sys.argv) == 3:
    raw = Path(sys.argv[2]).read_bytes()
    (dst / 'draws.csv.gz').write_bytes(gzip.compress(raw, mtime=0))
else:
    raw = gzip.decompress((dst / 'draws.csv.gz').read_bytes())

def rows(name):
    return list(csv.DictReader((dst / (name+'.csv')).read_text().splitlines()))

def save(name, records):
    with (dst / (name+'.csv')).open('w') as fh:
        w = csv.DictWriter(fh, records[0], lineterminator='\n')
        w.writeheader()
        w.writerows(records)

def key(r):
    return r['control'],r['case']

p = 2**64 - 59
q = p*p

def bits(e):
    return round(-math.log2(e), 8)

def height(n):
    return (n-1).bit_length()

def trees(t):
    b = max(4,height(t))
    n = 1 << b
    words = 4*57+2*112+5*84+149
    def pieces(length, stride, limit):
        step = (1 << limit)//stride
        return [height(min(length-i,step)*stride) for i in range(0,length,step)]
    r = pieces(words,1024*n,27)
    f = []
    for count,sz in [(84,n*1024),(448,n*n//2),(448,n//2)]:
        f += pieces(count,sz,26)
    assert sum(2**d for d in r) == 2**(20+b)
    return r,f

def schedule(t, targets, lead):
    assert 1 <= targets <= t <= 1024
    b = max(4,height(t))
    v = 10+b
    ranges, fractions = trees(t)
    # The first seal covers all prefix bytes, including the magic string.
    out = []
    pending = lead
    pos = 0
    def draw(phase, src, count=1, fields=0):
        nonlocal pending,pos
        pending += fields*16
        pos += pending
        out.append((phase,(pos,pending,count,src)))
        pending = 0
    def batch(phase, rounds, deg, low=0):
        for j in range(rounds):
            draw(phase, 'batch.rs:84' if j < low else 'batch.rs:49',fields=deg)
    def layer(phase, depth, width):
        nonlocal pending
        for _ in range(depth):
            draw(phase,'gkr.rs:125',fields=3)
        pending += 2*width*16
    draw('prescribed','linear.rs:79',57*t)
    draw('prescribed','linear.rs:97',10)
    draw('prescribed','linear.rs:98',targets)
    for _ in range(2):
        draw('range poles','ranges.rs:276')
    for d in ranges:
        draw('range','gkr.rs:211',fields=2)
        for j in range(1,d+1):
            layer('range',j,1)
            draw('range','gkr.rs:177')
    for _ in ranges:
        draw('range terminals','ranges.rs:316')
    draw('scores','vocab.rs:240',2**18)
    for _ in range(height(targets)):
        draw('scores','vocab.rs:278',fields=2)
    draw('scores','vocab.rs:283')
    for line,count in [(36,b),(39,10),(41,57),(42,896*t)]:
        draw('update',f'joint.rs:{line}',count)
    draw('update','joint.rs:490',fields=4)
    pending += 256+16
    for line in (237,238,239):
        draw('lookup poles',f'gkr.rs:{line}')
    for d in fractions:
        pending += 2*16
        for j in range(d):
            draw('fraction','gkr.rs:172')
            layer('fraction',j,2)
            draw('fraction','gkr.rs:177')
        draw('fraction','gkr.rs:275')
        layer('fraction',d,1)
    draw('dictionary','dictionary.rs:187')
    batch('dictionary',18,2)
    pending += 16*25*(2+8)
    for _ in fractions:
        for line in (343,344):
            draw('fraction terminals',f'joint.rs:{line}')
    draw('fraction terminals','joint.rs:525')
    draw('moments','moments.rs:166',114*t,1)
    draw('moments','moments.rs:167',672*t)
    batch('moments',v,2,max(0,v+8-25))
    draw('moments','moments.rs:186',394,394)
    pending += 16
    batch('row',10,3)
    draw('row','matrix.rs:258',2*783,3*783)
    batch('column',10,3)
    draw('column','matrix.rs:314',867,3*867+737)
    batch('trace',v,2,max(0,v+9-25))
    draw('high','device.rs:117',27,2*451)
    draw('session','device.rs:118',6)
    return out

def dimension(b):
    return [26,19+b,30]

def app(t, targets):
    b = max(4,height(t))
    n = 2**b
    v = b+10
    r,f = trees(t)
    rc = [3*d*(d+1)//2+d+1 for d in r]
    fc = [3*d*(d+1)//2+2*d+1 for d in f]
    nr = n*2**20
    nd = 84*1024*t+448*t*(t+1)//2+25*2**18
    # The error unit is 1/q. Two-pole terms here are conditional joint events.
    rp = F((nr-1)**2,q)
    fp = F((nd-1)**2,q)
    assert rp < 1 and fp < 1
    costs = dict(prescribed=1+11, range_pair=rp, range_tree=sum(rc), range_affine=1,
                 exact=1+2*height(targets)+1, joint=b+11, outer=4, fraction_pair=fp,
                 pole_mix=1, fraction_tree=sum(fc), dictionary=1+2*18, discharge=1,
                 moments=1+2*v+1, matrix=2*(3*10+1), trace=2*v, high=8+9+10)
    # If all three low evaluation lists are already fixed, select one unequal list.
    all_tests = sum(costs.values())
    selected = all_tests - sum(rc) + max(rc) - sum(fc) + max(fc) - 27 + 10
    assert rp + fp < 1
    return dict(b=b,n=n,depths=r,pieces=f,words=nr,support_cap=nd,range_max=max(rc),
                fraction_max=max(fc),all_units=math.ceil(all_tests),selected_units=math.ceil(selected),
                all_bits=bits(all_tests/q),selected_bits=bits(selected/q),**{k:str(x) for k,x in costs.items()})

calls = defaultdict(list)
for r in csv.DictReader(raw.decode().splitlines()):
    calls[key(r)].append((int(r['offset']),int(r['incoming']),int(r['count']),r['source']))
frames = defaultdict(list)
for r in rows('frames'):
    assert int(r['index']) == len(frames[key(r)])
    frames[key(r)].append((int(r['variables']),int(r['bytes'])))
tests = rows('replays')
assert len(tests)==len(calls)==len(frames)==20
checks = []
phases = []
for test in tests:
    k = key(test)
    t,a = int(test['live']),int(test['targets'])
    b = max(4,height(t))
    lead = calls[k][0][0]
    spec = schedule(t,a,lead)
    assert len(spec)==len(calls[k]),(k,len(spec),len(calls[k]))
    group = defaultdict(Counter)
    for i,((phase,expected),seen) in enumerate(zip(spec,calls[k],strict=True)):
        assert expected==seen,(k,i,phase,expected,seen)
        pos,inc,cnt,src = seen
        group[phase].update(dict(draws=1, incoming=inc, fields=cnt,
                                 bulk=(cnt+7)//8 if cnt>6 else 0))
    assert [d for d,_ in frames[k]] == dimension(b)
    frame_bytes = sum(n+4 for _,n in frames[k])
    assert pos+frame_bytes==int(test['bytes'])
    total = sum(group.values(),Counter())
    for name,data in group.items():
        phases.append(dict(control=k[0],case=k[1],phase=name,**data))
    checks.append(dict(**test,lead=lead,app_fields=(pos-lead-256)//16,framed=frame_bytes,
                       draws=total['draws'],elements=total['fields'],bulk=total['bulk']))
save('reconciled',checks)
save('phases',phases)
caps = [app(2**b,2**b) for b in range(4,11)]
save('application',caps)

# Native plans. Response searches and group decoders belong to the fold they support.
native = defaultdict(list)
for r in rows('native'):
    k = r['kind']
    d,g,a,m,c = [int(r[s]) for s in ('loss','grind','nonce','multiplicity','challenge_bits')]
    assert k in ('FoldResponse','FoldChallengeWork','FoldChallengeGroup','ProofOfWork')
    if k in ('FoldResponse','FoldChallengeGroup'):
        assert d==g==c==0 and a==(12 if k=='FoldResponse' else 0)
        continue
    assert (k=='FoldChallengeWork')==(c>0) and d>0 and m==1
    denom = 2**c if c else q
    assert (g==0 or denom*2**(g-1)<d*2**128) and d*2**128<=denom*2**g
    assert a == (g+7 if g else 0)
    native[int(r['vars'])].append((k,F(d,denom),g))

def plan(ds):
    prices = [j for d in ds for j in native[d]]
    losses = [u for _,u,_ in prices]
    work = [2**g for _,_,g in prices]
    gated = [e/w for e,w in zip(losses,work)]
    return dict(vars='+'.join(map(str,ds)),sites=len(prices),
                folds=sum(k=='FoldChallengeWork' for k,_,_ in prices),
                mean_trials=sum(work),ungated_units=math.ceil(q*sum(losses)),
                gated_units=math.ceil(q*sum(gated)),ungated_bits=bits(sum(losses)),
                gated_bits=bits(sum(gated)),local_bits=bits(max(gated)))

profiles = [plan([i]) for i in range(23,31)]
profiles.extend(plan(dimension(b)) for b in range(4,11))
save('openings',profiles)
print('SHA-256',hashlib.sha256(raw).hexdigest())
print('reconciled',len(tests),'packets',sum(len(r) for r in calls.values()),'draws')
print(checks[0])
print(caps[-1])
print(profiles[-1])
