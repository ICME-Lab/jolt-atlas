"""Static ledger. Run with the published FlashProve checkout as sole argument."""
from collections import Counter
from itertools import combinations
from math import ceil, log2
from pathlib import Path
import csv
import sys

out = Path(__file__).resolve().parents[1] / "results"
fp = Path(sys.argv[1])
cfg = fp / "examples/full-size/config"
def read(path, sep=","):
    with path.open() as f:
        return list(csv.DictReader(f, delimiter=sep))
def p2(n): return 1 << (n-1).bit_length()
def gib(n): return round(n/2**30, 5)
policy = dict(line.split() for line in (cfg/"policy.txt").read_text().splitlines() if len(line.split())==2)
assert [int(policy[k]) for k in "L lt ll d H G dh NE f fe V tau".split()]==[48,10,2,5120,40,8,128,128,16384,8192,202048,128]
print('1 | Published service, https://github.com/anthropics/FlashProve/blob/main/guide/performance.md')
table = {r["id"]:r for r in read(fp/"docs/figures.tsv","\t")}
for b in (1,8,24,64):
    speed=float(table[f"rate-{b}"]["value"])
    print('B',b,'tokens/s',speed,'batch seconds from reciprocal mean rate',round(b*1024/speed,3))
# A deliberately falsifiable model using reported seconds, not reciprocal rates.
obs=[(b,float(table[f"sec-per-request-{b}"]["value"]),sd) for b,sd in [(1,.500),(8,.065),(24,.077)]]
def det(r):
    (a,b,c),(d,e,f),(g,h,i)=r
    return a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g)
def solve(eq):
    r=[row for row,_ in eq]
    if not det(r): return None
    return [det([row[:k]+[rhs]+row[k+1:] for row,rhs in eq])/det(r) for k in range(3)]
rows=[([1,b,ceil(b/6)],b*t,b*s) for b,t,s in obs]
print('fit T=F+B*A+ceil(B/6)*P (negative P rejects exact fit)',[round(x,4) for x in solve([(a,v) for a,v,_ in rows])])
planes=[(a,v+m*h) for a,v,h in rows for m in (-1,1)]+[([int(i==j) for j in range(3)],0) for i in range(3)]
feasible=[]
for triple in combinations(planes,3):
    x=solve(triple)
    if x and min(x)>=-1e-8 and all(abs(sum(t*z for t,z in zip(a,x))-v)<=h+1e-8 for a,v,h in rows):
        feasible.append(x)
for name,values in [('fixed',[x[0] for x in feasible]),('64 extrapolation',[x[0]+64*x[1]+11*x[2] for x in feasible])]:
    print('sensitivity within +/-1 reported SD (not CI)',name,round(min(values),4),round(max(values),4))
for b,t,_ in obs:
    print('B',b,'net seconds to save per batch at 1.05x/1.1x/1.25x/2x',*[round(b*t*(1-1/f),3) for f in [1.05,1.1,1.25,2]])

print('2 | Full-size request')
a=read(out/'flashprove-arrays.csv')
owned=[x for x in a if x['owner']==x['reader']]
def size(x): return int(x['rows'])*int(x['cols'])
by=Counter()
for x in owned:
    key=x['array']
    by[key if key in ('U3','BZ','ZZ') else 'M']+=size(x)
print('owned arrays',len(owned),'counts',dict(by))
af0=next(x for x in owned if x["array"]=="af0")
print('af0 first G packed cells, logical base GiB, read taps, U3 entries',size(af0),gib(size(af0)*8),af0['reads'],af0['U3_entries'])
print('af and as fraction of M',round(sum(size(x) for x in owned if x['array'].startswith(('af','as')))/by['M'],5))
slots=Counter()
life=Counter()
for line in (cfg/'layout.txt').read_text().splitlines():
    v=line.split()
    if v and v[0]!='#' and len(v)==6:
        slots[v[3]]+=int(v[4])
        life[int(v[5])]+=int(v[4])
assert len(owned)==227 and slots=={'B':144,'N':2421,'W':25}
rows=slots['B']+slots['N']+slots['W']*3
words=sum(by.values())+2*by['U3']
print('rows by type',dict(slots),'by life',dict(life),'base equivalents',rows,'live GiB',gib(words*8))
print('link main first send capacity words',rows*2**22,'capacity GiB',gib(8*rows*2**22),'code symbols equivalent',rows*2**23)
print('first encode base-equivalent butterfly model',rows*2**22*23,'leaf G equivalents',rows*2**22*12)
print('transit main row repeats',sum(k*v for k,v in life.items()),'capacity GiB at F/E',*[gib(sum(k*v for k,v in life.items())*2**22*8*d) for d in (1,3)])
ordinary=12*2**30+12*2**29+2**31
digit=13*2**27+12*2**26
levels=sum(k*v*(v-1)//2 for v,k in [(30,12),(29,12),(31,1),(27,13),(26,12)])
print('key leaves ordinary/digit',ordinary,digit,'plain product internal nodes',ordinary+digit-50,'key tree equality coordinates',levels)
print('digit and ordinary E3 leaf logical GiB (if materialized)',gib((ordinary+digit)*24))
print('M reads incl borrowed',sum(int(x['read_packed_cells']) for x in read(out/'flashprove-segments.csv')))
print('QKV removed panel share',65536/6537738,'routed selector panels',6291456)
print('Direct unpadded native E2 words',words-by['U3'],'M only d=4, two auxiliary primes, D=2048 transforms',44*by['M'])
print('Full request 2^29 tables, ideal occupancy lower count',ceil((words-by['U3'])/2**29))

print('3 | Shared weights')
# 11.5 unit layout. Handle the three class-A cases explicitly below.
def unit(digits,*extents):
    free=18
    rows=1
    for g in extents:
        k=min(free,(g & -g).bit_length()-1)
        rows*=g>>k
        free-=k
    return (digits,rows)
units=[]
for layer in range(48):
    # Query-key takes 13 column bits before kk. Embedding/head consume V bits first.
    units += [(2,5120//32), unit(2,5120,1024),unit(2,5120,5120)]
    if layer%2:
        units += [unit(2,5120,8192)]*2+[unit(2,5120,128,8192)]*2
        units += [unit(2,8192,5120),unit(2,8192,128,5120),unit(2,5120,128)]
    else:
        units += [unit(2,5120,16384)]*2+[unit(2,16384,5120)]
units += [(4,5120),(2,5120)]
m=sum(r for _,r in units)
raw=sum(d*r for d,r in units)
m0=ceil(raw/2048)*2048
assert (len(units),raw,m0,m)==(386,3076080,3076096,1532920)
assert [d*r for d,r in units[:3]]==[320,40,200] and raw-6*5120==3045360
C=2**18
print('digit rows live, padded, recomposed',raw,m0,m,'digit positions',m0*C,'recomposed positions',m*C)
print('HfFold u live E3 payload GB',m0*128*24/1e9,'HfColumns logical signed byte MACs 64x8',m0*C*64*8)
print('old code TB, not materialized every batch',2048*2**32*8/1e12,'2^29-table ideal weight count',ceil(m0*C/2**29))
routed=24*3*128*5120*8192
print('routed weights, minimum file-block bytes in a walk (144/256), two walks',
      routed,routed//256*144,routed//256*288)
for b in (1,24):
    print('B',b,'inference weight waves',ceil(b/6),'shared walks 2, full walk count ratio if removed',round((ceil(b/6)+2)/ceil(b/6),3))

print('4 | Public sampled-column replacement')
p=2**64-59
pg=2**64-2**32+1
assert (2**11-1)*(2**32-1)*m < p
print('exact dot max, p_A',m*(2**11-1)*(2**32-1),p)
for r in (1.25,1.5,2,4):
    N=int(C*r)
    assert (pg-1)%N==0
    k=ceil(128/log2(N/(C-1)))
    print('rate inverse',r,'simple random queries',k,'full TB',round(N*m*8/1e12,3),'systematic TB incl signed digits',round(((N-C)*m*8+C*raw)/1e12,3),'query GB',round(k*m*8/1e9,3),'Akita padded GiB',gib(k*2**22*8))
N=C*2
print('one-time NTT butterflies (coeff form)',m*(N//2)*19,'precommit 2^22 slots',N*2**22)
for k in (112,128,144):
    # alpha, beta and limb point. Optional compression of the K equations.
    for b in (1,24):
        delta=((C-1)/N)**k+(3+42)/(p*p)+1/pg**3
        print('separate groups k B',k,b,'partial interactive bits',round(-log2(b*delta),4),
              't payload/request',k*36*8,'logical MACs 2x4 byte products',m*b*k*36*8,
              'limb sumcheck input rows',p2(m)*b)
print('MAC ratio for t=128 B=24 vs original column-formation model',round(m0*C*64*8/(m*24*128*36*8),3))
print('unchanged-slot reuse, maximum public column payloads, no caching of prior queries')
for bw in (0.5,1,3,7):
    print('GB/s',bw,'seconds for 128 probes',round(128*m*8/1e9/bw,4))
print('5 | Stratified, recomposed raw B contributions, standard one-polynomial Akita')
for row in read(out/'weight-slots.csv'):
    n,k=int(row['log_n']),int(row['slots'])
    if k<64: continue
    degree=(n-22)+2
    N={64:4*C,128:2*C,256:3*C//2}[k]
    assert N%k==0 and k*2**22==2**n
    coding=((C-1)/N)**k
    pair=(degree+42)/p**2
    print('k N bucketsize partial interactive bits for code, B1, B24, B24 two E repetitions',
          k,N,N//k,*[round(-log2(d),4) for d in [coding,coding+pair,24*(coding+pair),24*(coding+pair**2)]])
    payload=(N-C)*m*8+C*raw
    leaf=int(row['raw_bytes_per_slot'])
    inner=int(row['inner_bytes_per_slot'])
    path=(N//k-1).bit_length()
    print('systematic bytes, offline raw B, optional inner images, mean probe bytes, dense input GiB',
          payload,N*leaf,N*inner,round(payload*k/N),gib(2**n*8))
    print('shared raw B bytes + sibling hashes + PCS bound',k*leaf,k*path*32,row['proof_bound'],
          'subtotal',k*(leaf+path*32)+int(row['proof_bound']))
    print('per-request w, T, 21 degree-2 full messages, sibling paths at B24 (T + 21)',
          24*C,36*k*8,21*3*16,22*5*32)
    print('shared FY E products padded, per request FG E products live, recursive output GiB, total T int products B24',
          k*2**22,m*18,gib(int(row['all_nonterminal_outputs'])*8),m*36*k*24)
    # Smallest equal-size bucket cardinality for the stated upper bound, in exact integers.
    for bits,reps in [(100,1),(120,1),(120,2)]:
        top=(degree+42)**reps
        bottom=p**(2*reps)
        multiplier=24*2**bits
        slack=bottom-multiplier*top
        if slack<=0:
            print('k',k,'partial target',bits,'repetitions',reps,'no N from this bound')
            continue
        def enough(h): return slack*(h*k)**k >= multiplier*bottom*(C-1)**k
        lo,hi=C//k-1,4*C//k
        assert enough(hi)
        while hi-lo>1:
            mid=(hi+lo)//2
            if enough(mid): hi=mid
            else: lo=mid
        assert not enough(lo) and enough(hi)
        minimum=hi*k
        store=(minimum-C)*m*8+C*raw
        print('k',k,'partial target',bits,'repetitions',reps,'minimum N, systematic TB, mean GB',
              minimum,round(store/1e12,4),round(store*k/minimum/1e9,4))
print('systematic N=2C, radix-2 butterflies for inverse + odd coset forward',m*C*18)
choices=[r for name in ['weight-plan.csv','weight-geometry.csv'] for r in read(out/name) if r['columns']=='128']
assert len(choices)==9
best=min(int(r['root_next_coeffs']) for r in choices)
s128=next(r for r in read(out/'weight-slots.csv') if r['slots']=='128')
print('minimum root outputs of 9 independent-group geometries, ratio to packed root, root GiB',
      best,round(best/int(s128['root_next_coeffs']),5),gib(best*8),gib(int(s128['root_next_coeffs'])*8))
print('four natural shared-column buffers (live packed Y, padded A, folded factor E, 24 simultaneous folded g factors E)',
      128*m*8,128*2**22*8,2**21*16,24*2**21*16)
print('HfColumns MAC ratio assumes 64 full fibres. No hardware time implied.')
print('6 | Break-even per batch excluding setup and unchanged service')
assert '34.6 s with the copy engine' in (fp/'prover/prover/weight_stream.cuh').read_text()
for old in (5,15,30,34.6,45):
    for b,t,_ in (obs[0],obs[2]):
        print('S_old',old,'B',b,'S_new allowed (seconds) at 1.1x/1.25x',*[round(old-b*t*(1-1/f),3) for f in (1.1,1.25)])
        if old==34.6:
            print('conditional only. A one-off source observation, unknown batch size. B',b,
                  'speedup for new=0,5,10,15,30 s',*[round(b*t/(b*t-old+s),4) for s in (0,5,10,15,30)])
budget=34.6-24*9.206*(1-1/1.1)
remain=budget-64*(raw+8*m)/1e9
print('B24 conditional at 1 GB/s systematic read with 64+64 columns. Remaining s, necessary GMAC/s and million E-by-base/s for FY + FG',
      round(remain,4),round(m*24*128*36*8/remain/1e9,4),round((2**29+24*m*18)/remain/1e6,4))
for extra in [3600, 21600, 86400]:
    print('extra setup seconds',extra,'minimum batches for strict improvement at 5,15,25 s net saving',
          *[extra//save+1 for save in (5,15,25)])
print('all counts logical. No benchmark, no FS or end-to-end security claim.')
