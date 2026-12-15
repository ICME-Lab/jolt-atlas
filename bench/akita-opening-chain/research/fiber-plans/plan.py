"""Exact run-cover tradeoffs and an Akita signed catalog comparison for I0325."""
from collections import Counter
from decimal import Decimal
from functools import cache
from hashlib import sha256
from itertools import groupby, combinations
from math import exp, isqrt
from pathlib import Path
import csv, subprocess, sys

src,exe=map(Path,sys.argv[1:])
root=Path(__file__).resolve().parents[2]/'results'
dst=root/'fiber-plans'
dst.mkdir(exist_ok=True)
assert __debug__
def save(name,rows):
    with (dst/(name+'.csv')).open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)
def data(path):
    with path.open() as f:
        return list(csv.DictReader(f))

# The table suffix is zero at and beyond the stop index.
seen=set()
for line in (root/'plateau-plans'/'sources.sha256').read_text().splitlines():
    dig,p=line.split()
    if not p.endswith('/model'):
        continue
    x=(src/p).read_bytes()
    assert sha256(x).hexdigest()==dig
    t={'p54':64,'p216':256}.get(p.split('/')[0],1024)
    offset=28*9216+4096+128*t
    vals=x[offset:offset+4096]
    assert len(vals)==4096 and vals[0]==127 and all(vals[:63]) and not any(vals[63:])
    seen.add(vals[:63])
assert len(seen)==1
q=list(seen.pop())
ma=[round(4096*exp(-i/256)) for i in range(2308)]
assert ma[-1]==0 and ma[-2]>0
assert ma==[round(4096*(-Decimal(i)/256).exp()) for i in range(2308)]
def ceil(x,y):
    return (x+y-1)//y

def runs(seq,d,cap):
    assert all(x>=y>0 for x,y in zip(seq,seq[1:]))
    t=[len(list(g))*d for _,g in groupby(seq)]
    tail=cap+1-sum(t)
    assert tail>max(t)
    return sorted(Counter(t+[tail]).items())

def pruned(p):
    best=1<<60
    out=[]
    for a,(price,widths) in sorted(p.items()):
        if price<best:
            best=price
            out.append((a,price,widths))
    return out

def prefix_dp(group,limit):
    # One frontier per prefix before the last (very long) run.
    dp=[{} for _ in group]
    dp[0][0]=(0,())
    for i,(n,_) in enumerate(group):
        dp[i]=pruned(dp[i])
        if i==len(group)-1:
            break
        lo=group[i-1][0]+1 if i else 1
        # The first feasible width of each constant-count region.
        changes={lo}
        for j in range(i,len(group)-1):
            N,mult=group[j]
            b=max(lo,ceil(N*mult,limit))
            while b<=n:
                changes.add(b)
                v=(N-1)//b
                if v==0:
                    break
                b=(N-1)//v+1
            last=limit+1
            for b in sorted(changes):
                need=sum(ceil(k,b)*m for k,m in group[i:j+1])
                if need>=last:
                    continue
                last=need
                for spent,price,w in dp[i]:
                    a=spent+need
                    if a>limit:
                        break
                    if a not in dp[j+1] or price+b<dp[j+1][a][0]:
                        dp[j+1][a]=(price+b,w+(b,))
    return dp

def solve(g,dp,K):
    # K includes one reserved address for a mark.
    best=None
    for i,states in enumerate(dp):
        suffix=g[i:]
        floor=g[i-1][0]+1 if i else 1
        def need(w):
            return sum(ceil(n,w)*m for n,m in suffix)
        for used,price,ws in states:
            left=K-1-used
            lo,hi=floor,g[i][0]
            if need(hi)>left:
                break
            lo=max(lo,ceil(g[-1][0],left))
            if best and price+lo>best[0]:
                continue
            while lo<hi:
                b=(lo+hi)//2
                if need(b)<=left:
                    hi=b
                else:
                    lo=b+1
            candidate=(price+lo,1+used+need(lo),ws+(lo,))
            if best is None or candidate<best:
                best=candidate
    return best

def check_small():
    for n in range(3,13):
        for a,b in combinations(range(1,n),2):
            g=[(a,2),(b,1),(n,1)]
            dp=prefix_dp(g,17)
            oracle={}
            for s in range(1,4):
                for widths in combinations(range(1,n+1),s):
                    if widths[0]>a:
                        continue
                    count=1+sum(m*ceil(N,max(x for x in widths if x<=N)) for N,m in g)
                    for k in range(count,19):
                        oracle[k]=min(oracle.get(k,1000),sum(widths))
            for k in range(5,19):
                r=solve(g,dp,k)
                assert (None if r is None else r[0])==oracle.get(k),(g,k,r,oracle)

def validate(g,K,res):
    cost,used,widths=res
    assert sum(widths)==cost and list(widths)==sorted(set(widths))
    a=1
    for n,m in g:
        b=max(x for x in widths if x<=n)
        count=ceil(n,b)
        assert 0<=(count-1)*b<n<=count*b
        left=0
        for j in range(count):
            start=min(j*b,n-b)
            assert 0<=start<=left and left<start+b<=n
            for x in (start,start+b-1):
                y=x//b
                assert y<count and 0<=x-min(y*b,n-b)<b
            left=start+b
        assert left==n
        a+=count*m
    assert a==used<=K

@cache
def catalog(w,log,m):
    p=subprocess.run([exe,str(w),str(log),str(m)],capture_output=True,text=True,check=True)
    r,=csv.reader(p.stdout.splitlines())
    assert r[:4]==['trace','1',str(log),str(m)]
    geo=list(map(int,r[-1].split('/')))
    assert geo[0]==m and geo[1]*geo[3]*geo[4]==1<<log
    assert int(r[4])==(m<<log)*geo[5]
    fields='digits partials packed images responses first recursive setup commitment_B payload_B catalog_B'
    return dict(zip(fields.split(),map(int,r[4:-1]),strict=True),geometry=r[-1])

def plan(name,T,slots,w,g,K,ans):
    cost,used,widths=ans
    H=40 if name=='clipped' else 448
    real=H*T*(T+1)//2
    n=1<<(T-1).bit_length()
    mirror=H*n*(n+1)//2
    assert mirror%g==0
    add=mirror//g
    cnt=cost*ceil(real.bit_length(),w)
    need=slots*(add+cnt)
    tag=dict(case=name,T=T,slots=slots,width=w,arity=g)
    shapes.append(dict(**tag,real=real,mirror=mirror,addresses=add,counts=cnt,
        early=need,alphabet=used**g,late_B=16*used**g,capacity=K,operand_bits=(used**g-1).bit_length()))
    last=(need-1).bit_length()
    options=[]
    for log in range(min(20,last),last+1):
        m=ceil(need,1<<log)
        r=catalog(w,log,m)
        row=dict(**tag,vars=log,polys=m,padded=(m<<log)-need,
            source_B=(m<<log)*(1 if w<=8 else 2),
            first_recursive=r['first']+r['recursive'],
            recipient_B=r['commitment_B']+r['payload_B']+16*used**g,**r)
        plans.append(row)
        options.append(row)
    key=dict(**tag)
    for stat in ('source_B','digits','first_recursive','recipient_B'):
        v=min(options,key=lambda r:r[stat])
        key[stat]=v[stat]
        key[stat+'_vars']=v['vars']
    minima.append(key)

check_small()
print('small exhaustive checks passed',flush=True)
bounds=data(root/'score-bounds'/'bounds.csv')
local={n:max(int(r['total']) for r in bounds if int(r['T'])==n) for n in (64,256,1024)}
assert local[1024]==8560336706
obs=max(int(r['max_gap']) for r in data(root/'attention'/'quotient.csv'))
assert obs==761179291
settings=[('Q10-seen',obs,[(54,1),(216,1),(1024,1)]),
          ('Q10-local',local[1024],[(1024,1)]),
          ('clipped',1072693504,[(1024,1),(1024,24)])]
coverage,shapes,plans,minima,freq=[],[],[],[],[]
for name,cap,sh in settings:
    g=runs(ma[:-1],128,cap) if name=='clipped' else runs(q,1<<20,cap)
    freq.extend(dict(case=name,length=n,outputs=m) for n,m in g)
    dp=prefix_dp(g,65535)
    print(name,cap,len(g),sum(m for n,m in g),[len(a) for a in dp],flush=True)
    for w in range(8,17):
        for arity in (1,2):
            K=1<<w if arity==1 else isqrt(1<<w)
            res=solve(g,dp,K)
            assert (res is not None)==(K>=sum(m for n,m in g)+1)
            if res is None:
                continue
            validate(g,K,res)
            cost,used,widths=res
            assert used**arity<=1<<w
            coverage.append(dict(case=name,max_gap=cap,width=w,arity=arity,capacity=K,
                used=used,types=len(widths),ordinary_bins=cost,widths='/'.join(map(str,widths))))
            for T,slots in sh:
                plan(name,T,slots,w,arity,K,res)
    print('catalog',catalog.cache_info(),flush=True)
for name,rows in [('fibers',freq),('optima',coverage),('shapes',shapes),('plans',plans),('minima',minima)]:
    save(name,rows)
    print(name,len(rows))
