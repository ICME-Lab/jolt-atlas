"""One physical address for each original output, with a known lift on every dummy."""
from collections import Counter,defaultdict
from pathlib import Path
import csv,itertools
if not __debug__:raise RuntimeError('assertions required')
base=Path(__file__).resolve().parents[2]/'results'
out=base/'late-scale'
roles=[[] for _ in range(48)]
for row in csv.DictReader((base/'virtual-low/sites.csv').open()):
    layer=int(row['layer'])
    tag=row['site']
    k=int(row['shift'])
    width,rem=divmod(int(row['cells']),24*1024)
    assert not rem and (width%1024==0 or (width==128 and tag=='R'))
    for j in range((width+1023)//1024):
        roles[layer].append((tag,j,min(1024,width-1024*j),k,(28 if tag in ('Q','K') else 17)-k))
assert all(len(v)==49+i%2 for i,v in enumerate(roles))
def choices(b,s):
    return [(e,s-e,min(b[e],b[s-e]) if 2*e<s else b[e]//2)
        for e in sorted(b) if 2*e<=s and b[e] and b[s-e]]
def cap(b,s):return sum(n for i,j,n in choices(b,s))
def plan(b,u,v,nonneg=False):
    if nonneg and max(b)>v:return
    need=sum(b.values())-32
    if min(16,cap(b,u))+min(16,cap(b,v))<need:return
    left=choices(b,u)
    a=b.copy()
    # Distinct exponent pairs in one sum use disjoint bins. Enumerate all
    # choices for the first half, then fill the second greedily.
    def go(idx,taken):
        if min(16,len(taken)+sum(q[2] for q in left[idx:]))+min(16,cap(a,v))<need:return
        if idx==len(left) or len(taken)==16:
            want=need-len(taken)
            second=[(e,f) for e,f,n in choices(a,v) for _ in range(n)]
            if nonneg:
                # All exponents above u need slots on the right. The v
                # complements are disjoint, so fill the most such endpoints first.
                high=lambda p:int(p[0]>u)+int(p[1]>u)
                second.sort(key=high,reverse=True)
                if sum(n for e,n in a.items() if e>u)-sum(map(high,second[:want]))>16-want:return
            if len(second)>=want:return [taken,second[:want]]
            return
        x,y,m=left[idx]
        for q in range(min(m,16-len(taken)),-1,-1):
            a[x]-=q
            a[y]-=q
            value=go(idx+1,taken+[(x,y)]*q)
            a[x]+=q
            a[y]+=q
            if value:return value
    return go(0,[])
def paint(slot,uv,parts):
    idx=defaultdict(list)
    for item in slot:idx[item[-1]].append(item)
    cells=[[],[]]
    for half,pairs in enumerate(parts):
        for x,y in pairs:cells[half].append((idx[x].pop(),idx[y].pop()))
    # Each remaining pair contains exactly one live piece. Larger exponents
    # go to larger sums first to minimize negative powers on spare siblings.
    for half in (1,0):
        while len(cells[half])<16:
            e=max(k for k in idx if idx[k])
            cells[half].append((idx[e].pop(),('pad',-1,0,0,uv[half]-e)))
    array=cells[0]+cells[1]
    assert len(array)==32 and all(l[-1]+r[-1]==uv[j>>4] for j,(l,r) in enumerate(array))
    assert sorted(item for pair in array for item in pair if item[2])==sorted(slot)
    return array

def main():
    h=[Counter(r[-1] for r in layer) for layer in roles]
    m=max(max(x) for x in h)
    sums=range(2*m+1)
    valid={}
    natural={}
    constant=[max(cap(b,s) for s in sums) for b in h]
    for u,v in itertools.combinations_with_replacement(sums,2):
        a=[]
        for l,b in enumerate(h):
            pairs=plan(b,u,v)
            if not pairs:continue
            a.append((l,paint(roles[l],(u,v),pairs)))
        valid[u,v]=dict(a)
        natural[u,v]={}
        for l,_ in a:
            pairs=plan(h[l],u,v,True)
            if pairs:
                rows=paint(roles[l],(u,v),pairs)
                assert min(item[-1] for pair in rows for item in pair)>=0
                natural[u,v][l]=rows
    hist=Counter(n-(len(x)-32) for n,x in zip(constant,roles,strict=True))
    print('constant slack',sorted(hist.items()))
    assert all(any(l in valid[s,s] for s in sums)==(constant[l]>=len(x)-32) for l,x in enumerate(roles))
    def rank(k):
        u,v=k
        return (-len(valid[k]),-u,v)
    best=min(valid,key=rank)
    common=[k for k in valid if len(valid[k])==48]
    print('best shared pair',best,len(valid[best]),'all universal',common)
    assert all(any(i in a for a in valid.values()) for i in range(48))
    def cover(nonneg):
        by_mask={}
        for key in sorted(valid,key=rank):
            rows=(natural if nonneg else valid)[key]
            mask=sum(1<<l for l in rows)
            if mask and not any(m&mask==mask for m in by_mask):by_mask[mask]=key
        full=(1<<48)-1
        from functools import reduce
        from operator import or_
        if reduce(or_,by_mask)!=full:return []
        for n in range(1,7):
            for q in itertools.combinations(by_mask,n):
                if reduce(or_,q)==full:
                    print('cover',n,'nonnegative schedule only',nonneg,[by_mask[m] for m in q])
                    return [by_mask[next(m for m in q if m>>l&1)] for l in range(48)]
    minimal=cover(False)
    chosen=cover(True)
    assert chosen
    print('assigned',sorted(Counter(chosen).items()))
    with (out/'layout.csv').open('w',newline='') as a,(out/'pairing.csv').open('w',newline='') as b:
        f=csv.writer(a,lineterminator='\n')
        g=csv.writer(b,lineterminator='\n')
        f.writerow('layer role site piece live_rows shift exponent'.split())
        g.writerow('layer live_roles required_pairs best_constant_count sum0 sum1'.split())
        for l,k in enumerate(chosen):
            g.writerow([l,len(roles[l]),len(roles[l])-32,constant[l],*k])
            for j,pair in enumerate(natural[k][l]):
                for t,item in enumerate(pair):f.writerow([l,j*2+t,*item])
    with (out/'coverage.csv').open('w',newline='') as f:
        outc=csv.writer(f,lineterminator='\n')
        outc.writerow(['first_sum','second_sum','layers','nonnegative'])
        outc.writerows([u,v,len(a),len(natural[u,v])] for (u,v),a in sorted(valid.items()))
if __name__=='__main__':main()
