"""I0634. Reprice virtual intervals with the original registered tied weights."""
import csv,lzma
import numpy as np
from tie_price import (R,data,bits,tag,model,meta,unit,e0,M,E,T,U,stem,names,
                       stable,project,norm,ceildiv,out,save)
if not __debug__:raise RuntimeError('enable checks')
rmax=int(R.max())
A=int(meta['A'])
widths=range(16,21)
def limit(h):return min(32767,((1<<(h+7))-1-ceildiv(U,unit))//(2*rmax)-E)
assert M<=limit(16)
with lzma.open(out/(stem+'.csv.xz'),'rt') as f:
    ref={(a['history'],int(a['t']),int(a['k'])):a for a in csv.DictReader(f) if a['arm']=='original'}
def histogram(q):
    return np.bincount(q.clip(0,256),minlength=257)
def variants(key,t,k,g,a):
    guess=e0*R
    den=np.maximum(1,guess)
    y=g//den
    y[(guess==0)&(g>=0)]=256
    neg=histogram(y).cumsum()[:-1]
    origin=int(ref[key,t,k]['step'])
    for h in widths:
        pos=histogram(g//((1<<h)+guess))[::-1].cumsum()[::-1][1:]
        cost=5*pos+13*neg
        def select(m):
            lo=max(1,ceildiv(a,(m-E)*unit))
            assert lo<=256
            return lo+int(np.argmin(cost[lo-1:]))
        fixed=select(M)
        if h==16:assert fixed==origin
        yield h,'same',origin,M
        if h>16:
            yield h,'tuned',fixed,M
            yield h,'extended',select(limit(h)),limit(h)
def minimum(p,F,k,B):
    pos=int(np.count_nonzero(p<=F-B))
    neg=int(np.count_nonzero(p>F))
    assert neg>=k
    first=(5*pos+13*neg-8*k,pos,neg,F)
    if pos==0 or F<=0:return first
    q=np.sort(p)
    start=max(len(q)-1-(first[0]+8*k)//13,int(q.searchsorted(0)))
    last=len(q)-neg
    # A sorted candidate removes every negative at the same score.
    def assess(x):
        i=int(q.searchsorted(x-B,'right'))
        j=int(len(q)-q.searchsorted(x,'right'))
        return 5*i+13*j-8*k,i,j,x
    if last<=start:return min(first,assess(0))
    a=q[start:last]
    x=5*q.searchsorted(a-B,'right')+13*np.arange(len(q)-start-1,neg-1,-1)-8*k
    alt=assess(int(a[x.argmin()]))
    assert alt[0]==x.min()
    return min(first,alt,assess(0))
def run(key):
    ids,X,Y0=data.inputs(key)
    y=Y0[data.bits.index(bits)+1].copy()
    del X,Y0
    chk=np.load(data.home/(key+'.quality.npz'))
    assert np.array_equal(ids,chk['target'])
    best=chk['choice'][data.arms.index('both'+str(bits))]
    result=[]
    for start in range(0,T,64):
        scores=project(y[start:start+64],'score')
        plans={}
        for i,raw in enumerate(scores):
            t=i+start
            z=(raw+U//2)//U
            top=stable(z)
            assert top[0]==best[t]
            a=norm(y[t])
            assert a<=A
            for k in (1,20):
                cut=int(z[top[k-1]])*U-U//2-1
                gap=(cut-raw)//unit
                for h,arm,j,m in variants(key,t,k,gap,a):
                    plans.setdefault((i,j),[]).append((h,arm,m,cut,top[:k]))
        items=list(plans)
        for offset in range(0,len(items),160):
            selected=items[offset:offset+160]
            c=np.stack([(y[start+i]+j*unit//2)//(j*unit) for i,j in selected])
            # The short products can exceed the old 16-bit marker. Accumulate as for raw scores.
            pr=project(c,'score')
            for u,(i,j) in enumerate(selected):
                t=start+i;s=unit*j
                e=ceildiv(norm(y[t]-s*c[u]),s)
                m=norm(c[u])
                assert m<=32767 and e<=E and A+s*m<=2**32-1
                raw=scores[i]
                val=pr[u]+e*R
                assert np.all(raw<=s*val) and np.max(abs(val))<2**29
                p=val.astype('i4')
                for h,arm,cap,cut,leaders in plans[i,j]:
                    k=len(leaders)
                    F=cut//s
                    assert m<=min(cap,(2**32-1-A)//s) and np.all(p[leaders]>F)
                    cost,high,neg,L=minimum(p,F,k,1<<h)
                    assert min(0,F)<=L<=F
                    assert max(abs(L-int(p.min())),abs(L-int(p.max())))<1<<(h+7)
                    if h==16:
                        r=ref[key,t,k]
                        assert (cost,high,neg-k,L,e,m)==tuple(int(r[f]) for f in ('bytes','high','outsiders','ceiling','e','m'))
                    if t%127==0:
                        z=L-val
                        assert high==int(np.sum(z>=1<<h)) and neg==int(np.sum(z<0))
                        assert not np.any((z>=0)&(raw>cut))
                        assert np.array_equal(z,((z>>h)<<h)+(z% (1<<h)))
                    result.append(dict(history=key,t=t,k=k,h=h,arm=arm,j=j,e=e,m=m,L=L,
                                       high=high,outsiders=neg-k,bytes=cost))
            del pr,c
        del scores
    return result
def report(key,allrows):
    group={}
    for r in allrows:
        group.setdefault((r['k'],r['h'],r['arm']),[]).append(r)
    for (k,h,arm),g in sorted(group.items()):
        assert len(g)==T*(len(names) if key=='all' else 1)
        prop=lambda a:np.array([r[a] for r in g])
        b=prop('bytes');outs=prop('outsiders');j=prop('j')
        assert b.sum()==5*(prop('high').sum()+k*len(b))+13*outs.sum()
        yield dict(model=model,b=bits,subset=key,k=k,h=h,arm=arm,n=len(g),limit=limit(h) if arm=='extended' else M,
                   min_j=j.min(),median_j=np.median(j),max_j=j.max(),max_m=prop('m').max(),
                   high=prop('high').sum(),outsiders=outs.sum(),edges=(outs+k).sum(),
                   zero=sum((outs==0)&(prop('high')==0)),median=np.median(b),p95=np.quantile(b,.95),
                   peak=b.max(),list_B=b.sum(),ceiling_B=4*len(b),total_B=b.sum()+4*len(b))
dst=f'wide{tag}-q{bits}'
table=[];pool=[]
for name in names+['all']:
    if name!='all':
        rows=run(name)
        pool.extend(rows)
    r=list(report(name,rows if name!='all' else pool))
    table.extend(r)
    print(dst,name,*[(x['k'],x['h'],int(x['total_B'])) for x in r if x['h']==16 or x['arm']=='extended'],flush=True)
save(dst,table)
with lzma.open(out/(dst+'.csv.xz'),'wt',preset=3) as f:
    w=csv.DictWriter(f,pool[0],lineterminator='\n')
    w.writeheader()
    w.writerows(pool)
