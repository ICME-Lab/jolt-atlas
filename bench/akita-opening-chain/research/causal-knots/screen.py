"""I0547. Public causal suffixes on the archived v16 split."""
from pathlib import Path
import json,gc,math,sys
folder=Path(__file__).resolve().parents[1]
prev=(folder/'cubic-read/screen.py').read_text()
exec(prev[:prev.index('dump("split"')].replace('results/cubic-read','results/causal-knots'))
exec(prev[prev.index('params='):prev.index('add=ct.')])
ff=(folder/'level-ffn/screen.py').read_text()
exec(ff[ff.index('def peak'):ff.index('def digits')])
req=json.loads((lib/'fixed.json').read_bytes())
lengths=(1,2,3,4,6,8)
layers=(0,4,8,12,16,20,22,27)
modes=('hold','half','secant','tangent','origin','stable','shrink','oracle')
pairs,items={},[]
for n in lengths:
    blocks=[]
    for name,group in [('fit',fold[:32]),('held',fold[32:])]:
        pos=0
        logs=[]
        for index in group:
            item,p,s=req[index]
            seq=(p+s)[:-1]
            row=fixed[index]
            assert int(row['index'])==index and int(row['item'])==item
            assert sha256(np.array(seq,'<i4')).hexdigest()==row['input_sha256']
            first={}
            for i in range(len(seq)):
                a=tuple(seq[max(0,i+1-n):i+1])
                j=first.setdefault(a,i)
                if j<i:logs.append((j+pos,i+pos))
            items.append(dict(n=n,group=name,index=index,inputs=len(seq),keys=len(first),
                  repeated=len(seq)-len(first),padded=1<<(len(first)-1).bit_length(),
                  total=1<<(len(seq)-1).bit_length()))
            pos+=len(seq)
        blocks.append(np.array(sorted(logs),np.int32).T.copy())
    pairs[n]=blocks
assert [sum(t.shape[1] for t in x) for x in pairs.values()]==[15756,9295,5893,3787,1631,755]
dump('counts',items)
def lab(w):
    a=(w.astype('<i8')+32)>>6
    return np.where(a<-16384,0,np.where(a>16384,np.minimum(a,32768),tab[np.clip(a,-16384,16384)+16384]))
def proj(h,w):
    assert peak(h.astype(float))*peak(w)*k<2**53
    a=np.empty((len(h),N),np.int32)
    w=w.T.astype(float)
    for off in range(0,len(h),512):
        y=h[off:off+512].astype(float)@w
        assert peak(y)<1<<31
        a[off:off+len(y)]=y
    return a
def material(l):
    t=sha256()
    for a in params:t.update(a[l])
    assert t.hexdigest()==ref[l]['hash']
    pre,pg,pu,g,u,d=[a[l].astype('i8') for a in params]
    h=np.vstack([x[l] for x,y in panels])
    target=np.vstack([y[l] for x,y in panels])
    G=proj(h,g<<pg)
    U=proj(h,u<<pu)
    W=d.astype(float)
    for i in range(0,len(h),384):
        z=slice(i,i+384)
        x=U[z].astype(float)*lab(G[z])
        assert peak(x)<1<<53
        got=(product(x,W).astype('i8')+(1<<31))>>32
        assert np.array_equal(got,target[z])
    return G,U,W,float(np.square(target[train:].astype(float)*4).sum())
def features(which,offset):
    a,i=which+offset
    g=G[a].astype(float)/65536
    x=G[i].astype(float)/65536
    f=lab(G[a])/1024
    y=lab(G[i])/1024
    u=U[i].astype(float)/2**20
    p=1/(1+np.exp(-np.clip(g,-16,16)))
    q=np.where(abs(g)<16,p*(1-p),0.)
    b=np.where(g<=-16,0.,np.where(g>=16,(g<32).astype(float),p+g*q))
    return u*(f-y),u*(x-g),b,g,f,x-g,q
def chunks(which):
    # Never split an oracle group.
    a=which[0]
    l=0
    while l<len(a):
        r=min(l+384,len(a))
        while r<len(a) and a[r-1]==a[r]:r+=1
        yield l,r
        l=r
def estimate(which):
    a=np.zeros(N)
    c=np.zeros(N)
    for i,j in chunks(which):
        e,w,b,*_=features(which[:,i:j],0)
        u=w*(b-.5)
        a-=((e+.5*w)*u).sum(0)
        c+=(u*u).sum(0)
    return np.clip(np.divide(a,c,out=np.zeros_like(a),where=c>0),0,1)
def residuals(which,offset):
    for i,j in chunks(which):
        a=which[0,i:j]
        first=np.r_[0,1+np.flatnonzero(np.diff(a))]
        counts=np.diff(np.r_[first,len(a)])
        e,w,b,g,f,v,q=features(which[:,i:j],offset)
        c=np.divide(f,g,out=np.full_like(g,.5),where=g!=0)
        z=np.divide(b-c,g,out=q.copy(),where=g!=0)
        xy=np.add.reduceat(e*w,first,axis=0)
        xx=np.add.reduceat(w*w,first,axis=0)
        oracle=-np.divide(xy,xx,out=np.zeros_like(xy),where=xx>0)
        values=(0.,.5,c,b,b+v*z,b+v*q,.5+shrink*(b-.5),np.repeat(oracle,counts,axis=0))
        for name,s in zip(modes,values,strict=True):
            err=e+w*s
            assert np.isfinite(err).all()
            yield name,err
def summary():
    for n in lengths:
        for m in modes:
            for count in [1024,3072]:
                group=[r for r in records if r['n']==n and r['mode']==m and r['channels']==count]
                if not group:continue
                x=group[0]
                yield dict(n=n,mode=m,channels=count,layers=len(group),held=test,repeats=x['held'],
                    fraction=x['held']*count/(test*N),relative=math.sqrt(sum(r['joint'] for r in group)/sum(r['ref'] for r in group)),
                    median=float(np.median([r['relative'] for r in group])),largest=max(r['relative'] for r in group),
                    peak=max(r['peak'] for r in group))
records=[]
for l in layers:
    G,U,D,base_norm=material(l)
    energy=(D*D).sum(0)
    for n,(left,right) in pairs.items():
        shrink=estimate(left)
        def zeros():return {k:np.zeros(N) for k in modes}
        fit,held=zeros(),zeros()
        for m,v in residuals(left,0):
            fit[m]+=np.einsum('ij,ij->j',v,v)*energy
        ids={m:np.argsort(fit[m],kind='stable')[:1024] for m in modes}
        sub={m:np.ascontiguousarray(D[:,ix]) for m,ix in ids.items()}
        costs={(m,c):[0.,0.] for m in modes for c in (1024,N)}
        for m,v in residuals(right,train):
            held[m]+=np.einsum('ij,ij->j',v,v)*energy
            for count,y in ((1024,v[:,ids[m]]@sub[m].T),(N,v@D.T)):
                t=costs[m,count]
                t[0]+=float((y*y).sum())
                t[1]=max(t[1],float(abs(y).max()/4096))
        for other in ('hold','half','secant','tangent','shrink'):
            assert held['oracle'].sum()<=held[other].sum()*(1+1e-10)
        for (m,c),(sse,peak0) in costs.items():
            sel=ids[m] if c<N else np.arange(N)
            records.append(dict(layer=l,n=n,mode=m,channels=c,fit=left.shape[1],held=right.shape[1],
                 calibrated=float(fit[m][sel].sum()),diagonal=float(held[m][sel].sum()),joint=sse,
                 ref=base_norm,relative=math.sqrt(sse/base_norm),peak=peak0,
                 sha=sha256(sel.astype('<i4')).hexdigest(),shrink=float(shrink[sel].mean()) if m=='shrink' else ''))
    dump('layers',records)
    dump('summary',list(summary()))
    print(l,len(records),flush=True)
    del G,U,D
    gc.collect()
assert len(records)==len(layers)*len(lengths)*len(modes)*2
