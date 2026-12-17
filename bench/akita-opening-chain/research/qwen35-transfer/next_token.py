"""I0628. Teacher-forced full-vocabulary metrics, streamed over tied text rows."""
from pathlib import Path
import sys,math,hashlib
import numpy as np
import mlx.core as mx
from decoder_data import read,save,sha,model
if not __debug__:raise RuntimeError('enable checks')
work=Path(sys.argv[1]);home=work/'decoder'
mx.set_cache_limit(128*1024**2)
assert mx.default_device()==mx.gpu and mx.metal.is_available()
names=['wiki'+str(i) for i in range(6)]+['math0','math1']
arms=['mlx','continuous','q10w9','previous','common896','columns512','fixed']
B=len(names);M=len(arms);T=1023
H=[mx.array(np.load(home/(k+'.out.npy'))[:,:T,:]) for k in names]
tokens=np.stack([np.load(home/(k+'.npz'))['ids'][1:] for k in names])
assert all(a.shape==(M,T,1024) for a in H) and tokens.shape==(B,T)
totals=np.zeros((B,M,T));cross=totals.copy()
top=np.full((B,M,T),-np.inf);second=np.full((B,T),-np.inf)
best=np.zeros((B,M,T),dtype='<i4');actual=np.full_like(top,np.nan)
start=0
max_check=0.
for r in read('cover-ranges'):
    if r['model']!=model:continue
    n=int(r['rows'])
    assert int(r['first'])==start
    path=work/'ffn'/'embedding'/f"{model}-{r['offset']}-{r['stop']}.bf16"
    raw=path.read_bytes()
    assert sha(raw)==r['sha256']
    w=(np.frombuffer(raw,'<u2').astype('<u4')<<16).view('<f4').reshape(n,1024)
    weight=mx.array(w)
    for t,hidden in enumerate(H):
        z=np.asarray(hidden@weight.T)
        assert z.shape==(M,T,n) and z.dtype==np.float32
        ix=[0,127,T-1]
        check=np.asarray(hidden)[:,ix,:].astype(float)@w[[0,n-1]].astype(float).T
        max_check=max(max_check,float(abs(check-z[:,ix,:][:,:,[0,n-1]]).max()))
        ids=tokens[t]-start
        idx=np.flatnonzero((0<=ids)&(ids<n))
        actual[t][:,idx]=z[:,idx,ids[idx]]
        # Accumulate unnormalized probability masses and the signed KL numerator in FP64.
        # log(p/q)=reference−candidate + log(Zq)−log(Zp).
        for i in range(0,T,128):
            seg=slice(i,min(i+128,T))
            ref=z[1,seg].astype(float)
            p=np.exp(ref)
            for j in range(M):
                y=z[j,seg].astype(float)
                totals[t,j,seg]+=(p if j==1 else np.exp(y)).sum(axis=1)
                cross[t,j,seg]+=np.einsum('ij,ij->i',p,ref-y)
                choose=y.argmax(axis=1)
                score=y[np.arange(len(y)),choose]
                old=top[t,j,seg]
                if j==1:
                    y[np.arange(len(y)),choose]=-np.inf
                    second[t,seg]=np.maximum.reduce([second[t,seg],np.minimum(old,score),y.max(axis=1)])
                best[t,j,seg]=np.where(score>old,start+choose,best[t,j,seg])
                top[t,j,seg]=np.maximum(score,old)
        del z
    start+=n
    if start%32768==0:print('rows',start,flush=True)
assert start==248320 and np.isfinite(actual).all() and np.isfinite(totals).all() and (totals>0).all()
assert max_check<0.001
logZ=np.log(totals)
ce=logZ-actual
kl=cross/totals[:,1:2]+logZ-logZ[:,1:2]
gap=top[:,1]-second
assert np.isfinite(kl).all() and kl.min()>=-1e-10 and (kl[:,1]==0).all()
assert ce.min()>=-1e-10 and np.isfinite(gap).all() and gap.min()>=0
assert (actual<=top).all() and np.all((actual[:,1]==top[:,1])|(actual[:,1]<=second))
assert np.all(top<=logZ+1e-10)
keep=(best==best[:,1:2])
old=ce[:,1]
diff=ce-old[:,None]
hit=best==tokens[:,None,:]
def digest(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
rows=[];bands=[]
limits=[0,.01,.05,.1,.25,.5,1.,2.,np.inf]
for label,which in [*( (name,[i]) for i,name in enumerate(names)),('wiki',list(range(6))),('math',[6,7]),('all',list(range(8)))]:
    def select(x):return x[which].reshape(-1)
    margin=select(gap)
    for j,k in enumerate(arms):
        agree=select(keep[:,j]);correct=select(hit[:,j]);ref_hit=select(hit[:,1])
        u=select(ce[:,j]);v=select(diff[:,j]);div=select(kl[:,j])
        record=dict(history=label,arm=k,n=len(u),changed=int((~agree).sum()),agreement=agree.mean(),
                hits=correct.sum(),gained=int((correct&~ref_hit).sum()),lost=int((~correct&ref_hit).sum()),
                nll=u.mean(),perplexity=math.exp(u.mean()),delta_nll=v.mean(),perplexity_ratio=math.exp(v.mean()),
                mean_KL=div.mean(),median_KL=np.median(div),p99_KL=np.quantile(div,.99),max_KL=div.max(),
                mean_abs_logp=abs(v).mean(),max_abs_logp=abs(v).max(),
                max_flipped_margin=margin[~agree].max(initial=0),endpoint_check=max_check,
                prediction_sha256=digest(select(best[:,j])),target_sha256=digest(tokens[which].astype('<u4')))
        rows.append(record)
        for left,right in zip(limits,limits[1:]):
            m=(margin>=left)&(margin<right)
            bands.append(dict(history=label,arm=k,min_margin=left,max_exclusive=right,n=int(m.sum()),
                              changed=int((m&~agree).sum()),sum_KL=div[m].sum(),delta_nll_sum=v[m].sum()))
        if label=='all':print(k,record['n'],record['changed'],round(record['mean_KL'],8),
                round(record['delta_nll'],8),round(record['perplexity_ratio'],8),flush=True)
save('decoder-metrics',rows)
save('decoder-margins',bands)
