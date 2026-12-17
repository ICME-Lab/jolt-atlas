"""I0629. Paired full-vocabulary loss under tied embedding and score interventions."""
import sys
from pathlib import Path
import numpy as np
from decoder_data import read,save,sha,model as small
from four_data import model as big
if not __debug__:raise RuntimeError('enable checks')
work=Path(sys.argv[1]);tag=sys.argv[2]
assert tag in ('4','08')
model=small if tag=='08' else big
home=work/('inputs'+tag)
n,v=(1024,248320) if tag=='08' else (2560,151936)
gain=np.load(work/'ffn'/(model+'-tied.npz'))['gain'].reshape(n)
names=['wiki'+str(i) for i in range(6)]+['math0','math1']
bits=[10,11,12]
arms=['ref','norm']+[a+str(b) for b in bits for a in ('in','out','both')]
B=len(names);T=1023
def rn(a,b):return np.floor(a*2**b+.5).astype('<i8')
def inputs(key):
    data=np.load(home/(key+'.npz'))
    raw=data['raw']
    ids=data['ids']
    for i,b in enumerate([0]+bits):
        r=traces[key,b]
        assert sha(ids)==r['token_sha256'] and sha(raw[i])==r['state_sha256']
    x=raw[:,:T].astype(float)
    u=x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+1e-6)
    H=rn(u,10)
    Y=H*rn(gain,10)
    assert np.all(2*np.sum(H*H,axis=-1)<n*(2*1024**2+2*1024+1))
    assert abs(Y).max()*maxword*n<2**53
    return ids[1:],u*gain,Y
def record(X,Y,ids):
    # All integer products, including every partial sum, are below the FP64 significand limit.
    hidden=np.concatenate((X,Y[:1]*2.**-20),axis=0)
    total=np.zeros((len(arms),T))
    drift=total.copy();gold=np.full_like(total,np.nan)
    high=np.full_like(total,-np.inf);second=np.full(T,-np.inf)
    best=np.full_like(total,-1,dtype='<i4')
    ix=np.arange(T)
    for first,last,table in ranges:
        w=(table.astype('<u4')<<16).view('<f4').astype(float)
        rows=ids-first
        live=ix[(0<=rows)&(rows<last-first)]
        f=hidden.reshape(-1,n)@w.T
        f=f.reshape(5,T,-1)
        ref=f[0]
        assert -500<ref.min() and ref.max()<500
        p=np.exp(ref)
        def add(a,z):
            gold[a,live]=z[live,rows[live]]
            total[a]+=(p if a==0 else np.exp(z)).sum(axis=1)
            if a:drift[a]+=np.einsum('ij,ij->i',p,ref-z)
            k=z.argmax(axis=1)
            peak=z[ix,k]
            if a==0:
                z[ix,k]=-np.inf
                other=z.max(axis=1)
                z[ix,k]=peak
                second[:]=np.maximum(np.maximum(second,other),np.minimum(high[0],peak))
            sel=peak>high[a]
            high[a,sel]=peak[sel]
            best[a,sel]=first+k[sel]
        add(0,ref)
        add(1,f[4])
        for j,b in enumerate(bits,1):
            a=3*j-1
            add(a,f[j])
            y=Y[[0,j]].reshape(-1,n)
            W=rn(w,b)
            raw=y.astype(float)@W.astype(float).T
            assert np.array_equal(raw[:,[0,-1]],y@W[[0,-1]].T)
            U=2**(10+b)
            z=np.floor((raw+U//2)/U).reshape(2,T,-1)/1024
            add(a+1,z[0]);add(a+2,z[1])
    logZ=np.log(total)
    nll=logZ-gold
    KL=drift/total[0]+(logZ-logZ[0])
    margin=high[0]-second
    assert np.isfinite(nll).all() and nll.min()>=0 and np.isfinite(KL).all() and KL.min()>-1e-11
    assert (margin>=0).all() and (best>=0).all() and (best<v).all()
    return dict(KL=KL,nll=nll,margin=margin,choice=best,target=ids)
def measures(rows):
    K,L,margin,choice,target=(np.concatenate([r[k] for r in rows],axis=-1) for k in ('KL','nll','margin','choice','target'))
    n=len(margin)
    rng=np.random.default_rng(346611)
    boots=rng.integers(0,len(rows),(20000,len(rows)))
    def interval(a):
        m=a.reshape(len(rows),T).mean(axis=1)
        return np.quantile(m[boots].mean(axis=1),[.025,.975])
    for a,arm in enumerate(arms):
        hits=choice[a]==target
        baseline=choice[0]==target
        delta=choice[a]!=choice[0]
        loss=L[a]-L[0]
        left,right=interval(loss)
        lo,hi=interval(K[a])
        yield dict(arm=arm,n=n,KL=K[a].mean(),KL_lo=lo,KL_hi=hi,KL_p99=np.quantile(K[a],.99),KL_max=K[a].max(),
            nll=L[a].mean(),ppl=np.exp(L[a].mean()),delta_nll=loss.mean(),ppl_ratio=np.exp(loss.mean()),
            ppl_lo=np.exp(left),ppl_hi=np.exp(right),absolute=np.mean(abs(loss)),
            changed=delta.sum(),strong=((margin>=.5)&delta).sum(),max_margin=margin[delta].max(initial=0),
            hits=hits.sum(),gains=(hits&~baseline).sum(),losses=(baseline&~hits).sum(),
            choice_sha256=sha(choice[a]),target_sha256=sha(target))
if __name__=='__main__':
    traces={(r['history'],int(r['b'])):r for r in read('inputs'+tag+'-trace') if r['depth']==('24' if tag=='08' else '36')}
    maxword=max(int(r['word']) for r in read('cover-summary') if r['model']==model)
    ranges=[]
    stop=0
    for r in read('cover-ranges'):
        if r['model']!=model:continue
        i,j=int(r['first']),int(r['first'])+int(r['rows'])
        assert i==stop
        p=work/'ffn/embedding'/f"{model}-{r['offset']}-{r['stop']}.bf16"
        table=np.memmap(p,dtype='<u2',mode='r',shape=(j-i,n))
        assert sha(table)==r['sha256']
        ranges.append((i,j,table));stop=j
    assert stop==v
    pools=[];summary=[];margins=[]
    for name in [*names,'all']:
        if name!='all':
            ids,X,Y=inputs(name)
            item=record(X,Y,ids)
            np.savez(home/(name+'.quality.npz'),**item)
            pools.append(item)
        rows=pools if name=='all' else [item]
        for r in measures(rows):
            summary.append(dict(model=model,history=name,**r))
        g=np.concatenate([x['margin'] for x in rows])
        for a,arm in enumerate(arms):
            changed=np.concatenate([x['choice'][a]!=x['choice'][0] for x in rows])
            for lo,hi in zip((0,.01,.05,.1,.5,1),(.01,.05,.1,.5,1,np.inf)):
                sel=(g>=lo)&(g<hi)
                margins.append(dict(model=model,history=name,arm=arm,lo=lo,hi=hi,n=sel.sum(),changed=changed[sel].sum()))
        print(model,name,summary[-1]['KL'],summary[-1]['changed'],flush=True)
    diffs=[]
    for left,right in [(3,4),(6,7),(9,10),(4,7),(7,10),(4,10),(2,3),(5,6),(8,9)]:
        draws=np.random.default_rng(346611).integers(0,B,(20000,B))
        for metric in ('KL','nll'):
            vals=np.array([(x[metric][right]-x[metric][left]).mean() for x in pools])
            a,b=np.quantile(vals[draws].mean(axis=1),[.025,.975])
            diffs.append(dict(model=model,first=arms[left],second=arms[right],metric=metric,second_minus_first=vals.mean(),
                              lo=a,hi=b,improved=(vals<0).sum()))
    save('tie'+tag+'-metrics',summary)
    save('tie'+tag+'-margins',margins)
    save('tie'+tag+'-delta',diffs)
