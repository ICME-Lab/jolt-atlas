"""I0645. Paired replay of all next tokens with the full tied head."""
from pathlib import Path
import csv,lzma,sys,itertools
import numpy as np
from single import A,B,save,bits,out
from decoder_data import sha,read
if not __debug__:raise RuntimeError('enable checks')
work,home=map(Path,sys.argv[1:3]); tag=sys.argv[3]
assert tag in ('4','08')
model,n,v,layers=(A,2560,151936,36) if tag=='4' else (B,1024,248320,24)
cache=work/('inputs'+tag)
gain=np.load(work/'ffn'/(model+'-tied.npz'))['gain'].reshape(n)
names=['wiki'+str(i) for i in range(6)]+['math0','math1']
controls={r['history']:r for r in read('inputs'+tag+'-trace') if int(r['depth'])==layers and r['b']=='0'}
T=1023
stamp=sys.argv[4] if len(sys.argv)>4 else ''
arms=sys.argv[5:] or ['mixed','single']
policy=['ref','tied']+arms
rows={(r['history'],r['arm']):r for r in csv.DictReader((out/f'{stamp}addresses{tag}.csv').open())}
ranges=[];stop=0
for r in read('cover-ranges'):
    if r['model']!=model:continue
    i,j=int(r['first']),int(r['first'])+int(r['rows'])
    assert i==stop
    path=work/'ffn/embedding'/f"{model}-{r['offset']}-{r['stop']}.bf16"
    a=np.memmap(path,dtype='<u2',mode='r',shape=(j-i,n))
    assert sha(a)==r['sha256']
    ranges.append((i,j,a));stop=j
assert stop==v
def evaluate(key):
    data=np.load(home/f'{stamp}end{tag}-{key}.npz')
    original=np.load(cache/(key+'.quality.npz'))
    ids=data['ids'][1:]
    assert sha(data['ids'])==controls[key]['token_sha256'] and sha(data['ref'])==controls[key]['state_sha256']
    assert np.array_equal(ids,original['target'])
    x=data['ref'][:T].astype(float)
    x=x/np.sqrt(np.mean(x*x,axis=1,keepdims=True)+1e-6)*gain
    for arm in arms:assert sha(data[arm])==rows[key,arm]['h_sha256']
    h=np.stack([data[arm][:T] for arm in arms]).astype('<i8')
    assert (2*np.sum(h*h,axis=2)<n*(2*1024**2+2*1024+1)).all()
    y=h.reshape(-1,n)*bits(gain,10)
    lim=int(abs(y).max())*n
    Y=y.astype(float)
    total=np.zeros((1+len(arms),T))
    drift=total.copy();gold=np.full_like(total,np.nan)
    high=np.full_like(total,-np.inf);second=np.full(T,-np.inf)
    best=np.full_like(total,-1,dtype='<i4')
    ix=np.arange(T)
    for first,last,b in ranges:
        w=(b.astype('<u4')<<16).view('<f4').astype(float)
        W=bits(w,12)
        targets=ids-first
        live=ix[(0<=targets)&(targets<last-first)]
        ref=x@w.T
        assert lim*int(abs(W).max())+2**21<2**53
        raw=Y@W.astype(float).T
        index=(first//4096*47)%T
        for j in range(len(arms)):
            a=j*T+index
            assert np.array_equal(raw[a,::509],W[::509]@y[a])
        raw+=2**21;raw*=2.**-22
        np.floor(raw,out=raw);raw*=2.**-10
        p=np.exp(ref)
        for i,z in enumerate([ref,*raw.reshape(-1,T,last-first)]):
            assert -500<z.min() and z.max()<500
            gold[i,live]=z[live,targets[live]]
            total[i]+=(p if i==0 else np.exp(z)).sum(axis=1)
            if i:drift[i]+=np.einsum('ij,ij->i',p,ref-z)
            k=z.argmax(axis=1)
            peak=z[ix,k]
            if not i:
                z[ix,k]=-np.inf
                other=z.max(axis=1)
                z[ix,k]=peak
                second[:]=np.maximum(np.maximum(second,other),np.minimum(high[0],peak))
            sel=peak>high[i]
            high[i,sel]=peak[sel]
            best[i,sel]=first+k[sel]
    logz=np.log(total)
    L=logz-gold
    K=drift/total[0]+logz-logz[0]
    margin=high[0]-second
    assert (margin>=0).all() and (best>=0).all() and (best<v).all()
    assert np.isfinite(L).all() and L.min()>-1e-11 and np.isfinite(K).all() and K.min()>-1e-11
    def joint(k,a):
        delta=abs(original[k][0]-a[0]).max()
        assert delta<1e-10,(k,key,delta)
        return np.insert(a,1,original[k][-1],axis=0)
    assert abs(original['margin']-margin).max()<1e-10
    return dict(KL=joint('KL',K),nll=joint('nll',L),margin=margin,choice=joint('choice',best),target=ids)
metrics=[];pairs=[];pools=[]
def measure(key,pool):
    K,L,M,C,Z=[np.concatenate([r[k] for r in pool],axis=-1) for k in ('KL','nll','margin','choice','target')]
    base=C[0]==Z
    for j,arm in enumerate(policy):
        hit=C[j]==Z
        ch=C[j]!=C[0];delta=L[j]-L[0]
        metrics.append(dict(model=model,history=key,arm=arm,count=len(Z),KL=K[j].mean(),KL_p99=np.quantile(K[j],.99),
           KL_max=K[j].max(),nll=L[j].mean(),ppl=np.exp(L[j].mean()),delta_nll=delta.mean(),ppl_ratio=np.exp(delta.mean()),
           changed=ch.sum(),changed_tied=(C[j]!=C[1]).sum(),strong=((M>=.5)&ch).sum(),max_margin=M[ch].max(initial=0),
           hits=hit.sum(),gain=(hit&~base).sum(),loss=(base&~hit).sum(),winner_sha256=sha(C[j]),target_sha256=sha(Z)))
    rng=np.random.default_rng(346611)
    draws=rng.integers(0,len(pool),(20000,len(pool)))
    for i,j in itertools.combinations(range(len(policy)),2):
        for name,value in [('KL',K),('nll',L)]:
            diff=(value[j]-value[i]).reshape(-1,T).mean(axis=1)
            lo,hi=np.quantile(diff[draws].mean(axis=1),[.025,.975])
            pairs.append(dict(model=model,history=key,first=policy[i],second=policy[j],metric=name,delta=diff.mean(),
                lo=lo,hi=hi,improved=(diff<0).sum(),disagree=(C[j]!=C[i]).sum()))
with lzma.open(out/f'{stamp}positions{tag}.csv.xz','wt',preset=3) as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['history','position','target','margin']+[a+'_'+k for a in policy for k in ('choice','KL','nll')])
    for key in names:
        r=evaluate(key);pools.append(r)
        measure(key,[r])
        for i in range(T):
            w.writerow([key,i+1,r['target'][i],r['margin'][i]]+[r[k][j,i] for j in range(len(policy)) for k in ('choice','KL','nll')])
        print(model,key,metrics[-1]['KL'],metrics[-1]['changed'],flush=True)
for key,items in [('wiki',pools[:6]),('math',pools[6:]),('all',pools)]:measure(key,items)
save(stamp+'quality'+tag,metrics);save(stamp+'paired'+tag,pairs)
for r in metrics[-len(policy):]:print(r['arm'],r['KL'],r['changed'],r['hits'],r['ppl_ratio'])
