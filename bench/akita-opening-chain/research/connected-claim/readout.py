"""I0559. Replay all policy choices, regardless of the first disagreement."""
from pathlib import Path
import gc, hashlib, json, math, struct, sys
import numpy as np
folder=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(folder/'short-prefix'))
import generate as f
from generate import mx,g,work,out,sha,write,read
data=work.parent/'connected-claim'
data.mkdir(exist_ok=True)
B=1<<20
V=151936

def noise(ids,item,j):
    keys=[struct.pack('<4I',2979,item,j,int(i)) for i in ids]
    w=[int.from_bytes(hashlib.sha256(a).digest()[:8],'little')>>12 for a in keys]
    return np.array([-math.log(-math.log((v+.5)/2**52)) for v in w])

def certificate(ids,z,next0,item,j):
    # Integer z in descending order with the smaller token ID first.
    low=(z-z[0])/1024/.7
    p=np.exp(low)
    c=np.cumsum(p)
    noisy=low+noise(ids,item,j)
    ranks=np.maximum.accumulate(np.where(np.r_[True,noisy[1:]>np.maximum.accumulate(noisy)[:-1]],np.arange(20),0))
    def pivot(w):return min(20,1+int(np.searchsorted(c,.8*w.sum())))
    exact=pivot(p)
    pred=int(ids[ranks[exact-1]])
    assert pred==g.sample(ids,z/1024,item,j,2979)
    ms=[0]*4
    for m in range(1,21):
        u=z[m-1]
        v=z[m] if m<20 else next0
        def upper(a):
            y=p.copy()
            y[m:]=np.exp((a-z[0])/1024/.7)
            return pivot(y)
        small=p.copy()
        small[m:]=0.
        a=pivot(small)
        def ok(k):return k<=m and ranks[a-1]==ranks[k-1]
        hi=upper(u)
        tight=upper(v)
        assert a<=exact<=tight<=hi
        options=[a==hi and hi<=m,ok(hi),a==tight and tight<=m,ok(tight)]
        for l,b in enumerate(options):
            if b and not ms[l]:ms[l]=m
        if ms[3]==m:
            # Prefix-only verifier. The outsider maximum is used to count
            # honest feasible prefixes, never as an input to this search.
            lo=int(z[0])-1048576
            end=int(u)+1
            assert ok(upper(lo))
            while lo+1<end:
                mid=(lo+end)//2
                if ok(upper(mid)):lo=mid
                else:end=mid
            assert lo>=v and ok(upper(lo)) and (lo==u or not ok(upper(lo+1)))
            ceiling=lo
            left,right=a,upper(lo)
        if min(ms):break
    assert 1<=ms[3]<=ms[1]<=ms[0]<=20 and ms[3]<=ms[2]<=ms[0]
    return pred,exact,*ms,ceiling,left,right

def task_sequences():
    streams={}
    grades=[x for x in read('short-prefix/items.csv') if x['mode']==f.tag]
    for start in range(0,len(f.tasks),g.batch):
        key,tag,seqs,gaps=json.loads((work/f'{f.tag}-{start}.json').read_bytes())
        assert key==f.key and tag==f.tag
        for rec,seq,x in zip(f.tasks[start:start+g.batch],seqs,grades[start:start+g.batch],strict=True):
            assert int(x['item'])==rec[0] and sha(np.array(seq,'<i4'))==x['token_sha256']
            streams[rec[0]]=(rec[-1],seq)
    return streams

def heads(m,h,y):
    # Independently check the rounded projection against the raw integer
    # for the entire vocabulary. Read back all leaders and the first outsider.
    leaders,scores,tail=[],[],[]
    for l in range(0,len(h),48):
        w=h[l:l+48]*m.weights['model.norm.weight']
        raw=f.dot(w,m.emb)
        Y=y[l:l+48]
        z=(raw+B//2)>>20
        assert z.shape==Y.shape and Y.shape[1]==V
        assert bool(mx.all(z==Y*1024)) and int(mx.max(mx.abs(z)))<(1<<24)
        i,v=g.top20(Y)
        t=np.arange(len(v))
        u=mx.array(i.astype(np.int32))
        s=mx.array(t[:,None].astype(np.int32))
        a=mx.take_along_axis(raw,u,axis=1)
        z=z.astype(mx.int32)
        z[s,u]=-(1<<30)
        mx.eval(a,z)
        lead=np.array(a)
        score=(v*1024).astype(np.int64)
        assert np.array_equal((lead+B//2)//B,score)
        y0=mx.argmax(z,axis=1)
        outside=np.array(mx.max(z,axis=1))
        outsider=np.array(y0)
        values=np.column_stack((score,outside))
        indices=np.column_stack((i,outsider))
        assert np.all((np.diff(values)<0)|((np.diff(values)==0)&(np.diff(indices.astype(np.int64))>0)))
        assert np.min(np.diff(np.sort(indices.astype(np.int64))))>0
        leaders.append(i)
        scores.append(score)
        tail.append(outside)
    return [np.concatenate(v) for v in (leaders,scores,tail)]

if __name__=='__main__':
    histories=task_sequences()
    m=f.build()
    rope=m.rope_tables
    direction=f.direction
    last=[]
    def record(x,b):
        y,c=direction(x,b)
        last[:]=[y]
        return y,c
    f.direction=record
    rows=[]
    modes=['pivot','decision','pivot_cap','decision_cap']
    stats=[]
    for nr,((item,p,s),orig,ref) in enumerate(zip(f.fixed,read('answer-proof/fixed.csv'),read('short-prefix/fixed.csv'),strict=True)):
        seq=(p+s)[:-1]
        n=len(s)
        assert int(orig['item'])==item==int(ref['item'])
        assert s[-1] in g.stops and not set(s[:-1]).intersection(g.stops)
        for name,a in zip(('prompt','response','input'),(p,s,seq)):
            assert sha(np.array(a,'<i4'))==orig[name+'_sha256']
        prompt,generated=histories[item]
        assert prompt==p
        sig=hashlib.sha256()
        y,e,a=f.forward(m,mx.array([seq]),[f.BatchKVCache([0]) for _ in range(28)],0,mx.array([0]),rope,n,sig)
        mx.eval(y,e,a)
        assert sig.hexdigest()==ref['digest'] and int(e[5])==0 and int(mx.max(a))==int(ref['gap'])
        h=last[-1][-n:]
        ids,z,v=heads(m,h,y)
        assert sha(np.array(ids[:,0],'<i4'))==ref['pred_sha256']
        policy=np.array([certificate(i,b,u,item,j) for j,(i,b,u) in enumerate(zip(ids,z,v,strict=True))],dtype='<i4')
        res=policy[:,0]
        bad=np.flatnonzero(res!=s)
        first=int(bad[0]) if len(bad) else n
        assert generated[:first]==s[:first]
        if first<n:assert int(res[first])==generated[first]!=s[first]
        else:assert generated==s
        assert (first==n)==(s==generated)
        itemrow=dict(item=item,inputs=len(seq),targets=n,greedy_mismatch=int((ids[:,0]!=s).sum()),
                     policy_mismatch=len(bad),first_or_end=first,accepted=int(first==n),
                     membership_miss=int((~(ids==np.array(s)[:,None]).any(1)).sum()),
                     outside_nucleus=int((~((ids==np.array(s)[:,None])&(np.arange(20)<policy[:,1:2])).any(1)).sum()),
                     cutoff_ties=int((v==z[:,-1]).sum()),unfixed_pivots=int((policy[:,7]!=policy[:,8]).sum()),
                     strict_caps=int((policy[:,6]<z[np.arange(n),policy[:,5]-1]).sum()),
                     nucleus=int(policy[:,1].sum()),policy_sha256=sha(res.copy()),bitmap_sha256=sha((res!=s).astype('u1')),
                     leaders_sha256=sha(np.stack([ids,z],axis=2).astype('<i4')),certificate_sha256=sha(policy))
        for j,mode in enumerate(modes,2):itemrow[mode]=int(policy[:,j].sum())
        rows.append(itemrow)
        stats.append(policy)
        np.savez(data/f'row-{nr}.npz',h=np.array(h,dtype='<i4'),ids=ids.astype('<i4'),z=z.astype('<i4'),next0=v.astype('<i4'),policy=policy)
        if nr%8==7:
            print('checked',nr+1,sum(x['policy_mismatch'] for x in rows),flush=True)
            mx.clear_cache()
            gc.collect()
    write(out/'items.csv',rows)
    totals={k:sum(r[k] for r in rows) for k in rows[0] if not k.endswith('sha256') and k!='item'}
    assert totals['targets']==17375 and totals['greedy_mismatch']==841 and totals['accepted']==3
    print(totals)
    write(out/'summary.csv',[totals])
    t=np.concatenate(stats)
    write(out/'prefix.csv',[dict(size=m,**{k:int((t[:,i]==m).sum()) for i,k in enumerate(['nucleus']+modes,1)}) for m in range(1,21)])
