"""I0426. Fit a finite set of direct score units using only validation prefixes."""
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from fractions import Fraction
from pathlib import Path
import csv, gc, hashlib, json, math, sys
import numpy as np
import pyarrow.parquet as pq
import mlx.core as mx
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'grid-scale'))
import units as u
from units import z,run,work,out,write,data

validation=[(16000+20000*i,512<<(i%3)) for i in range(12)]
test=[(92000+8000*i,512<<(i%3)) for i in range(24)]
test_tokens=run.tokens
val=work.parent/'grid-operators/validation.parquet'
assert hashlib.sha256(val.read_bytes()).hexdigest()=='204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c'
staging=work.parent/'grid-operators'
def sha(z):return hashlib.sha256(z).hexdigest()
def read(p):return list(csv.DictReader((data/p).open()))

class Many(z.Aligned):
    def attention_output(self,q,k,v,mask):
        scores=z.qwen.dot(q,k,wide=True)
        high=mx.max(mx.where(mask,scores,-(1<<62)),axis=-1,keepdims=True)
        gap=mx.where(mask,high-scores,0)
        l=len(self.stats)%28
        idx=mx.minimum(gap,self.width_code-1).astype(mx.int32)+self.base[l]
        e=mx.where(mask,self.exp[idx],0)
        mass=mx.sum(e.astype(mx.int64),axis=-1,keepdims=True)
        num=z.qwen.dot(e,v.transpose(0,2,1),wide=True)
        d=z.att.adjust(mass)
        anchor=mx.repeat(v[:,-q.shape[1]:,:],self.heads//self.groups,axis=0)
        y=z.qwen.divide(num+d*anchor,mass+d)
        big=gap.reshape(8,-1)
        t=[mx.max(big,axis=1),mx.max(mx.abs(high).reshape(8,-1),axis=1),
           mx.max(mx.abs(q).reshape(8,-1),axis=1),mx.max(mx.abs(k).reshape(8,-1),axis=1),
           mx.sum(big>=65536,axis=1),mx.sum(big>=131072,axis=1),
           mx.max(mx.where(big<65536,big,0),axis=1),mx.max(mx.where(big<131072,big,0),axis=1)]
        tr=mx.stack([r.astype(mx.int64) for r in t],axis=1)
        mx.eval(tr,y)
        self.stats.append(tr)
        return y

def build(A,h,P):
    m,fresh=z.make(replace(z.arms['s77'],phase=P),False)
    m.stats=[]
    m.__class__=Many
    raw=mx.load(str(run.root/'model.safetensors'))
    def name(l,j):return f"model.layers.{l}.self_attn.{'qk'[j]}_norm.weight"
    w=np.array([[np.array(raw[name(l,j)].astype(mx.float32)) for j in range(2)]
                for l in range(28)],float).reshape(28,2,2,64)
    a,b=np.linalg.norm(w[:,0],axis=1),np.linalg.norm(w[:,1],axis=1)
    r=np.sqrt(b/a)
    gamma=A/16
    # One query/key pair of gain vectors per KV group.
    G=np.floor((w[:,None]*(256*gamma[:,:,None,None,None]))*
               np.stack([r,1/r],axis=1)[:,None,:,None,:]+.5).reshape(28,8,2,128)
    assert abs(G).max()<=32767
    G=G.astype('<i2')
    for l in range(28):
        for j in range(2):
            m.weights[name(l,j)]=mx.array(np.repeat(G[l,:,j],2-j,axis=0).astype(np.int32))
    m.width_code=1<<h
    Aflat,inds=np.unique(A,return_inverse=True)
    table=np.floor(65536*np.exp(-np.arange(1<<h)[None,:]/
          (64*math.sqrt(128)*(Aflat[:,None]/16)**2))+.5).astype('<i4')
    assert (table[:,-1]==0).all() and (table[:,0]==65536).all() and (np.diff(table)<=0).all()
    m.exp=mx.array(table.flatten())
    m.base=mx.array((np.repeat(inds.reshape(28,8),2,axis=1)<<h).astype(np.int32)[:,:,None,None])
    T={int(n):int(np.count_nonzero(tab)) for n,tab in zip(Aflat,table,strict=True)}
    meta=[dict(n=int(n),T=T[n],table=sha(row)) for n,row in zip(Aflat,table,strict=True)]
    if np.all(A==32):
        key=next(r for r in read('grid-scale/labels.csv') if r['mode']=='g32')
        assert sha(G[:,0].tobytes())==key['gain_digest']
        assert sha(table[0,:65536])==key['table_digest']
    return m,fresh,meta,dict(gains=sha(G),qmax=int(abs(G[:,:,0]).max()),kmax=int(abs(G[:,:,1]).max()))

def run_arm(tag,A,h,p,windows):
    m,fresh,meta,cap=build(A,h,p)
    scores,track=[],[]
    for off,n in windows:
        scores.append(run.score(m,fresh,tag,off,n))
        a=np.stack([np.array(x) for x in m.stats]).reshape(n//128,28,8,8)
        m.stats.clear()
        peaks=a[:,:,:,:4].max(0)
        counts=a[:,:,:,4:6].sum(0)
        below=a[:,:,:,6:].max(0)
        for l,g in np.ndindex(A.shape):
            gap,row,q,k=map(int,peaks[l,g])
            ge16,ge17=map(int,counts[l,g])
            track.append(dict(mode=tag,offset=off,length=n,layer=l,group=g,n=int(A[l,g]),
                              gap=gap,row_max=row,q=q,k=k,ge65536=ge16,ge131072=ge17,low65536=int(below[l,g,0]),
                              low131072=int(below[l,g,1])))
    return scores,track,meta,cap

def cached(tag,A,h,p,windows):
    f=work/('uc-'+tag+'.json')
    key=sha(A.astype('<i4').tobytes()+bytes([h,p]))
    if not f.exists():
        f.write_text(json.dumps([key,run_arm(tag,A,h,p,windows)]))
    cache,items=json.loads(f.read_text())
    assert cache==key
    gc.collect()
    mx.clear_cache()
    return items

def fit(peak,h,level,budget=6):
    G=peak if level=='group' else np.broadcast_to(peak.max(1,keepdims=True),peak.shape)
    caps=np.array([min({16:44,17:60}[h],math.isqrt(((1<<h)*95*32**2)//(100*int(g))))
                   for g in G.flat]).reshape(G.shape)
    assert caps.min()>0
    freq=Counter(caps.flat)
    vals=sorted(map(int,freq))
    @lru_cache(None)
    def best(i,k):
        if i==len(vals):return Fraction(0),()
        n=vals[i]
        if k==1:return Fraction(sum(freq[v] for v in vals[i:]),n*n),(n,)
        candidates=[]
        mass=0
        for j in range(i,len(vals)):
            mass+=freq[vals[j]]
            v,seq=best(j+1,k-1)
            candidates.append((Fraction(mass,n*n)+v,(n,)+seq))
        return min(candidates)
    cost,units=best(0,budget)
    plan=np.array([max(n for n in units if n<=b) for b in caps.flat]).reshape(G.shape)
    assert sum(Fraction(1,int(n)**2) for n in plan.flat)==cost
    return plan,caps

def main():
    run.tokens=run.tok.encode("".join(pq.read_table(val,columns=['text'])['text'].to_pylist()),
                              add_special_tokens=False,verbose=False)
    assert sha(np.array(run.tokens,'<i4'))=='da29bc2443fb92e37ced9b6cf880fd971b49539d8b2723c6a0194d75abd63444'
    run.work=staging
    s,t,_,_=cached('g32',np.full((28,8),32),17,8,validation)
    control=[r for r in read('grid-scale/validation.csv') if r['mode']=='g32']
    assert all(r['prediction_sha256']==b['prediction_sha256'] and abs(r['kl']-float(b['kl']))<1e-7
               for r,b in zip(s,control,strict=True))
    peak=np.array([r['gap'] for r in t]).reshape(12,28,8).max(0)
    assert peak.max()==179073 and sum(r['ge65536'] for r in t)==35808695
    write(out/'calibration.csv',t)
    fixed={}
    placements=[]
    for level,h,p in [('layer',16,8),('group',16,8),('layer',17,8),('group',17,8),('group',17,10)]:
        tag=level+str(h)+('p10' if p==10 else '')
        A,caps=fit(peak,h,level)
        fixed[tag]=A,h,p
        for l,g in np.ndindex(A.shape):
            placements.append(dict(mode=tag,layer=l,group=g,gap=peak[l,g],cap=caps[l,g],n=A[l,g]))
        print('plan',tag,sorted(Counter(map(int,A.flat)).items()),flush=True)
    write(out/'placement.csv',placements)
    run.tokens=test_tokens
    run.work=work
    prev=read('grid-transfer/test.csv')+read('grid-holdout/test.csv')
    refs=['base','shaped10','g19','g26','g32','g40']
    controls={k:[r for r in prev if r['mode']==k] for k in refs}
    rng=np.random.default_rng(2972)
    idx=np.hstack([3*rng.integers(0,8,(30000,8))+i for i in range(3)])
    summary,full,trace,tables,paired=[],[],[],[],[]
    for tag,(A,h,p) in fixed.items():
        s,t,m,c=cached(tag,A,h,p,test)
        controls[tag]=s
        full.extend(s)
        trace.extend(t)
        tables.extend(dict(mode=tag,**r) for r in m)
        row=dict(mode=tag,bits=h,phase=p,units=len(m),nmin=A.min(),nmax=A.max(),
                 avg_step2=np.mean((16/A)**2),**c,kl=np.mean([r['kl'] for r in s]),
                 nll=np.mean([r['nll'] for r in s]))
        row.update({k:sum(r[k] for r in s) for k in ('changed','strong','strong_changed','correct')})
        row.update({k:max(r[k] for r in t) for k in ('gap','row_max','q','k')})
        row.update({k:sum(r[k] for r in t) for k in ('ge65536','ge131072')})
        summary.append(row)
        for ref,cont in controls.items():
            if ref==tag:continue
            assert [(int(r['offset']),int(r['length'])) for r in cont]==test
            for k in ('kl','nll','changed','correct'):
                d=np.array([a[k]-float(b[k]) for a,b in zip(s,cont,strict=True)])
                lo,hi=np.percentile(d[idx].mean(1),[2.5,97.5])
                paired.append(dict(mode=tag,ref=ref,key=k,delta=d.mean(),lo=lo,hi=hi,
                              below=int((d<0).sum()),above=int((d>0).sum())))
        for k,x in [('test',full),('trace',trace),('labels',tables),('summary',summary),('paired',paired)]:
            write(out/(k+'.csv'),x)
        print(tag,row['kl'],row['changed'],row['strong_changed'],row['gap'],
              row['ge65536'],row['ge131072'],flush=True)

if __name__=='__main__':main()
