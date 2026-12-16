"""Tied g26 scores on public prefixes. Evaluate every target of the frozen panel."""
from pathlib import Path
import sys,json,csv
import numpy as np
import mlx.core as mx

folder=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(folder/'unit-reasoning'))
import rollout as g
from rollout import z,uc,run,work,out,sha
sys.path.insert(0,str(folder/'swiglu-quality'))
from report import save
mx.set_cache_limit(512<<20)
panel=work.parent/'answer-proof/fixed.json'
assert sha(panel.read_bytes())=='0d37d9075591d17a3be70bd4583e5e63c0386bf853fec6d78bbca31116ec80cc'
tasks=json.loads(panel.read_bytes())
cases={'g26':96,'drop128':96,'drop96':64,'echo128':96,'token128':96,'token96':64,
       'hash128':64,'position128':64}
local=np.array([int(r['local']) for r in uc.read('sink-quality/masks.csv') if r['mode']=='sink128'],bool).reshape(28,8)
assert local.sum()==128
S=32

def plan(ids,tag):
    # For testing, expand every group back onto its original tokens.
    t=len(ids)
    W=cases[tag]
    pos=np.arange(t,dtype=np.int32)
    if tag=='position128':code=pos%32
    elif tag=='hash128':code=np.array(ids)%32
    else:code=np.array(ids)
    dest=np.full((t,t),-1,np.int32)
    tail={}
    last={}
    seen=retained=full=t*(t+1)//2
    for i in range(t):
        dest[i,:i+1]=pos[:i+1]
        if tag=='g26' or i<S:continue
        last[code[i]]=i
        if i<S+W:continue
        old=slice(S,i+1-W)
        j=i-W
        tail[code[j]]=j
        if tag.startswith('drop'):dest[i,old]=-1
        elif tag=='echo128':dest[i,old]=[last[z] if last[z]>j else -1 for z in code[old]]
        else:dest[i,old]=[tail[z] for z in code[old]]
        seen-=j-S+1
        if not (tag.startswith('drop') or tag=='echo128'):seen+=len(tail)
        retained-=int(np.sum(dest[i,old]<0))
        assert np.max(dest[i])<=i
    kept=dest>=0
    assert retained==kept.sum() and np.all(kept[np.arange(t),np.arange(t)])
    assert sum(len(np.unique(row[row>=0])) for row in dest)==seen
    if tag in ('echo128','drop128','hash128','position128'):
        assert all(len(np.unique(row[row>=0]))<=128 for row in dest)
    return dest,dict(slots=192*full+256*seen,used=192*full+256*retained,
                     max_slots=max(len(np.unique(row[row>=0])) for row in dest))

def transpose(ids,tag,table):
    if tag not in ('hash128','position128','token128','token96','echo128'):return
    t,W=len(ids),cases[tag]
    pos=np.arange(t)
    key=pos%32 if tag=='position128' else np.array(ids)%(32 if tag=='hash128' else 1<<30)
    # Compare the actual per-source coefficients against the interval algorithm.
    rank={}
    col=np.zeros(t,dtype=int)
    nxt=np.full(t,t)
    last={}
    for j in range(S,t):
        b=key[j]
        col[j]=rank.setdefault(b,len(rank))
        if b in last:nxt[last[b]]=j
        last[b]=j
    rng=np.random.default_rng(3148+t)
    x,h=rng.integers(-256,257,(2,t),dtype=np.int64)
    P=np.r_[0,np.cumsum(x)]
    def read(l,r):return P[min(t,r)]-P[min(t,l)]
    def ring(r):return (r-S)%W
    echo=tag=='echo128'
    a,b=np.zeros((2,t),np.int64)
    for i in range(S+W,t):
        src=table[i,S:i+1-W]
        hs=h[(np.maximum(src,S)-S)%W] if echo else h[col[src]]
        b[S:i+1-W]+=x[i]*hs*(src>=0)
        r=np.unique(src[src>=0])
        if not echo:a[r]+=x[i]*h[col[r]]
    if echo:
        # Suffix of all later disjoint intervals and at most one overlap.
        sums={}
        tail=np.zeros(t,np.int64)
        for j in range(t-1,S-1,-1):
            coef=h[ring(j)]*read(j,min(j+W,nxt[j]))
            tail[j]=sums[key[j]]=sums.get(key[j],0)+coef
        latest={}
        for i in range(S,t):
            latest[key[i]]=i
            j=i-W
            if j<S:continue
            r=latest[key[j]]
            term=h[ring(r)]*read(i,min(r+W,nxt[r]))
            assert term+(tail[nxt[r]] if nxt[r]<t else 0)==b[j]
        assert not np.any(b[t-W:])
    else:
        for j in range(S,t):
            assert a[j]==h[col[j]]*read(j+W,nxt[j]+W)
            assert b[j]==h[col[j]]*read(j+W,t)

def diagnostic(scores,values,table,profiles):
    # Only the last row of each unmodified full g26 layer. Separate odd anchors.
    def mass(z):
        a=table[np.minimum(np.max(z,axis=1)[:,None]-z,len(table)-1)]
        a=np.where(z< -(1<<50),0,a)
        n=a.sum(1)
        q=np.maximum((n-2)//65535,1)
        for s in (1,2,4,8):q|=q>>s
        m=65536+(2*((n-65536+q-1)//(2*q))+1)*q
        return a/m[:,None],(m-n)/m
    p,d=mass(scores)
    base=np.einsum('ij,ijk->ik',p,values)+d[:,None]*values[:,-1]
    norms=float(np.sum(base**2))
    result={}
    for tag,dest in profiles.items():
        r=dest[-1]
        y,b=mass(np.where(r<0,-(1<<55),scores[:,r]))
        ids=np.where(r<0,np.arange(len(r)),r)
        count=np.bincount(ids,minlength=len(r))[ids]
        means=np.stack([np.bincount(ids,weights=row,minlength=len(r))[ids]/count for row in p])
        within=np.einsum('ij,ijk->ik',p-means,values)
        shift=np.einsum('ij,ijk->ik',means-y,values)+(d-b)[:,None]*values[:,-1]
        err=base-np.einsum('ij,ijk->ik',y,values)-b[:,None]*values[:,-1]
        assert np.allclose(within+shift,err,rtol=1e-9,atol=1e-7)
        result[tag]=np.array([norms,np.sum(within**2),np.sum(shift**2),np.sum(err**2)])
    return result

class Tied(z.Aligned):
    def attention_output(self,q,k,v,mask):
        i=self.layer
        self.layer+=1
        scores=z.qwen.dot(q,k,wide=True)
        if self.tag=='g26' and local[i].any():
            m=local[i]
            sv=np.array(scores[:,-1])[np.repeat(m,2)]
            val=np.repeat(np.array(v)[m],2,axis=0).astype(float)
            for tag,row in diagnostic(sv,val,self.table,self.profiles).items():
                self.components[tag]+=row
        use=self.member[i]
        ties=mx.take_along_axis(scores,self.cols,axis=2)
        score=mx.where(use,ties,scores)
        live=mask&(~use|self.kept)
        high=mx.max(mx.where(live,score,-(1<<62)),axis=2,keepdims=True)
        gap=mx.where(live,high-score,0)
        w=mx.where(live,self.exp[mx.minimum(gap,self.exp.size-1).astype(mx.int32)],0)
        mass=mx.sum(w.astype(mx.int64),axis=-1,keepdims=True)
        num=z.qwen.dot(w,v.transpose(0,2,1),wide=True)
        d=z.att.adjust(mass)
        self.gaps.append(mx.max(gap))
        return z.qwen.divide(num+d*mx.repeat(v,2,axis=0),mass+d)

def logp(x):return x-mx.logsumexp(x,axis=-1,keepdims=True)
def score(ref,y,seq):
    a,b=mx.argmax(ref,axis=1),mx.argmax(y,axis=1)
    top=mx.topk(ref,k=2,axis=1)
    high=mx.abs(top[:,0]-top[:,1])>=1
    loss=-y[mx.arange(len(seq)),mx.array(seq)]
    kl=mx.sum(mx.exp(ref)*(ref-y),axis=1)
    hit=mx.sum(b==mx.array(seq))
    f=mx.stack([hit,mx.sum(a!=b),mx.sum(high),mx.sum(high&(a!=b))])
    mx.eval(loss,kl,f,b)
    loss,kl=np.array(loss),np.array(kl)
    assert np.isfinite(loss+kl).all() and kl.min()>-.0001
    return dict(nll=loss.mean(dtype=float),kl=kl.mean(dtype=float),pred_sha256=sha(np.array(b).astype('<i4')),
                **dict(zip(['correct','changed','strong','strong_changed'],map(int,np.array(f)),strict=True)))

def report(rows):
    save(out/'items.csv',rows)
    data,paired=[],[]
    keys='kl nll correct changed strong_changed'.split()
    def series(tag,k):
        return np.array([float(r[k]) for r in rows if r['mode']==tag])
    n=series('g26','n')
    ix=np.random.default_rng(3148).integers(0,len(n),(30000,len(n)))
    denom=n[ix].sum(1)
    for tag in cases:
        def total(k):return series(tag,k).sum()
        row=dict(mode=tag,n=int(n.sum()),slots=int(total('slots')),used=int(total('used')),
                 max_slots=int(series(tag,'max_slots').max()),gap=int(series(tag,'gap').max()),
                 over=int(sum(series(tag,'gap')>=131072)))
        for k in keys:
            unit=series(tag,k)
            row[k]=(unit*n).sum()/n.sum() if k in ('kl','nll') else int(unit.sum())
        for k in ['within','shift','total']:row[k]=np.sqrt(total(k)/total('base_energy'))
        data.append(row)
        for ref in ('g26','drop128','drop96'):
            if ref==tag:continue
            r=dict(mode=tag,ref=ref)
            for k in keys:
                delta=(series(tag,k)-series(ref,k))*(n if k in ('kl','nll') else 100)
                l,h=np.percentile(delta[ix].sum(1)/denom,[2.5,97.5])
                r[k]=delta.sum()/n.sum()
                r[k+'_lo'],r[k+'_hi']=l,h
            paired.append(r)
    save(out/'summary.csv',data)
    save(out/'paired.csv',paired)
    print(len(n),[round(r['kl'],5) for r in data],flush=True)

if __name__=='__main__':
    m,fresh=g.build('g26')
    m.__class__=Tied
    m.member=mx.array(np.repeat(local,2,axis=1)[:,:,None,None])
    m.table=np.array(m.exp).astype(np.int64)
    base,init,_=run.build('base')
    pins=[r for r in uc.read('swiglu-quality/items.csv') if r['mode']=='g26']
    assert len(pins)==64
    rows=[]
    for i,(item,p,s) in enumerate(tasks):
        path=work/f'row-{i}.json'
        if not path.exists():
            ids=(p+s)[:-1]
            ref=logp(base(ids,init(),len(s)))
            mx.eval(ref)
            plans={tag:plan(ids,tag) for tag in cases}
            m.profiles={tag:z0[0] for tag,z0 in plans.items()}
            m.components={tag:np.zeros(4) for tag in cases}
            block=[]
            for tag,(dest,aux) in plans.items():
                transpose(ids,tag,dest)
                m.cols=mx.array(np.maximum(0,dest)[None])
                m.kept=mx.array((dest>=0)[None])
                m.layer,m.tag,m.gaps=0,tag,[]
                result=score(ref,logp(m(ids,fresh(),len(s))),s)
                assert m.layer==28
                if tag=='g26':
                    r=pins[i]
                    assert (int(r['item']),r['pred_sha256'])==(item,result['pred_sha256'])
                    assert abs(float(r['kl'])-result['kl'])<1e-6
                diag=dict(zip(['base_energy','within','shift','total'],m.components[tag],strict=True))
                block.append(dict(index=i,item=item,mode=tag,t=len(ids),n=len(s),gap=int(mx.max(mx.stack(m.gaps)).item()),**aux,**result,**diag))
            tmp=path.with_suffix('.part')
            tmp.write_text(json.dumps(block))
            tmp.replace(path)
            print('request',i,flush=True)
        block=json.loads(path.read_text())
        assert [r['mode'] for r in block]==list(cases) and all(r['item']==item for r in block)
        rows.extend(block)
        if i%8==7:report(rows)
