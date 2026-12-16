"""I0506. Public online replacements on the complete fixed r20 trajectories."""
from pathlib import Path
from functools import lru_cache
import gc, json, sys
import mlx.core as mx
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'common-quality'))
import normalize as cm
from normalize import work,out,sha,run,read,write
root=work.parent/'answer-proof/fixed.json'
assert sha(root.read_bytes())=='0d37d9075591d17a3be70bd4583e5e63c0386bf853fec6d78bbca31116ec80cc'
panel=json.loads(root.read_text())
assert len(panel)==64 and sum(len(s) for j,p,s in panel)==17375
assert sum(len(p+s)-1 for j,p,s in panel)==22956
ref0={(int(r['item']),r['mode']):r for r in read('swiglu-quality/items.csv')}
r20={int(r['item']):r for r in read('norm-history/items.csv') if r['family']=='r20' and r['rule']=='old'}
assert len(r20)==64
stamp=sha(Path(__file__).read_bytes())
kinds=('recent','prompt','digit','inputdigit')
modes=['full','sink128']+[kind+str(w) for w in (64,96) for kind in kinds]
def lp(y):return y-mx.logsumexp(y,axis=-1,keepdims=True)
def score(ref,y,s,control):
    a,b=mx.argmax(ref,axis=1),mx.argmax(y,axis=1)
    v=mx.topk(ref,k=2,axis=1)
    strong=mx.abs(v[:,0]-v[:,1])>=1
    loss=-y[mx.arange(len(s)),mx.array(s)]
    kl=mx.sum(mx.exp(ref)*(ref-y),axis=1)
    base_loss=-ref[mx.arange(len(s)),mx.array(s)]
    good=mx.array(s)==b
    same=(a==b)
    mx.eval(loss,kl,a,b,strong,same,good,base_loss)
    loss,kl,a,b,strong,same,good,base_loss=map(np.array,(loss,kl,a,b,strong,same,good,base_loss))
    assert np.isfinite(loss+kl).all() and kl.min()>-0.0001
    base_pred=sha(a.astype('<i4'))
    assert base_pred==control['pred_sha256']
    return dict(nll=float(loss.mean(dtype=float)),bf_nll=float(base_loss.mean(dtype=float)),
        kl=float(kl.mean(dtype=float)),kl_peak=float(kl.max()),strong=int(strong.sum()),
        changed=int((~same).sum()),strong_changed=int((strong&~same).sum()),correct=int(good.sum()),
        bf_correct=int((a==s).sum()),pred_sha256=sha(b.astype('<i4')))


@lru_cache(maxsize=None)
def number(token):return any(c in '0123456789' for c in run.tok.decode([token]))
def plan(ids,p,mode):
    t=len(ids)
    assert p>=32
    if mode=='full':B=32+t
    elif mode=='sink128':B=128
    else:B=p+int(mode[-2:])
    W=96 if mode=='sink128' else B-p
    assert B>=W+32
    policy=mode[:-2]
    score=lambda j:((j<p if policy=='prompt' else number(ids[j]) if policy=='digit' else
                       (j<p and number(ids[j])) if policy=='inputdigit' else False),j)
    lane=np.empty(t,dtype=np.int32)
    end=np.full(t,t,dtype=np.int32)
    slots=list(range(min(B,t)))
    kept=set()
    use=np.zeros((t,t),bool)
    for i in range(t):
        if i>=B:
            if i==B:kept.update(range(32,B-W))
            kept.add(i-W)
            drop=min(kept,key=score)
            kept.remove(drop)
            lane[i]=c=lane[drop]
            assert slots[c]==drop and end[drop]==t
            slots[c]=i
            end[drop]=i
        else:lane[i]=i
        use[i,slots[:i+1]]=True
        if i>=B and (i==B or i==t-1):
            extra=sorted(range(32,i-W+1),key=score,reverse=True)[:B-32-W]
            assert kept==set(extra)
    x=np.arange(t)
    assert np.array_equal(use,(x[:,None]>=x)&(x[:,None]<end))
    assert np.array_equal(use.sum(1),np.minimum(x+1,B))
    if mode=='sink128' or policy=='recent' or policy=='prompt':
        S=p if policy=='prompt' else 32
        assert np.array_equal(use,(x<=x[:,None])&((x<S)|(x+B-S>x[:,None])))
    # A public key and value both use this interval in the full rectangle.
    # Check that read against a dense mask for one exact signed example.
    a=(x*19%79)-28
    c=(lane.astype(np.int64)*31%71)-43
    b=(x*3%11)-7
    accum=np.cumsum(np.r_[0,a])
    assert a@use.astype(np.int64)@(b*c)==((accum[end]-accum[:-1])*c)@b
    u=min(t,B)
    active=192*t*(t+1)//2+256*(u*(u+1)//2+(t-u)*u)
    assert active==192*t*(t+1)//2+256*int(use.sum())
    def blocks(n):
        hi,rem=divmod(n,1<<21)
        lev=[21]*hi+[i for i in range(21) if rem>>i&1]
        return sum(16*(i*i+4*i+2) for i in lev),len(lev),n
    wire,total,trees=min((w,d,g) for k in range(22) for w,g,d in [blocks(((active+(1<<k)-1)>>k)<<k)] if d*100<=101*active)
    return mx.array(use)[None],dict(width=min(t,B),active=active,slack=total,trees=trees,
        bytes=wire,layout_sha256=sha(np.stack((lane,end)).astype('<i4')))

def report(rows):
    write(out/'items.csv',rows)
    stats=[]
    contrasts=[]
    records={tag:[r for r in rows if r['mode']==tag] for tag in modes}
    assert all([r['index'] for r in v]==list(range(64)) for v in records.values())
    n=np.array([r['targets'] for r in records['full']])
    ix=np.random.default_rng(3570).integers(0,64,(30000,64))
    denom=n[ix].sum(1)
    def values(tag,k):return np.array([r[k] for r in records[tag]])
    for tag,rr in records.items():
        d=dict(mode=tag,requests=len(rr),inputs=sum(r['inputs'] for r in rr),targets=int(n.sum()))
        for k in 'active slack trees bytes changed strong strong_changed correct'.split():
            d[k]=sum(r[k] for r in rr)
        for k in 'nll bf_nll kl'.split():d[k]=float(values(tag,k)@n/n.sum())
        d.update(gap=max(r['gap'] for r in rr),over=sum(r['gap']>=131072 for r in rr))
        stats.append(d)
        if tag in ('full','sink128'):continue
        ref='recent'+tag[-2:]
        if ref==tag:continue
        for k in ('active','slack','trees','bytes'):assert np.array_equal(values(tag,k),values(ref,k))
        pair=dict(mode=tag,control=ref)
        for k in 'kl nll changed strong_changed correct'.split():
            v=(values(tag,k)-values(ref,k))*(n if k in ('kl','nll') else 100)
            l,h=np.percentile(v[ix].sum(1)/denom,[2.5,97.5])
            pair[k]=v.sum()/n.sum()
            pair[k+'_lo'],pair[k+'_hi']=l,h
        contrasts.append(pair)
    write(out/'summary.csv',stats)
    write(out/'paired.csv',contrasts)

if __name__=='__main__':
    mx.set_cache_limit(512<<20)
    m,fresh,table=cm.make('r20')
    assert sha(table)=='06cf5d742eeced84c544adc7de9af9fc9edefeefb221c74fa3855df5ff94ec94'
    m.inspect=False
    m.skips=0
    mask=np.array([int(r['local']) for r in read('sink-quality/masks.csv') if r['mode']=='sink128'])
    assert len(mask)==224 and mask.sum()==128
    local=mx.array(np.repeat(mask.reshape(28,8),2,axis=1).astype(bool))[:,:,None,None]
    original=m.attention_output
    def masked(q,k,v,mask):
        return original(q,k,v,mask&(~local[m.calls%28]|m.keep))
    m.attention_output=masked
    base,init,_=run.build('base')
    rows=[]
    for i,(item,p,s) in enumerate(panel):
        seq=(p+s)[:-1]
        t,n=len(seq),len(s)
        path=work/f'{i}.json'
        part=[]
        if path.exists():
            d=json.loads(path.read_bytes())
            if d['source']==stamp:part=d['rows']
        if len(part)!=len(modes):
            ref=lp(base(seq,init(),n))
            mx.eval(ref)
            for mode in modes[len(part):]:
                m.keep,info=plan(seq,len(p),mode)
                outY=lp(m(seq,fresh(),n))
                mx.eval(outY)
                assert m.calls%28==0 and len(m.counters)==28
                gap=int(mx.max(mx.stack(m.counters)).item())
                m.counters.clear()
                row=dict(mode=mode,index=i,item=item,inputs=t,prompt=len(p),targets=n,gap=gap,**info)
                row.update(score(ref,outY,s,ref0[item,'base']))
                if mode=='full':
                    old=r20[item]
                    assert row['pred_sha256']==old['pred_sha256'] and gap==int(old['gap'])
                part.append(row)
                tmp=path.with_suffix('.partial')
                tmp.write_text(json.dumps(dict(source=stamp,rows=part)))
                tmp.replace(path)
            del ref,outY
            gc.collect()
        rows.extend(part)
        print(i+1,[round(r['kl'],6) for r in part],flush=True)
    report(rows)
