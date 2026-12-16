"""Freeze static KV groups, record verification inputs and score changed trajectories."""
import gc
import hashlib
import json
from pathlib import Path
import sys
import mlx.core as mx
import numpy as np
import pyarrow.parquet as pq

action=sys.argv.pop(1)
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'unit-calibration'))
import calibrate as uc
from calibrate import u,z,run,work,out,write,sha,read

cases=[('full',128,0),('m64',128,64),('m96',128,96),('sink128',128,128),
       ('m160',128,160),('s96',64,96),('s128',64,128),('shuffle',128,128)]

def model(width=128,local=None):
    m,fresh,c=u.make(26,8)
    rule=next(r for r in read('grid-transfer/labels.csv') if r['mode']=='g26')
    assert c['gain_digest']==rule['gain_digest'] and c['table_digest']==rule['table_digest']
    assert m.exp_shift+m.spec.stride==m.spec.uq+m.spec.uk and m.spec.adjust
    m.track=False
    m.__class__=Masked
    m.calls,m.phase_name,m.logs,m.archive,m.skips=0,'score',[],None,None
    m.span=width
    if local is None:local=np.zeros((28,8),bool)
    m.local=mx.array(np.repeat(local,2,axis=1)[:,:,None,None])
    return m,fresh

class Masked(z.Aligned):
    def attention_output(self,q,k,v,mask):
        l=self.calls%28
        self.calls+=1
        h,n,t=q.shape[0]//16,q.shape[1],k.shape[1]
        i=mx.arange(t-n,t)[None,:,None]
        j=mx.arange(t)[None,None,:]
        start=0 if self.skips is None else mx.repeat(self.skips,16)[:,None,None]
        scores=z.qwen.dot(q,k,wide=True)
        anchor=mx.repeat(v[:,-n:,:],2,axis=0)
        def output(active):
            high=mx.max(mx.where(active,scores,-(1<<62)),axis=-1,keepdims=True)
            gap=mx.where(active,high-scores,0)
            weight=mx.where(active,self.exp[mx.minimum(gap,self.exp.size-1).astype(mx.int32)],0)
            mass=mx.sum(weight.astype(mx.int64),axis=-1,keepdims=True)
            num=z.qwen.dot(weight,v.transpose(0,2,1),wide=True)
            d=z.att.adjust(mass)
            return z.qwen.divide(num+d*anchor,mass+d),gap
        def recent(b):
            return (j<start+b//4)|(j>i-3*b//4)
        if self.phase_name=='fit':
            base,_=output(mask)
            scores2=[]
            for b in (128,64):
                diff=output(mask&recent(b))[0].astype(mx.int64)-base
                scores2.append(mx.sum((diff*diff).reshape(8,-1),axis=1))
            a=mx.stack(scores2)
            mx.eval(base,a)
            self.logs.append(np.array(a))
            return base
        active=mask&(~mx.tile(self.local[l],(h,1,1))|recent(self.span))
        y,gap=output(active)
        if self.phase_name=='rollout':
            if self.skips is not None:
                self.logs.append(mx.max(gap.reshape(h,16,n,t),axis=(1,3)))
        else:
            peaks=mx.stack([mx.max(gap),mx.max(mx.abs(q)),mx.max(mx.abs(k)),mx.max(mx.abs(v)),
                            mx.max(mx.abs(y)),mx.sum(active.astype(mx.int64))])
            mx.eval(y,peaks)
            self.logs.append(np.array(peaks))
            if self.archive is not None:
                for name,x in zip('qkvy',(q,k[:,-n:,:],v[:,-n:,:],y),strict=True):
                    a=self.archive[name]
                    val=np.array(x)
                    assert np.array_equal(val,val.astype(a.dtype))
                    a[l,:,t-n:t]=val
        return y

def calibrate():
    token_ids=run.tok.encode("".join(pq.read_table(uc.val,columns=['text'])['text'].to_pylist()),
                              add_special_tokens=False,verbose=False)
    assert sha(np.array(token_ids,'<i4'))=='da29bc2443fb92e37ced9b6cf880fd971b49539d8b2723c6a0194d75abd63444'
    m,fresh=model()
    m.phase_name='fit'
    total=np.zeros((2,28,8),dtype=np.int64)
    for off,n in uc.validation:
        run.prefill(m,fresh(),token_ids[off:off+n],1)
        a=np.stack(m.logs).reshape(n//128,28,2,8)
        total+=a.sum(0).transpose(1,0,2)*(2048//n)
        m.logs.clear()
        print('fit',off,n,flush=True)
    masks=[]
    for tag,b,count in cases:
        rank=np.argsort(total[int(b==64)].flatten(),kind='stable')
        if tag=='shuffle':rank=np.random.default_rng(3018).permutation(224)
        order=np.argsort(rank)
        for p in range(224):
            masks.append(dict(mode=tag,width=b,layer=p//8,group=p%8,rank=int(order[p]),
                  local=int(order[p]<count),score=total[int(b==64),p//8,p%8]))
    write(out/'masks.csv',masks)

def selected(tag):
    _,b,count=next(t for t in cases if t[0]==tag)
    subset=[r for r in read('sink-quality/masks.csv') if r['mode']==tag]
    assert [(int(r['layer']),int(r['group'])) for r in subset]==list(np.ndindex(28,8))
    local=np.array([int(r['local']) for r in subset],bool).reshape(28,8)
    assert local.sum()==count
    return model(b,local)+(local,)

def fixture(m,local,tag):
    path=work/tag
    path.mkdir(exist_ok=True)
    (path/'mask').write_bytes(local.astype('u1').tobytes())
    np.pad(np.array(m.exp,dtype='<i4'),(0,131072-m.exp.size)).tofile(path/'e')
    m.archive={k:np.memmap(path/k,mode='w+',dtype='<i2' if k in 'qk' else '<i4',
                 shape=(28,16 if k in 'qy' else 8,1024,128)) for k in 'qkvy'}

def digest(tag):
    stats=[]
    for name in ['mask','e',*'qkvy']:
        f=work/tag/name
        with f.open('rb') as h:
            stats.append(dict(mode=tag,name=name,bytes=f.stat().st_size,
                         sha256=hashlib.file_digest(h,'sha256').hexdigest()))
    return stats

def test(tag,b,count):
    m,fresh,local=selected(tag)
    tests=[]
    hashes=[]
    reference=[r for r in read('grid-transfer/test.csv') if r['mode']=='g26']
    for (off,n),baseline in zip(uc.test,reference,strict=True):
        assert (off,n)==(int(baseline['offset']),int(baseline['length']))
        if off==100000 and tag in ('full','sink128'):
            fixture(m,local,tag)
        row=run.score(m,fresh,tag,off,n)
        if tag=='full':
            assert row['prediction_sha256']==baseline['prediction_sha256']
            assert abs(row['kl']-float(baseline['kl']))<1e-6
        a=np.stack(m.logs)
        assert a.shape==(n//128*28,6)
        m.logs.clear()
        pairs=int(a[:,5].sum())
        assert pairs==(448-count*2)*n*(n+1)//2+count*2*(n*b-b*(b-1)//2)
        row.update(dict(zip(['gap','q','k','v','y'],map(int,a[:,:5].max(0)),strict=True)),
                 live=pairs,mask_sha256=sha(local.astype('u1')))
        tests.append(row)
        if m.archive is not None:
            for arr in m.archive.values():arr.flush()
            m.archive=None
            hashes.extend(digest(tag))
            print('fixture',tag,row,flush=True)
    return tests,hashes

def panel():
    if not (out/'masks.csv').exists():calibrate()
    run.work=work.parent/'grid-holdout'
    allrows,summary,hashed,paired=[],[],[],[]
    rng=np.random.default_rng(3018)
    samples=np.hstack([rng.integers(0,8,(30000,8))*3+i for i in range(3)])
    controls={}
    for tag,b,count in cases:
        f=work/(tag+'.json')
        if not f.exists():f.write_text(json.dumps(test(tag,b,count)))
        rows,hashes=json.loads(f.read_text())
        allrows.extend(rows)
        hashed.extend(hashes)
        def col(key):return np.array([r[key] for r in rows])
        view=dict(mode=tag,width=b,local=count*2,kl=col('kl').mean(),nll=col('nll').mean())
        view.update({k:col(k).sum() for k in ('changed','strong','strong_changed','correct','live')})
        view.update({k:col(k).max() for k in ('gap','q','k','v','y')})
        summary.append(view)
        series={k:col(k) for k in ['kl','nll','changed','correct']}
        for other,s in controls.items():
            for k,x in series.items():
                d=x-s[k]
                lo,hi=np.percentile(d[samples].mean(1),[2.5,97.5])
                paired.append(dict(mode=tag,reference=other,key=k,delta=d.mean(),lo=lo,hi=hi))
        if tag in ('full','sink128'):controls[tag]=series
        for name,table in zip(['test','summary','fixtures','paired'],[allrows,summary,hashed,paired],strict=True):
            if table:write(out/(name+'.csv'),table)
        print(view,flush=True)
        gc.collect()
        mx.clear_cache()

def rollout():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'unit-reasoning'))
    import rollout as g
    tag='sink128'
    m,fresh,_=selected(tag)
    m.phase_name='rollout'
    original=g.batched
    def wrapped(m,inputs,cache,start,skip,rope):
        m.skips=skip
        y=original(m,inputs,cache,start,skip,rope)
        m.skips=None
        assert len(m.logs)==28
        peak=mx.max(mx.stack(m.logs),axis=0)
        mx.async_eval(peak,y)
        m.logs.clear()
        peaks.append(peak)
        return y
    g.batched=wrapped
    tasks=g.items()
    key=sha(json.dumps(tasks).encode())
    seqs,ref,gaps=[],[],[]
    for i in range(0,256,g.batch):
        group=tasks[i:i+g.batch]
        signature,b=json.loads((work.parent/'unit-reasoning'/f'base-{i}.json').read_text())
        assert key==signature
        ref.extend(b)
        dest=work/f'generated-{i}.json'
        if not dest.exists():
            peaks=[]
            x=g.rollout(tag,m,fresh,group,i==0)
            gap=np.concatenate([np.array(p) for p in peaks],axis=1)
            assert gap.shape[1]==max(len(t[-1]) for t in group)+len(peaks)-1
            measured=[int(v[-(len(peaks)-1+len(t[-1])):][:len(t[-1])+len(seq)-1].max())
                      for v,t,seq in zip(gap,group,x,strict=True)]
            dest.write_text(json.dumps([key,x,measured]))
        sig,x,peak=json.loads(dest.read_text())
        assert sig==key
        gaps.extend(peak)
        seqs.extend(x)
        print(i+g.batch,max(gaps),flush=True)
    rows=g.stats(tag,tasks,seqs,ref)
    write(out/'items.csv',rows)
    write(out/'generation-gaps.csv',[dict(item=t[0],max_gap=v) for t,v in zip(tasks,gaps,strict=True)])
    print({k:sum(r[k] for r in rows) for k in ['correct','last','stop','boxed','generated']})

if __name__=='__main__':
    {'panel':panel,'rollout':rollout}[action]()
