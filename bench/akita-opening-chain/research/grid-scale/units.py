"""I0425. Restore non-dyadic Q/K units in the discrete exponential."""
import csv, gc, hashlib, json, math, sys
from dataclasses import replace
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import mlx.core as mx

here=Path(__file__).resolve()
sys.path.insert(0,str(here.parents[1]/'grid-aligned'))
import aligned as z
from aligned import run,work,out,write
data=here.parents[2]/'results'
settings={f'g{i}':(i,8) for i in (16,18,19,20,22,24,28,32,40)}
settings.update(g19p10=(19,10),g32p10=(32,10))

def make(i,phase):
    c=replace(z.arms['s77'],phase=phase)
    m,fresh=z.make(c)
    gamma=i/16
    raw=mx.load(str(run.root/'model.safetensors'))
    def name(layer,j):
        return f"model.layers.{layer}.self_attn.{'qk'[j]}_norm.weight"
    g=np.array([[np.array(raw[name(l,j)].astype(mx.float32)) for j in range(2)]
                for l in range(28)],float).reshape(28,2,2,64)
    a,b=np.linalg.norm(g[:,0],axis=1),np.linalg.norm(g[:,1],axis=1)
    ratio=np.sqrt(b/a)
    w=np.floor(g*(256*gamma)*np.stack([ratio,1/ratio],axis=1)[:,:,None,:]+.5).reshape(28,2,128)
    assert np.max(abs(w))<=32767
    w=w.astype('<i2')
    for l in range(28):
        for j in range(2):
            m.weights[name(l,j)]=mx.array(w[l,j].astype(np.int32))
    codes=np.floor(np.exp(-np.arange(65536)/(64*math.sqrt(128)*gamma**2))*65536+.5).astype('<i4')
    assert codes[0]==65536 and codes[-1]==0 and (np.diff(codes)<=0).all()
    T=int(np.count_nonzero(codes))
    m.exp_shift=c.q+c.k
    m.exp=mx.array(codes[:T+1])
    assert m.spec.stride==0
    label=dict(gamma=gamma,phase=phase,gain_digest=hashlib.sha256(w).hexdigest(),
               table_digest=hashlib.sha256(codes).hexdigest(),first_zero=T,
               period=65536-T,qmax=int(abs(w[:,0]).max()),kmax=int(abs(w[:,1]).max()))
    return m,fresh,label

def evaluate(tag,windows):
    m,fresh,c=make(*settings[tag])
    s,t=[],[]
    for off,n in windows:
        s.append(run.score(m,fresh,tag,off,n))
        t.append(z.measure(m,tag,off,n))
    return dict(mode=tag,**c),s,t

def run_all():
    valid=work/'validation.parquet'
    assert hashlib.sha256(valid.read_bytes()).hexdigest()=='204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c'
    run.tokens=run.tok.encode("".join(pq.read_table(valid,columns=['text'])['text'].to_pylist()),
                              add_special_tokens=False,verbose=False)
    assert hashlib.sha256(np.array(run.tokens,"<i4")).hexdigest()=='da29bc2443fb92e37ced9b6cf880fd971b49539d8b2723c6a0194d75abd63444'
    windows=[(16000+20000*i,512<<(i%3)) for i in range(12)]
    control=[r for r in csv.DictReader((data/'grid-balance/validation.csv').open()) if r['mode']=='b77']
    assert [(int(r['offset']),int(r['length'])) for r in control]==windows
    gold=next(r['sha256'] for r in csv.DictReader((data/'grid-balance/gains.csv').open()) if r['mode']=='b77')
    samples=np.random.default_rng(2959).integers(0,12,(30000,12))
    records,scores,trace,labels=[],[],[],[]
    for tag in settings:
        file=work/('scale-'+tag+'.json')
        if not file.exists():
            file.write_text(json.dumps(evaluate(tag,windows)))
        c,s,t=json.loads(file.read_text())
        if tag=='g16':
            assert c['gain_digest']==gold
        labels.append(c)
        scores.extend(s)
        trace.extend(t)
        d=np.array([a['kl']-float(b['kl']) for a,b in zip(s,control,strict=True)])
        lo,hi=np.percentile(d[samples].mean(1),[2.5,97.5])
        row=dict(mode=tag,kl=np.mean([r['kl'] for r in s]),delta=d.mean(),lo=lo,hi=hi,
                 wins=int((d<0).sum()),nll=np.mean([r['nll'] for r in s]))
        row.update({k:sum(r[k] for r in s) for k in ('changed','strong_changed','correct')})
        row.update({k:sum(r[k] for r in t) for k in ('pairs','over16','over20','positive')})
        row['gap_peak']=max(r['gap_peak'] for r in t)
        row['max_class']=max(0,(row['gap_peak']-c['first_zero'])//c['period'])
        records.append(row)
        write(out/'labels.csv',labels)
        write(out/'summary.csv',records)
        write(out/'validation.csv',scores)
        write(out/'trace.csv',trace)
        print(tag,round(row['kl'],9),row['changed'],row['gap_peak'],row['over16'],
              c['first_zero'],row['max_class'],flush=True)
        gc.collect()
        mx.clear_cache()
if __name__=='__main__':
    run_all()
