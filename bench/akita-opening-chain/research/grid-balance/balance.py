"""I0418. Test reciprocal gain fits and a pair-norm balancing rule."""
import csv, gc, hashlib, json, sys
from dataclasses import replace
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import mlx.core as mx

here=Path(__file__).resolve()
sys.path.insert(0,str(here.parents[1]/'grid-aligned'))
import aligned as z
from aligned import run,work,out,att,write

data=here.parents[2]/'results'
valid=work/'validation.parquet'
assert hashlib.sha256(valid.read_bytes()).hexdigest()=='204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c'
run.tokens=run.tok.encode("".join(pq.read_table(valid,columns=['text'])['text'].to_pylist()),
                          add_special_tokens=False,verbose=False)
assert hashlib.sha256(np.array(run.tokens,"<i4")).hexdigest()=='da29bc2443fb92e37ced9b6cf880fd971b49539d8b2723c6a0194d75abd63444'
windows=[(16000+20000*i,512<<(i%3)) for i in range(12)]
assert all((work/f"ref-{offset}.npy").exists() for offset,_ in windows)
totals={r['tag']:r for r in csv.DictReader((data/'phase-gram/totals.csv').open())}
modes=['q8q10fit','b57','b66','b77','joint10','joint10fit','q5q5','q5q5fit',
       'joint14','joint14fit','b44','b55']
base=['r14p10','s57','s66','s77','s44','s55']
def wname(i,j):
    return f"model.layers.{i}.self_attn.{'qk'[j]}_norm.weight"

def balanced(c):
    raw=mx.load(str(run.root/'model.safetensors'))
    G=np.array([[np.array(raw[wname(i,j)].astype(mx.float32)) for j in range(2)]
                 for i in range(28)],float).reshape(28,2,2,64)
    A,B=np.linalg.norm(G[:,0],axis=1),np.linalg.norm(G[:,1],axis=1)
    assert A.min()>0 and B.min()>0
    lo=np.maximum(1/16,np.abs(G[:,1]).max(1)*256/32767)
    hi=np.minimum(16,32767/(256*np.abs(G[:,0]).max(1)))
    assert np.all(lo<=hi)
    target=np.sqrt((2.**(c.q-c.k))*B/A)
    scale=np.clip(target,lo,hi)
    unit=np.stack([scale,1/scale],axis=1)
    return np.floor(G*unit[:,:,None,:]*256+.5).reshape(28,2,128),dict(
        low=float(scale.min()),high=float(scale.max()),clamps=int((target!=scale).sum()))

def evaluate(tag):
    arm=tag.removesuffix('fit')
    direct=tag.startswith('b')
    stats={}
    if direct:
        c=z.arms['s'+tag[1:]]
        m,fresh=z.make(c)
        a,stats=balanced(c)
    elif arm=='q8q10':
        m,fresh=z.make(z.arms['r14p10'])
    else:
        m,fresh=att.profile(replace(att.chosen,phase=arm))
    if tag!=arm:
        blob=(work.parent/'phase-gram'/(tag+'.bin')).read_bytes()
        assert hashlib.sha256(blob).hexdigest()==totals[tag]['digest']
        a=np.frombuffer(blob,'<i2').reshape(64,112).T.reshape(28,2,128)
    if tag!=arm or direct:
        assert np.abs(a.astype(float)).max()<=32767
        for i in range(28):
            for j in range(2):
                m.weights[wname(i,j)]=mx.array(a[i,j].astype(np.int32))
    actual=np.array([[np.array(m.weights[wname(i,j)]) for j in range(2)] for i in range(28)])
    peak=np.abs(actual.astype(float)).max()
    assert peak<=32767
    obs=z.measure if isinstance(m,z.Aligned) else att.observe
    summary=dict(mode=tag,qmax=int(np.abs(actual[:,0]).max()),kmax=int(np.abs(actual[:,1]).max()),
                 sha256=hashlib.sha256(actual.astype('<i2')).hexdigest(),**stats)
    scores,trace=[],[]
    for offset,n in windows:
        scores.append(run.score(m,fresh,tag,offset,n))
        trace.append(obs(m,tag,offset,n))
    return summary,scores,trace

def controls(file,name):
    return [r for r in csv.DictReader((data/'grid-aligned'/file).open()) if r['mode']==name]

scores={r:controls('validation.csv',r) for r in base}
trace={r:controls('trace.csv',r) for r in base}
assert all([(int(a['offset']),int(a['length'])) for a in v]==windows for v in scores.values())
sample=np.random.default_rng(2944).integers(0,12,(30000,12))

def vec(tag,k):
    return np.array([float(a[k]) for a in scores[tag]])

def aggregate():
    rows=[]
    for m in scores:
        ref='s'+m[1:] if m.startswith('b') else m[:-3] if m in ('joint10fit','joint14fit','q5q5fit') else 'r14p10'
        dk=vec(m,'kl')-vec(ref,'kl')
        lo,hi=np.percentile(dk[sample].mean(1),[2.5,97.5])
        r=dict(mode=m,kl=vec(m,'kl').mean(),ref=ref,delta=dk.mean(),lo=lo,hi=hi,
               wins=int((dk<0).sum()),nll=vec(m,'nll').mean())
        for k in ['changed','strong_changed','correct']:
            r[k]=int(vec(m,k).sum())
        for k in ['gap_peak','over16','over20','pairs']:
            r[k]=(max if k=='gap_peak' else sum)(int(t[k]) for t in trace[m])
        rows.append(r)
    write(out/'summary.csv',rows)
    last=rows[-1]
    print(last['mode'],*[last[k] for k in ('kl','delta','changed','gap_peak','over16')],flush=True)

constants=[]
for name in modes:
    file=work/('balance-'+name+'.json')
    if not file.exists():
        file.write_text(json.dumps(evaluate(name)))
    a,s,t=json.loads(file.read_text())
    scores[name],trace[name]=s,t
    for k in ('low','high','clamps'):
        a.setdefault(k,'')
    constants.append(a)
    write(out/'gains.csv',constants)
    write(out/'validation.csv',[r for m in modes if m in scores for r in scores[m]])
    keys=list(trace['s57'][0])
    write(out/'trace.csv',[{k:r.get(k,'') for k in keys} for m in modes if m in trace for r in trace[m]])
    aggregate()
    gc.collect()
    mx.clear_cache()
