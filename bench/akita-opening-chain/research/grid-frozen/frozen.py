"""I0418. Local score and attention error on common Qwen3 projections."""
from pathlib import Path
import csv, gc, hashlib, math, sys
from collections import defaultdict
import numpy as np
import pyarrow.parquet as pq
import mlx.core as mx

here = Path(__file__).resolve()
sys.path.insert(0,str(here.parents[1]/"grid-aligned"))
import aligned as z
from aligned import run,work,out,write,att

length, query = 512,32
positions = np.arange(length-query,length)
mask = np.arange(length)[None,:] <= positions[:,None]
common = work.parent
data = here.parents[2]/'results'
valid = common/'grid-operators/validation.parquet'
assert hashlib.sha256(valid.read_bytes()).hexdigest()=='204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c'
ids = run.tok.encode(''.join(pq.read_table(valid,columns=['text'])['text'].to_pylist()),
                     add_special_tokens=False,verbose=False)
totals = {r["tag"]:r for r in csv.DictReader((data/'phase-gram/totals.csv').open())}

class Capture(z.Aligned):
    def norm(self,x,name):
        if name.endswith((".q_norm",".k_norm")):
            self.key = int(name.split('.')[2]),name.split('.')[-1][0]
            self.trace[self.key].append(x)
        return super().norm(x,name)

    def rotary(self,x,offset):
        y = super().rotary(x,offset)
        self.trace[self.key+('rot',)].append(y)
        return y

def codes(buf):
    return np.frombuffer(buf,"<i2",7168).reshape(64,112).T.reshape(28,2,128).astype('int64')

def grids(gain, phase):
    for name in totals:
        tag = name.removesuffix("fit")
        p = int(totals[name]['p'])
        if tag.startswith("joint"):
            blob = (common/"grid-phase"/(tag+'.bin')).read_bytes()
            assert hashlib.sha256(blob).hexdigest()==att.digests[tag]
            a = codes(blob)
            b = np.frombuffer(blob,"i1",offset=14336).reshape(64,2,4096).transpose(1,2,0)[:,:length]
        else:
            g,v = map(int,tag[1:].split('q'))
            assert g+v==p
            a = np.floor(gain*2**g+.5).astype('int64')
            b = np.floor(phase*2**v+.5)
        if name!=tag:
            block = (common/"phase-gram"/(name+'.bin')).read_bytes()
            assert hashlib.sha256(block).hexdigest()==totals[name]['digest']
            a = codes(block)
        yield name, (a,b.astype('int64'),p)

def rotated(x,a,b):
    lo,hi = np.split(x*a,2,axis=-1)
    co,si = b[:,:,None,:]
    return np.concatenate((lo*co-hi*si,hi*co+lo*si),axis=-1)

def variants(x,role,layer,check):
    isq = role==0
    idx = slice(length-query,None) if isq else slice(None)
    x = x[idx].astype('int64')
    s = 32*(x*x).sum(-1,keepdims=True)
    h = np.sqrt(s+4295).astype('int64')
    assert np.all((h*h<=s+4295)&((h+1)**2>s+4295))
    r = (2**30+h//2)//h
    y = rotated(x,gain[layer,role],phase[:,idx])
    yield "real",y*65536/np.sqrt(s+1e-6*1024**2*4096)
    yield "reciprocal",np.floor(y*r/2**14+.5)
    for name,(a,b,p) in bank.items():
        v = rotated(x,a[layer,role],b[:,idx])
        assert float(np.abs(v).max())*r.max()+2**(p+13)<2**63
        code = (v*r+2**(p+13))>>(p+14)
        if name=='q8q10':
            np.testing.assert_array_equal(code,check[idx])
        yield name,code
    for name in ('direct10','shaped10','s44','s55','s57','s77'):
        c = z.arms[name]
        shift = c.q if isq else c.k
        a,b,p = bank['q8q'+str(c.phase)]
        v = rotated(x,a[layer,role],b[:,idx])
        d = h << (p+shift-16)
        if c.reciprocal<0:
            q = np.maximum((d-2)//65535,1)
            for j in (1,2,4,8):
                q=q|(q>>j)
            u = (d-65536+q-1)//(2*q)
            d = np.where(d<65536,d,65536+(2*u+1)*q)
        yield name, (v+d//2)//d

def scores(q,k):
    q = q.transpose(1,0,2).astype(float)
    k = np.repeat(k.transpose(1,0,2),2,axis=0).astype(float)
    return q @ k.transpose(0,2,1),q,k

def logsum(x):
    peak = np.where(mask,x,-np.inf).max(-1,keepdims=True)
    s = np.where(mask,x-peak,-np.inf)
    return peak+np.log(np.exp(s).sum(-1,keepdims=True))

def metrics(layer,window,trace):
    def get(key):
        return np.concatenate([np.array(x) for x in trace.pop(key)])
    def values(i,side):
        return variants(get((layer,side)),i,layer,get((layer,side,'rot')))
    den = 2**20*math.sqrt(128)
    for (tag,q),(other,k) in zip(values(0,'q'),values(1,'k'),strict=True):
        assert tag==other
        raw,qt,kt = scores(q,k)
        if tag=='real':
            Q,K = qt,kt
            ref = raw/den
            P = np.where(mask,np.exp(ref-logsum(ref)),0)
            assert np.max(abs(P.sum(-1)-1)) < 1e-10
            continue
        if tag in z.arms:
            c = z.arms[tag]
            scale = 2**(c.q+c.k)
        else:
            scale = 1
        assert np.max(abs(q))*float(np.max(abs(k)))*128<2**53
        assert np.all(raw==np.floor(raw))
        val = raw*(scale/den)
        gap = np.where(mask,np.max(np.where(mask,raw,-np.inf),axis=-1,keepdims=True)-raw,0)
        delta = val-ref
        mean = np.sum(delta*mask,axis=-1,keepdims=True)/mask.sum(-1,keepdims=True)
        sq = np.sum((delta-mean)**2*mask,axis=-1)/mask.sum(-1)
        avg = np.sum(delta*P,axis=-1,keepdims=True)
        var = np.sum((delta-avg)**2*P,axis=-1)
        kl = (logsum(val)-logsum(ref)-avg)[:,:,0]
        assert kl.min()>=-1e-11
        flip = (np.where(mask,ref,-np.inf).argmax(-1)!=np.where(mask,val,-np.inf).argmax(-1))
        if layer in (0,13,27):
            i = (window+layer)%16
            v = np.r_[Q[i,-1],-qt[i,-1]*scale]/den
            mat = np.c_[K[i],kt[i]]
            w = P[i,-1]
            G = mat.T @ (mat*w[:,None])
            vGv = v @ G @ v - (v @ (mat.T @ w))**2
            assert abs(vGv-var[i,-1])<1e-9
        for i in range(16):
            yield dict(tag=tag,window=window,layer=layer,head=i,
                mse=sq[i].mean(),var=var[i].mean(),kl=kl[i].mean(),
                peak_kl=kl[i].max(),flips=int(flip[i].sum()),gap=int(gap[i].max()),
                over16=int((gap[i]>=65536).sum()),rows16=int((gap[i].max(-1)>=65536).sum()),
                pairs=int(mask.sum()),rows=query)

m,fresh = z.make(z.arms['r14p10'],track=False)
m.__class__ = Capture
assert (m.eps,m.heads,m.groups,m.width)==(4295,16,8,128)
raw = mx.load(str(run.root/'model.safetensors'))
gain = np.stack([[np.array(raw[f'model.layers.{i}.self_attn.{t}_norm.weight'].astype(mx.float32)).astype(float)
                  for t in 'qk'] for i in range(28)])
phase = np.stack(m.angles)[:,:length]
bank = dict(grids(gain,phase))
records,inputs = [],[]
for window in range(4):
    offset = 2048+20000*window
    sample = ids[offset:offset+length]
    assert len(sample)==length
    m.trace = defaultdict(list)
    run.prefill(m,fresh(),sample,0)
    sha = hashlib.sha256()
    for key in sorted(m.trace):
        if len(key)==2:
            for x in m.trace[key]:
                sha.update(np.array(x).astype('<i4'))
    inputs.append(dict(window=window,offset=offset,n=length,
        tokens=hashlib.sha256(np.array(sample,'<i4')).hexdigest(),projections=sha.hexdigest()))
    for i in range(28):
        records.extend(metrics(i,window,m.trace))
    assert not m.trace
    print('done',offset,len(records),flush=True)
    gc.collect()
    mx.clear_cache()
write(out/'inputs.csv',inputs)
write(out/'heads.csv',records)
summary = []
for tag in dict.fromkeys(a['tag'] for a in records):
    sel = [x for x in records if x['tag']==tag]
    assert len(sel)==4*28*16
    result = dict(tag=tag,operator=totals.get(tag,{}).get('relative',''))
    for k in ('mse','var','kl','peak_kl','flips','gap','over16','rows16','pairs','rows'):
        op = max if k in ('peak_kl','gap') else np.mean if k in ('mse','var','kl') else sum
        result[k]=op([x[k] for x in sel])
    result['heads16']=len({(x['layer'],x['head']) for x in sel if x['over16']})
    print(tag,*[round(result[k],9) for k in ('mse','var','kl','flips','gap','over16','heads16')])
    summary.append(result)
write(out/'summary.csv',summary)
