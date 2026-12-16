"""Place the RMS and rotation precision at radix-65536 boundaries."""
import gc
import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
import sys
import mlx.core as mx
import numpy as np
import pyarrow.parquet as pq
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"grid-attention"))
import attention as att
from attention import run, work, out, qwen, write, B


@dataclass(frozen=True)
class Config:
    gain:int=8
    phase:int=8
    reciprocal:int=16  # zero divides by h, -1 by a shaped h
    trunk:int=16
    gate:int=8
    q:int=0
    k:int=0
    weights:str="mixed"
    adjust:bool=True


std = Config()
direct = replace(std,reciprocal=0)
shaped = replace(std,reciprocal=-1)
arms = dict(r14p8=replace(std,trunk=14,reciprocal=14),r14p10=replace(std,trunk=14,phase=10,reciprocal=14),
            r16tr14=replace(std,trunk=14),r16=std,r16gate10=replace(std,gate=10),
            r16gate6=replace(std,gate=6),r16w10=replace(std,weights="q10"),
            r16raw=replace(std,adjust=False),direct=direct,shaped=shaped,
            direct10=replace(direct,phase=10),shaped10=replace(shaped,phase=10))
for q,k in [(4,4),(3,5),(5,5),(6,6),(5,7),(7,7),(6,8),(8,8)]:
    arms[f"s{q}{k}"]=replace(shaped,q=q,k=k)


class Aligned(att.Attention):
    def norm(self,x,name):
        if not name.endswith((".q_norm",".k_norm")):
            return super().norm(x,name)
        c = self.setup
        w = x.astype(mx.int64)
        h = qwen.root(32*mx.sum(w*w,axis=-1,keepdims=True)+self.eps)
        y = w*self.weights[name+".weight"]
        if c.reciprocal>0:
            d = h
            delta = mx.zeros_like(d)
            y = y*(((1<<(16+c.reciprocal))+h//2)//h)
        else:
            shift = c.q if name.endswith(".q_norm") else c.k
            d = h << (c.gain+c.phase+shift-16)
            delta = mx.zeros_like(d)
            if c.reciprocal<0:
                delta = mx.where(d<B,0,att.adjust(mx.maximum(d,B)))
            self.denom = d+delta
        if self.track:
            self.input_peaks.append(mx.max(mx.abs(w)))
            self.bounds.append(mx.stack([mx.max(h),-mx.min(h),mx.max(d+delta),
                 mx.max(delta),-mx.min(delta),mx.max(65535*delta-4*d),mx.sum(d<B),
                 mx.sum(delta>0)]).astype(mx.int64))
        return y

    def rotary(self,x,offset):
        if self.setup.reciprocal>0:
            return super().rotary(x,offset)
        lo,hi = mx.split(x,2,axis=-1)
        co,si = (w[offset:offset+len(x),None] for w in self.rope_tables)
        v = mx.concatenate((lo*co-hi*si,hi*co+lo*si),axis=-1)
        return qwen.divide(v,self.denom)

    def attention_output(self,q,k,v,mask):
        if self.track:
            mx.eval(*self.bounds[-2:])
        return super().attention_output(q,k,v,mask)


def make(c,track=True):
    spec = replace(att.chosen,phase="q10q4",projection=c.weights,gate=c.gate,
                   uq=c.q,uk=c.k,adjust=c.adjust)
    m,fresh = att.profile(spec,track)
    m.__class__ = Aligned
    m.setup,m.bounds,m.norm_shift = c,[],c.trunk
    m.joint = c.gain+c.phase+c.reciprocal-14
    assert c.gain+c.phase>=16 and c.q+c.k<=16
    if c.reciprocal>0:
        assert 14+m.joint+max(c.q,c.k)<=32
    raw = mx.load(str(run.root/"model.safetensors"))
    for i in range(28):
        for side in "qk":
            name = f"model.layers.{i}.self_attn.{side}_norm.weight"
            value = np.array(raw[name].astype(mx.float32),dtype=np.float64)
            gain = np.floor(value*(1<<c.gain)+.5)
            assert abs(gain).max()<32768
            m.weights[name] = mx.array(gain.astype(np.int32))
    m.rope_tables = tuple(mx.array(np.floor(w[:4096]*(1<<c.phase)+.5).astype(np.int32)) for w in m.angles)
    return m,fresh


def measure(m,name,offset,length):
    r = att.observe(m,name,offset,length)
    b = np.stack([np.array(t) for t in m.bounds])
    m.bounds.clear()
    assert b.shape==(2*28*(length//128),8)
    peaks = b.max(axis=0)[:6]
    peaks[[1,4]] *= -1
    assert peaks[1]>=65 and peaks[2]<=1+65535*32768 and peaks[4]>=0 and peaks[5]<0
    r.update(zip("h_max h_min divisor_max add_max add_min excess_den".split(),map(int,peaks),strict=True))
    r.update(norm_rows=28*24*length,small=int(b[:,6].sum()),shaped=int(b[:,7].sum()))
    return r


def evaluate(name,c,windows):
    m,fresh = make(c)
    scores,stats = [],[]
    for offset,length in windows:
        scores.append(run.score(m,fresh,name,offset,length))
        stats.append(measure(m,name,offset,length))
    print(name,round(np.mean([s["kl"] for s in scores]),7),sum(s["changed"] for s in scores),
          max(s["gap_peak"] for s in stats),max(s["divisor_max"] for s in stats),flush=True)
    return scores,stats


if __name__=="__main__":
    valid = work/"validation.parquet"
    assert hashlib.sha256(valid.read_bytes()).hexdigest()=="204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"
    run.tokens = run.tok.encode("".join(pq.read_table(valid,columns=["text"])["text"].to_pylist()),
                                add_special_tokens=False,verbose=False)
    assert hashlib.sha256(np.array(run.tokens,"<i4")).hexdigest()=="da29bc2443fb92e37ced9b6cf880fd971b49539d8b2723c6a0194d75abd63444"
    windows = [(16000+20000*i,512<<(i%3)) for i in range(12)]
    assert all((work/f"ref-{offset}.npy").exists() for offset,_ in windows)
    scores,stats = [],[]
    for name,c in arms.items():
        path = work/("aligned-"+name+".json")
        if not path.exists():
            path.write_text(json.dumps(evaluate(name,c,windows)))
        a,b = json.loads(path.read_text())
        scores.extend(a)
        stats.extend(b)
        write(out/"validation.csv",scores)
        write(out/"trace.csv",stats)
        gc.collect()
        mx.clear_cache()
