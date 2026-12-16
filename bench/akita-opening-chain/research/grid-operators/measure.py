"""Operator controls on validation with one fixed set of mixed projection codes."""
from dataclasses import replace
import gc
import hashlib
import json
from pathlib import Path
import sys
import mlx.core as mx
import numpy as np
import pyarrow.parquet as pq
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"grid-quality"))
import run
from run import root,work,out,tok,build,score,qwen,write,Integer,Precision
from axes import grid,vocabulary

data = work/"validation.parquet"
assert hashlib.sha256(data.read_bytes()).hexdigest()=="204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"
run.tokens = tok.encode("".join(pq.read_table(data,columns=["text"])["text"].to_pylist()),
                       add_special_tokens=False,verbose=False)
assert hashlib.sha256(np.array(run.tokens,"<i4")).hexdigest()=="da29bc2443fb92e37ced9b6cf880fd971b49539d8b2723c6a0194d75abd63444"
windows = [(16000+20000*i,512<<(i%3)) for i in range(12)]
eps12 = round(json.loads((root/"config.json").read_text())["rms_norm_eps"]*2**36)
compact = Precision(norm=14,exp=7,exp_stride=4,rope=4,gate=4)
probe = dict(mixed={},norm16=dict(norm=16),gate8=dict(gate=8),rope10=dict(rope=10),
             exp11=dict(exp=11),gap0=dict(exp_stride=0),exp8=dict(exp=8),
             fixed_low={},res12={},res12_wide={},all12={})


class Residual(Integer):
    def linear(self,x,name):
        if name.endswith((".o_proj",".down_proj")):
            if self.offset_only:
                return 4*super().linear(x,name)
            return qwen.dot(x[None],self.weights[name+".weight"][None],10)[0]
        if name=="model.embed_tokens":
            return qwen.dot(x[None],self.weights[name+".weight"][None],12)[0]
        return super().linear(x,name)

    def norm(self,x,name):
        if name.endswith((".q_norm",".k_norm")):
            return super().norm(x,name)
        z = x.astype(mx.int64)
        width = x.shape[-1]
        ss = mx.sum(z*z,axis=-1,keepdims=True)
        mean = (ss//width)*4096+(ss%width)*4096//width
        den = qwen.root(mean+eps12)
        r = ((1<<(30+self.extra))+den//2)//den
        shift = 24+self.extra
        return ((z*r*self.weights[name+".weight"]+(1<<(shift-1)))>>shift).astype(mx.int32)


def profile(mode):
    if mode=="base":
        return build(mode)[:2]
    m,fresh,digest = build("mixed")
    assert digest=="efb6f460f235bc4396544ab6d328fc1baaa39655656537dcf6b6844b52311a5d"
    if mode in ("fixed_low","res12","res12_wide"):
        m.__class__ = Residual
        m.offset_only = mode=="fixed_low"
        m.extra = 2 if mode=="res12_wide" else 0
        m.weights["model.embed_tokens.weight"] = mx.array(grid(vocabulary(root),12))
    elif mode=="all12":
        wide = Integer(root,4160,tensor_bits=12,projection_bits=10)
        wide.q = 12
        for k in m.weights:
            if k.endswith("_proj.weight"):
                wide.weights[k] = m.weights[k]
        m = wide
    p = replace(compact,**probe[mode])
    m.configure(p)
    if p.exp==7:
        m.exp = mx.minimum(m.exp,127)
    elif p.exp==8:
        m.exp = mx.minimum(m.exp,255)
    elif p.exp==11:
        m.exp = mx.minimum(m.exp,2047)
    return m,lambda:[qwen.KVCache() for _ in range(m.layers)]


def measure(mode):
    forward,fresh = profile(mode)
    result = [score(forward,fresh,mode,*win) for win in windows]
    print(mode,*(round(float(np.mean([r[k] for r in result])),7) for k in ("kl","nll")),
          sum(r["changed"] for r in result),sum(r["correct"] for r in result),flush=True)
    return result


rows = []
for mode in ["base",*probe]:
    p = work/(mode+".json")
    if not p.exists():
        p.write_text(json.dumps(measure(mode)))
    rows.extend(json.loads(p.read_text()))
    write(out/"validation.csv",rows)
    gc.collect()
    mx.clear_cache()
