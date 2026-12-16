"""Inference effects of fitted Q/K constants, exponential precision and a mass grid."""
import csv
from dataclasses import dataclass, replace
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
from run import build, Integer, Precision, qwen, score, work, out, write

B = 65536
fit_dir = work.parent/"grid-phase"
data = Path(__file__).resolve().parents[2]/"results"/"grid-phase"/"coefficients.csv"
digests = {r["tag"]:r["digest"] for r in csv.DictReader(data.open()) if r["digest"]}


@dataclass(frozen=True)
class Profile:
    phase:str="joint10"
    gate:int=8
    exp:int=16
    stride:int=0
    adjust:bool=True
    projection:str="mixed"
    uq:int=0
    uk:int=0


chosen = Profile()
raw = replace(chosen,adjust=False)
low = replace(raw,exp=11,stride=4)
arms = {key:replace(low,phase=key) for key in
        ("two_round","q10q4","q5q5","joint6","joint10","joint14","q7q7")}
arms.update(e11s3=replace(low,stride=3),e11s0=replace(low,stride=0),
            e16s4=replace(raw,stride=4),raw=raw,grid=chosen,
            grid_q10=replace(chosen,projection="q10"),grid_gate4=replace(chosen,gate=4))
for a,b in [(6,2),(4,4),(6,6),(7,7),(8,8)]:
    arms[f"u{a}v{b}"] = replace(chosen,uq=a,uk=b)


def adjust(z):
    # m is a dyadic bucket. Its q=2m-1 is the mask below the next power.
    q = mx.maximum((z-2)//(B-1),1)
    for s in (1,2,4,8):
        q = q | (q >> s)
    c = (z-B+q-1)//(2*q)
    return B+(2*c+1)*q-z


def check_mass():
    limits = [1+(B-1)*(1<<i) for i in range(1,14)]
    tests = [B,B+1,2**28]
    for s in limits:
        tests.extend([s-1,s,s+1])
    sample = np.random.default_rng(414).integers(B,2**28+1,65536)
    z = np.array([i for i in tests if B<=i<=2**28]+sample.tolist(),np.int64)
    q = (2 << np.searchsorted(limits,z))-1
    c = (z-B+q-1)//(2*q)
    d = np.array(adjust(mx.array(z)))
    assert ((d==B+(2*c+1)*q-z)&(d>=0)&(d<2*q)&(65535*d<4*z)).all()
    print("checked masses",len(d),flush=True)


class Attention(Integer):
    def norm(self,x,name):
        if not name.endswith((".q_norm",".k_norm")):
            return super().norm(x,name)
        wide = x.astype(mx.int64)
        if self.track:
            self.input_peaks.append(mx.max(mx.abs(wide)))
        if self.spec.phase=="two_round":
            return super().norm(x,name)
        den = qwen.root(32*mx.sum(wide*wide,axis=-1,keepdims=True)+self.eps)
        return wide*(((1<<30)+den//2)//den)*self.weights[name+".weight"]

    def rotary(self,x,offset):
        assert offset+len(x)<=4096
        if self.spec.phase=="two_round":
            return super().rotary(x,offset)
        shift = 14+self.joint+(self.spec.uq if x.shape[1]==self.heads else self.spec.uk)
        lo,hi = mx.split(x,2,axis=-1)
        co,si = (w[offset:offset+len(x),None] for w in self.rope_tables)
        v = mx.concatenate((lo*co-hi*si,hi*co+lo*si),axis=-1)
        return ((v+(1<<(shift-1)))>>shift).astype(mx.int32)

    def attention_output(self,q,k,v,mask):
        scores = qwen.dot(q,k,wide=True)
        high = mx.max(mx.where(mask,scores,-(1<<62)),axis=-1,keepdims=True)
        gap = mx.where(mask,high-scores,0)
        shift = self.exp_shift+self.spec.stride-self.spec.uq-self.spec.uk
        idx = mx.minimum(gap>>shift,self.exp.size-1).astype(mx.int32)
        e = mx.where(mask,self.exp[idx],0)
        z = mx.sum(e.astype(mx.int64),axis=-1,keepdims=True)
        num = qwen.dot(e,v.transpose(0,2,1),wide=True)
        direct = qwen.divide(num,z)
        y = direct
        d = mx.zeros_like(z)
        if self.spec.adjust:
            d = adjust(z)
            anchor = mx.repeat(v[:,-q.shape[1]:,:],self.heads//self.groups,axis=0)
            y = qwen.divide(num+d*anchor,z+d)
        if self.track:
            diff = mx.abs(y-direct)
            stats = [*self.input_peaks,mx.max(mx.abs(v.astype(mx.int64))),mx.max(gap),mx.max(z),
                     mx.max(d),mx.max(diff),-mx.min(z),-mx.min(d),mx.max(65535*d-4*z),
                     mx.sum(d),mx.sum(diff>0),mx.sum(e>0)]
            stats.extend(mx.sum(gap>=1<<p) for p in (16,20,24,32))
            trace = mx.stack([val.astype(mx.int64) for val in stats])
            mx.eval(trace,y)
            self.traces.append(trace)
        self.input_peaks.clear()
        return y


def profile(spec,track=True):
    m,fresh,digest = build(spec.projection)
    if spec.projection=="mixed":
        assert digest=="efb6f460f235bc4396544ab6d328fc1baaa39655656537dcf6b6844b52311a5d"
    m.__class__ = Attention
    m.spec,m.track,m.traces,m.input_peaks = spec,track,[],[]
    m.configure(Precision(norm=14,gate=spec.gate,exp=spec.exp,exp_stride=spec.stride,rope=4))
    if spec.exp==11:
        m.exp = mx.minimum(m.exp,2047)
    assert m.exp_shift==16 and ((not spec.adjust) or spec.exp==16)
    key = spec.phase
    if key in ("two_round","q10q4"):
        m.joint = 14
    else:
        if key.startswith("joint"):
            m.joint = int(key[5:])
            binary = (fit_dir/(key+".bin")).read_bytes()
            assert hashlib.sha256(binary).hexdigest()==digests[key]
            a = np.frombuffer(binary,"<i2",7168).reshape(64,112).T.reshape(28,2,128)
            b = np.frombuffer(binary,"i1",offset=14336).reshape(64,2,4096).transpose(1,2,0)
        else:
            bits = int(key[1])
            assert key==f"q{bits}q{bits}"
            m.joint = 2*bits
            raw_gains = mx.load(str(run.root/"model.safetensors"))
            a = np.empty((28,2,128),np.int32)
            for i in range(28):
                for j,side in enumerate("qk"):
                    name = f"model.layers.{i}.self_attn.{side}_norm.weight"
                    value = np.array(raw_gains[name].astype(mx.float32),dtype=np.float64)
                    a[i,j] = np.floor(value*(1<<bits)+.5)
            b = np.floor(np.array(m.angles)[:,:4096]*(1<<bits)+.5)
        for i in range(28):
            for j,side in enumerate("qk"):
                name = f"model.layers.{i}.self_attn.{side}_norm.weight"
                m.weights[name] = mx.array(a[i,j].astype(np.int32))
        m.rope_tables = tuple(mx.array(phase.astype(np.int32)) for phase in b)
    return m,fresh


def observe(m,name,offset,length):
    n = 28*16*length
    r = np.stack([np.array(t) for t in m.traces])
    m.traces.clear()
    assert r.shape==(28*(length//128),17)
    peaks = r.max(axis=0)[:10]
    peaks[7:9] *= -1
    assert max(peaks[:3])<=2**23 and peaks[7]>=1 and peaks[8]>=0 and peaks[9]<0
    if m.spec.adjust:
        assert peaks[7]>=B and peaks[4]<=B*length
    keys = "q_input k_input v_peak gap_peak z_peak d_peak change_peak z_min d_min excess"
    sums = "d_sum local_changes positive over16 over20 over24 over32"
    return dict(mode=name,offset=offset,length=length,entries=m.exp.size,rows=n,
                pairs=n*(length+1)//2,outputs=n*128,
                **dict(zip(keys.split(),map(int,peaks),strict=True)),
                **dict(zip(sums.split(),map(int,r.sum(axis=0)[10:]),strict=True)))


def evaluate(name,spec,windows):
    m,fresh = profile(spec)
    scores,stats = [],[]
    for offset,length in windows:
        scores.append(score(m,fresh,name,offset,length))
        stats.append(observe(m,name,offset,length))
    print(name,round(np.mean([s["kl"] for s in scores]),7),sum(s["changed"] for s in scores),
          max(s["gap_peak"] for s in stats),sum(s["local_changes"] for s in stats),flush=True)
    return scores,stats


if __name__=="__main__":
    check_mass()
    valid = work/"validation.parquet"
    assert hashlib.sha256(valid.read_bytes()).hexdigest()=="204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"
    run.tokens = run.tok.encode("".join(pq.read_table(valid,columns=["text"])["text"].to_pylist()),
                                add_special_tokens=False,verbose=False)
    assert hashlib.sha256(np.array(run.tokens,"<i4")).hexdigest()=="da29bc2443fb92e37ced9b6cf880fd971b49539d8b2723c6a0194d75abd63444"
    windows = [(16000+20000*i,512<<(i%3)) for i in range(12)]
    assert all((work/f"ref-{offset}.npy").exists() for offset,_ in windows)
    scores,stats = [],[]
    for name,spec in arms.items():
        p = work/("attn-"+name+".json")
        if not p.exists():
            p.write_text(json.dumps(evaluate(name,spec,windows)))
        a,b = json.loads(p.read_text())
        scores.extend(a)
        stats.extend(b)
        write(out/"validation.csv",scores)
        write(out/"trace.csv",stats)
        gc.collect()
        mx.clear_cache()
