"""F2742 applied to fixed Q/K gains and shared, public phases."""
import ctypes as ct
from itertools import product
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"digit-budget"))
from screen import original,write

model,tmp,out = map(Path,sys.argv[1:])
solve = ct.CDLL(str((tmp/"sweep.dylib").resolve())).solve
arr = np.ctypeslib.ndpointer(dtype="<i4",flags="C")
solve.argtypes = [arr,arr]+[ct.c_int]*4+[arr,ct.c_int,arr,arr,np.ctypeslib.ndpointer(dtype="<i8",flags="C")]
solve.restype = None


def fit(g,h,ma,mb,shifts):
    a,b = [np.empty((len(shifts),len(v)),"<i4") for v in (g,h)]
    stats = np.empty((len(shifts),3),"<i8")
    solve(np.ascontiguousarray(g,"<i4"),np.ascontiguousarray(h,"<i4"),
          len(g),len(h),ma,mb,np.array(shifts,"<i4"),len(shifts),a,b,stats)
    return a,b,stats


def small():
    rng = np.random.default_rng(31419)
    x = np.array(list(product(range(-2,3),repeat=2)))
    y = np.array(list(product(range(-3,4),repeat=3)))
    pairs = (x[:,None,:,None]*y[None,:,None,:]).reshape(-1,2,3)
    for _ in range(64):
        g,h = rng.integers(-9,10,2),rng.integers(-9,10,3)
        a,b,_ = fit(g,h,2,3,[0,1,3,5])
        t = np.outer(g,h)
        for u,v,d in zip(a,b,[1,2,8,32],strict=True):
            assert ((t-d*pairs)**2).sum((1,2)).min()==((t-d*np.outer(u,v))**2).sum()


def load():
    p = model/"model.safetensors"
    with p.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==original
    with p.open("rb") as f:
        n = int.from_bytes(f.read(8),"little")
        spec = json.loads(f.read(n))
    gains = []
    for i in range(28):
        for side in ("q","k"):
            t = spec[f"model.layers.{i}.self_attn.{side}_norm.weight"]
            assert t["dtype"]=="BF16" and t["shape"]==[128]
            x = np.memmap(p,"<u2","r",offset=8+n+t["data_offsets"][0],shape=(128,))
            gains.append((x.astype("<u4")<<16).view("<f4").astype(float))
    g = np.stack(gains).reshape(112,64).T * 2**24
    assert np.all(g==g.astype("<i4"))
    theta = json.loads((model/"config.json").read_text())["rope_theta"]
    freq = theta**(-np.arange(0,128,2)/128)
    angles = freq[:,None]*np.arange(4096)
    v = np.stack((np.cos(angles),np.sin(angles)),axis=1).reshape(64,-1)
    return g.astype("<i4"),np.floor(v*2**20+0.5).astype("<i4"),v


def v2(x):
    a = np.abs(x).astype(np.int64)
    return np.log2(np.where(a==0,1<<30,a&-a)).astype(int)


def squared(x):
    return sum(int(i)**2 for i in x)


def measure(freq,tag,p,a,b,g,h,s):
    d = 1<<(44-p)
    ref = squared(g)*squared(h)
    ga = g.astype(np.int64)@a
    hb = h.astype(np.int64)@b
    err = ref + d*(d*squared(a)*squared(b)-2*int(ga)*int(hb))
    assert 0<=err<=ref
    # 128-channel Q/K norms. Two outputs per pair, 16 Q heads and 8 K.
    power = v2(a).reshape(56,2,1)
    phase = v2(b).reshape(2,4096)
    nibbles = 0
    bound = 0
    for flip in [False,True]:
        order = phase[::-1] if flip else phase
        t = np.minimum(power[:,0]+order[0],power[:,1]+order[1])
        nibbles += int((np.maximum(0,14+p-t+3)//4*np.tile([16,8],28)[:,None]).sum())
        u = np.abs(b.astype(np.int64).reshape(2,-1))
        amp = abs(a.reshape(56,2)) @ (u[::-1] if flip else u)
        bound = max(bound,int(amp.max()))
    peak = (2**28*bound+2**(13+p))>>(14+p)
    return dict(freq=freq,tag=tag,p=p,max_gain=int(abs(a).max()),max_phase=int(abs(b).max()),
                crossings=int(s[0]),tested=int(s[1]),moves=int(s[2]),
                norm2=ref,error2=err,relative=(err/ref)**.5,nibbles=nibbles,
                coefficient_bound=bound,output_bound=peak)


small()
G,H,phase = load()
records = []
codes = {}
budgets = (6,10,14)
for i,(g,h) in enumerate(zip(G,H,strict=True)):
    aa,bb,stats = fit(g,h,32767,127,[44-p for p in budgets])
    for p,a,b,s in zip(budgets,aa,bb,stats,strict=True):
        tag = f"joint{p}"
        codes.setdefault(tag,[]).append((a.copy(),b.copy()))
        records.append(measure(i,tag,p,a,b,g,h,s))
    for gain_bits,phase_bits in [(10,4),(6,4),(7,7),(5,5)]:
        a = np.floor(np.ldexp(g.astype(float),gain_bits-24)+.5).astype("<i4")
        b = np.floor(np.ldexp(phase[i],phase_bits)+.5).astype("<i4")
        tag = f"q{gain_bits}q{phase_bits}"
        records.append(measure(i,tag,gain_bits+phase_bits,a,b,g,h,(0,0,0)))
    if i%8==7:
        print("frequencies",i+1,flush=True)
summary = []
for tag in dict.fromkeys(r["tag"] for r in records):
    rows = [r for r in records if r["tag"]==tag]
    packed = b""
    if tag in codes:
        a,b = zip(*codes[tag],strict=True)
        packed = np.stack(a).astype("<i2").tobytes()+np.stack(b).astype("i1").tobytes()
        (tmp/(tag+".bin")).write_bytes(packed)
    summary.append(dict(tag=tag,
        relative=(sum(r["error2"] for r in rows)/sum(r["norm2"] for r in rows))**.5,
        **{k:max(r[k] for r in rows) for k in ("max_gain","max_phase","coefficient_bound","output_bound")},
        **{k:sum(r[k] for r in rows) for k in ("crossings","tested","moves","nibbles")},
        digest=hashlib.sha256(packed).hexdigest() if packed else ""))
    print(tag,summary[-1]["relative"],summary[-1]["nibbles"],summary[-1]["output_bound"],flush=True)
write(out/"frequencies.csv",records)
write(out/"coefficients.csv",summary)
