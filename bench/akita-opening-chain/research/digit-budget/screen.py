"""Screen the actual projection weights. No model network access."""
from pathlib import Path
import csv
import ctypes as ct
import hashlib
import json
import sys
import numpy as np

ops = ["self_attn." + k + "_proj" for k in ("q","k","v","o")] + [
    "mlp." + k + "_proj" for k in ("gate","up","down")]
q10 = "2ae235a7f057ecdb56d771bf75d6d03079ae15331d241546b332900fdb01db6b"
original = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
names = "mass paid max_mass binding lossy changed worse base_sse sse max_error max_code energy upper_cut high_cut max_price".split()


def tensors(root):
    p = root / "model.safetensors"
    with p.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
    for i in range(28):
        for op in ops:
            key = f"model.layers.{i}.{op}.weight"
            t = header[key]
            assert t["dtype"] == "BF16" and t["shape"][1] % 512 == 0
            yield i,op,key,np.memmap(p,"<u2","r",offset=8+n+t["data_offsets"][0],shape=tuple(t["shape"]))


def convert(work):
    fn = ct.CDLL(str((work/"allocate.dylib").resolve())).allocate
    fn.argtypes = [np.ctypeslib.ndpointer(dtype=t,flags="C") for t in ("<u2","<i2")] + [
        ct.c_int]*5 + [np.ctypeslib.ndpointer(dtype="<f8",flags="C")]
    fn.restype = None

    def run(raw,q,b,m,cap=None):
        stats = np.zeros(len(names))
        out = np.empty(raw.shape,dtype="<i2")
        fn(raw,out,raw.size,q,b,m,32767//(b//2) if cap is None else cap,stats)
        return out,dict(zip(names,stats.tolist()))
    return run


def audit(run):
    # Independent shortest paths in integer code space, then min-plus row DP.
    rng = np.random.default_rng(19471)
    half = np.array([0,0.5,1.5,10,10.5,11,12,12.5,13,19,20,23,24,25,298,300,302,576,900])
    x = rng.choice(half,(128,4))*rng.choice([-1,1],(128,4))
    raw = ((x/1024).astype("<f4").view("<u4")>>16).astype("<u2")
    for b in (20,24):
        atoms = {0,1,-1,b,-b} | ({576,-576} if b==24 else set())
        codes = {0}
        dp = np.zeros((128,4,9))
        for c in range(9):
            dp[:,:,c] = ((x[:,:,None]-np.array(sorted(codes)))**2).min(2)
            codes = {u+a for u in codes for a in atoms}
        best = dp[:,0,:]
        for j in range(1,4):
            best = np.stack([(best[:,:c+1]+dp[:,j,c::-1]).min(1) for c in range(9)],axis=1)
        for c in range(9):
            z,_ = run(raw,10,b,4,c)
            np.testing.assert_array_equal(((x-z)**2).sum(1),best[:,c])


def write(p,rows):
    with p.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(root,work,out):
    run = convert(work)
    audit(run)
    with (root/"model.safetensors").open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==original
    mats = list(tensors(root))
    digest = hashlib.sha256()
    for _,_,_,raw in mats:
        x = (raw.astype("<u4")<<16).view("<f4").astype(np.float64)
        digest.update(np.floor(x*1024+0.5).astype("<i2"))
    assert digest.hexdigest()==q10
    rows,summary = [],[]
    for b in (24,20):
        for q in (8,9,10,11,12):
            for m in (256,512):
                batch = []
                sha = hashlib.sha256()
                for i,op,_,raw in mats:
                    z,s = run(raw,q,b,m)
                    sha.update(z)
                    batch.append(dict(b=b,q=q,m=m,layer=i,op=op,n=raw.size,**s))
                rows.extend(batch)
                agg = {k:(max if k.startswith("max") else sum)(r[k] for r in batch)
                       for k in ["n",*names]}
                n = agg["n"]
                assert n == 440401920
                summary.append(dict(b=b,q=q,m=m,blocks=n//m,**agg,
                                    rms=(agg["sse"]/n)**0.5/2**q,
                                    ref_rms=(agg["base_sse"]/n)**0.5/2**q,
                                    rel=(agg["sse"]/agg["energy"])**0.5,sha256=sha.hexdigest()))
                print(b,q,m,round(agg["mass"]/n,3),int(agg["max_mass"]),
                      int(agg["lossy"]),int(agg["worse"]),round(summary[-1]["rms"]*1e6,3),
                      int(agg["max_error"]*2)/2,flush=True)
    write(out/"matrices.csv",rows)
    write(out/"summary.csv",summary)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
