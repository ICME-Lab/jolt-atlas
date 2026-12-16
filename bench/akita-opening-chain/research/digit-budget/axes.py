"""Fixed-bit partitions of the common 24-dimensional point, including the tied head."""
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np
from screen import tensors, write, q10, original

tile = [10,21,22,23]
# First eight and all nine variables define nested 256 and 512 groups.
choices = dict(columns=list(range(9)), rows=list(range(11,20)),
               mixed=[0,1,2,3,11,12,13,14,4], across=tile+[0,1,2,3,4],
               grid=tile+[0,1,11,12,2], stride=tile+[0,5,11,16,3],
               far=tile+[8,9,19,20,18], rowtiles=tile+[11,12,13,14,15])


def vocabulary(root):
    p = root/"model.safetensors"
    with p.open("rb") as f:
        n = int.from_bytes(f.read(8),"little")
        info = json.loads(f.read(n))["model.embed_tokens.weight"]
    assert info["dtype"]=="BF16" and info["shape"]==[151936,1024]
    return np.memmap(p,"<u2","r",offset=8+n+info["data_offsets"][0],shape=tuple(info["shape"]))


def grid(raw,q):
    return np.floor(np.ldexp((raw.astype("<u4")<<16).view("<f4").astype(np.float64),q)+.5).astype("<i2")


def panels(root,q,gate):
    # Match qwen-fold/columns.rs. Least significant to most significant:
    # 10 column bits, 1 tile bit, 10 row bits, 3 remaining tile bits.
    tiles,sha = [], hashlib.sha256()
    for _,op,_,raw in tensors(root):
        a = grid(raw,gate if op=="mlp.gate_proj" else q)
        sha.update(a)
        for b in np.vsplit(a,len(a)//1024):
            tiles.extend(np.hsplit(b,b.shape[1]//1024))
        while len(tiles)>=16:
            yield np.stack(tiles[:16]).reshape(8,2,1024,1024).swapaxes(1,2).copy()
            del tiles[:16]
    if q==gate==10:
        assert sha.hexdigest()==q10
    v = vocabulary(root)
    target = Path(__file__).resolve().parents[2]/"results/head-images/qwen.csv"
    with target.open() as f:
        head_sha = next(csv.DictReader(f))["digest"]
    sha = hashlib.sha256()
    for i in range(0,len(v),1024):
        a = grid(v[i:i+1024],10)
        sha.update(a)
        tiles.append(np.pad(a,((0,1024-len(a)),(0,0))))
        if len(tiles)==16:
            yield np.stack(tiles).reshape(8,2,1024,1024).swapaxes(1,2).copy()
            tiles.clear()
    assert sha.hexdigest()==head_sha and len(tiles)==9
    tiles.extend([np.zeros_like(tiles[0])]*7)
    yield np.stack(tiles).reshape(8,2,1024,1024).swapaxes(1,2).copy()


def table(b,bound):
    # Tie at an integer midpoint uses the smaller atom.
    z = np.arange(-bound,bound+1,dtype=np.int32)
    r = z.copy()
    P,N = np.zeros_like(z),np.zeros_like(z)
    for a in ([576,24,1] if b==24 else [20,1]):
        stop = (a+a//b)//2
        units = np.sign(r)*np.maximum(0,(abs(r)-stop+a-1)//a)
        P+=np.maximum(0,units)
        N+=np.maximum(0,-units)
        r-=units*a
    assert not r.any() and int((P+N).max())*512<65536
    return ((P<<16)+N).astype(np.uint32)


def cases(root,out):
    allrows,summary = [],[]
    with (root/"model.safetensors").open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==original
    for b,q,gate in [(24,10,10),(20,10,10),(20,9,9),(24,11,11),(24,12,12),(24,12,10)]:
        bound = 1800 if b==20 else 6000
        lut = table(b,bound)
        data = []
        for j,w in enumerate(panels(root,q,gate)):
            assert int(w.min())>=-bound and int(w.max())<=bound
            packed = lut[w+bound].reshape((2,)*24)
            for policy,bits in choices.items():
                # Keep the last chosen bit as the innermost remaining index.
                free = sorted(set(range(24))-set(bits),reverse=True)
                order = [23-i for i in free+bits[::-1]]
                part = packed.transpose(order).reshape(-1,2,256).sum(-1,dtype=np.uint32)
                for m in (256,512):
                    group = part if m==256 else part.sum(-1,dtype=np.uint32)
                    p,n = (group>>16).astype(int),(group&65535).astype(int)
                    mass = p+n
                    peak = (b//2-1)*mass+np.maximum(p,n)
                    sym = (b//2)*mass
                    data.append(dict(b=b,q=q,gate=gate,m=m,policy=policy,panel=j,
                        groups=mass.size,mass=int(mass.sum()),maximum=int(mass.max()),
                        peak=int(peak.max()),sym_peak=int(sym.max()),
                        over=int((peak>32767).sum()),sym_over=int((sym>32767).sum()),
                        excess=int(np.maximum(0,peak-32767).sum()),
                        unavoidable=int((b-1)*int(mass.sum())>65534*mass.size)))
        allrows.extend(data)
        for m in (256,512):
            for policy,bits in choices.items():
                rs = [r for r in data if r["policy"]==policy and r["m"]==m]
                assert len(rs)==36
                summary.append(dict(b=b,q=q,gate=gate,m=m,policy=policy,
                    bits=" ".join(map(str,bits[:m.bit_length()-1])),
                    **{k:(max if k in ("maximum","peak","sym_peak") else sum)(r[k] for r in rs)
                       for k in list(rs[0])[6:]}))
            winner = min(summary[-len(choices):],key=lambda r:(r["over"],r["peak"]))
            assert len(set(x["mass"] for x in summary[-len(choices):]))==1
            print(*(winner[k] for k in ("b","q","gate","m","policy","peak","over","sym_peak","sym_over","unavoidable")),flush=True)
        write(out/"axes.csv",summary)
        write(out/"panels.csv",allrows)


if __name__=="__main__":
    cases(*map(Path,sys.argv[1:]))
