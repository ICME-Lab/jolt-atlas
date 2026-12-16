"""All causal Q/K score coefficients, with exact integer contractions."""
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"digit-budget"))
from screen import original,write

model,tmp,out = map(Path,sys.argv[1:])
prior = Path(__file__).resolve().parents[2]/"results"/"grid-phase"/"coefficients.csv"
checks = {r["tag"]:r["digest"] for r in csv.DictReader(prior.open())}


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


def moments(x,y):
    # |x| and |y| <= 2^20, length <= 4096
    x,y = x.astype(np.int64),y.astype(np.int64)
    h = (x@y.T).astype(object)
    d = ((x*x).sum(0).astype(object)*(y*y).sum(0).astype(object)).sum()
    c = int((h*h).sum()+d)
    assert not c%2
    s = int(h[0,0]*h[1,1]-h[0,1]*h[1,0])
    return [c//2,s,s,c//2]


def check():
    rng = np.random.default_rng(418)
    for n in (1,2,17,89):
        for _ in range(16):
            a,b = rng.integers(-2**20,2**20+1,(2,2,n),dtype=np.int64)
            def direct(x):
                c = x.T@x
                s = np.outer(x[1],x[0])-np.outer(x[0],x[1])
                return [np.tril(v).astype(object) for v in (c,s,s,c)]
            assert moments(a,b)==[(x*y).sum() for x,y in zip(direct(a),direct(b),strict=True)]


def fit(g,init,reference,mixed,same,step,search):
    prods = lambda z: [z[0]*z[2],z[0]*z[3],z[1]*z[2],z[1]*z[3]]
    d = prods(g)
    c = sum(v*v*f for v,f in zip(d,reference,strict=True))
    a = [f*step**4 for f in same]
    b = [f*v*step**2 for f,v in zip(mixed,d,strict=True)]

    def loss(z):
        p,q,r,s = prods(z)
        return c+p*(a[0]*p-2*b[0])+q*(a[1]*q-2*b[1])+r*(a[2]*r-2*b[2])+s*(a[3]*s-2*b[3])

    start = cost = loss(init)
    best = init
    if search:
        def move(y,z,i,j,u):
            A = a[i]*y*y+a[j]*z*z
            B = b[i]*y+b[j]*z
            if not A:
                assert not B
                return u
            x = min(32767,max(-32767,(2*B+A)//(2*A)))
            return x if (x-u)*(A*(x+u)-2*B)<0 else u
        for la in scales:
            x,y,z,w = (max(-32767,min(32767,int(np.floor(f*v+.5))))
                       for f,v in zip((la,la,1/la,1/la),init,strict=True))
            for _ in range(8):
                old = (x,y,z,w)
                x,y = move(z,w,0,1,x),move(z,w,2,3,y)
                z,w = move(x,y,0,2,z),move(x,y,1,3,w)
                if (x,y,z,w)==old:
                    break
            z0 = (x,y,z,w)
            e = loss(z0)
            if e<cost:
                cost,best = e,z0
        assert max(map(abs,best))<=32767
    assert 0<=cost<=start
    return best,c,start,cost


def run(tag,p,a,phase,search):
    modes = [tag,tag+"fit"] if search else [tag]
    fit_gain = np.zeros_like(a,dtype="<i2")
    sums = np.zeros((28,3),object)
    improved = 0
    for j in range(64):
        m = moments(H[j],phase[j])
        s = moments(phase[j],phase[j])
        for i in range(28):
            init = tuple(map(int,a[j,i]))
            g = tuple(map(int,G[j,i]))
            z,d,pre,post = fit(g,init,refs[j],m,s,1<<(44-p),search)
            assert max(map(abs,z))<2**17
            if search:
                fit_gain[j,i] = z
            improved += int(post<pre)
            sums[i] += [d,pre,post]
            freq.append(dict(tag=tag,layer=i,frequency=j,norm2=d,initial2=pre,refit2=post))
    total = sums.sum(0)
    for k,mode in enumerate(modes):
        b = fit_gain if k else a
        peak = int(np.max(np.abs(b.astype(np.int64))))
        env = np.max(np.abs(b.astype(np.int64).reshape(64,28,2,2)).sum(-1),axis=(1,2))
        bound = int(np.max(env*np.abs(phase.astype(np.int64)).max((1,2))))
        qbound = (bound*(1<<28)+(1<<(13+p)))>>(14+p)
        assert qbound<2**23
        digest = ""
        if k:
            blob = b.astype("<i2").tobytes()
            (tmp/(mode+".bin")).write_bytes(blob)
            digest = hashlib.sha256(blob).hexdigest()
        ratio = (total[k+1]/total[0])**.5
        for i,(norm,x,y) in enumerate(sums):
            layers.append(dict(tag=mode,layer=i,relative=([x,y][k]/norm)**.5))
        rank = max((row["relative"],row["layer"]) for row in layers if row["tag"]==mode)
        records.append(dict(tag=mode,p=p,relative=ratio,layer_max=rank[0],layer=rank[1],
             improved=improved if k else 0,max_gain=peak,output_bound=qbound,
             norm2=total[0],error2=total[k+1],digest=digest))
        print(mode,round(ratio,7),round(rank[0],6),rank[1],improved if k else 0,peak,qbound,flush=True)


check()
G,H,V = load()
G = G.reshape(64,28,4)
H = H.reshape(64,2,4096)
V = V.reshape(H.shape)
refs = [moments(x,x) for x in H]
scales = np.exp2(np.arange(-16,17)/8).tolist()
records,layers,freq = [],[],[]
for p in (6,10,14):
    tag = "joint"+str(p)
    buf = (tmp.parent/"grid-phase"/(tag+".bin")).read_bytes()
    assert hashlib.sha256(buf).hexdigest()==checks[tag]
    a = np.frombuffer(buf,"<i2",7168).reshape(64,28,4)
    t = np.frombuffer(buf,"i1",offset=14336).reshape(H.shape)
    run(tag,p,a,t,True)
for g,h in ((10,4),(5,5),(7,7),(8,8),(8,10)):
    a = np.floor(G*(2.**(g-24))+.5).astype(np.int32)
    t = np.floor(V*(1<<h)+.5).astype(np.int32)
    run(f"q{g}q{h}",g+h,a,t,g<=8)
write(out/"totals.csv",records)
write(out/"layers.csv",layers)
write(out/"scores.csv",freq)
