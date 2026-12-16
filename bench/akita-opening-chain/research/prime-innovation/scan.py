"""I0482. Prime search and exact coordinate-key replay. No LLM weights."""
from pathlib import Path
import numpy as np
import math, csv

root=Path(__file__).resolve().parents[2]/"results"
out=root/"prime-innovation"
W,A,Q,B,C,T=9,1<<23,2147483893,47558,45155,4096
gains=np.array([1,4,16],np.int64)
L,COLS=128,128
assert Q==B+C*(B-1) and Q%8==5 and Q-(1<<31)==245
assert (1<<56)*102+Q*1108343775<2**64-59


def save(name,rows):
    with (out/(name+".csv")).open("w") as f:
        w=csv.DictWriter(f,rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def prime(x):
    return x%2!=0 and all(x%d for d in range(3,math.isqrt(x)+1,2))


def search():
    rows=[]
    for q in range(2**31+5,Q+1,8):
        if not prime(q):
            continue
        z=pow(2,(q-1)//4,q)
        assert z*z%q==q-1
        options=[(b,(q-b)//(b-1)) for b in range(math.isqrt(q-1)+1,65537)
                 if (q-b)%(b-1)==0 and 0<(q-b)//(b-1)<=b]
        rows.append(dict(q=q,offset=q-2**31,root=z,options=len(options),
                         alphabet=options[0][0] if options else "",stride=options[0][1] if options else ""))
    assert all(r["options"]==0 for r in rows[:-1])
    assert (rows[-1]["q"],rows[-1]["alphabet"],rows[-1]["stride"])==(Q,B,C)
    save("search",rows)


def clock(inc):
    t=np.arange(1,T+1,dtype=np.int64)*inc
    f=257*np.exp2((((t>>16)&65535)+.5)/65536)
    up=2*f>=511+514
    e=(t>>32)+up
    s=np.where(up,257,np.minimum(511,(f+.5).astype(np.int64)))
    assert (s[1:]<<(np.minimum(1,np.diff(e)))>=s[:-1]).all()
    assert 511*513<=257*1023 and min(s)*A>=Q
    return e,s


def run(label,row,arm,seed):
    rng=np.random.default_rng(seed)
    e,s=clock(int(row["inc"]))
    value=rng.integers(-4096,4097,(T,COLS))
    key=rng.integers(L,size=T)
    b=rng.integers(257,size=T)
    if arm=="weak":
        b[:]=1
        key[:]=0
        value[:]=np.where(np.arange(COLS)%2,1,-1)
    if arm=="half":
        b[:]=128
    if arm=="hard":
        b[:]=256
        key[:]=0
        value[:]=4096*(1-2*(np.arange(T)%2))[:,None]
    # old units and prime units for each gain on the same trajectory.
    bank=np.zeros((W+1,L,2,3,COLS),np.int64)
    real=np.zeros((W+1,L,COLS))
    scores=np.zeros((2,T,2,3,COLS),np.int64)
    ref=np.zeros((2,T,COLS))
    # Observed group sums plus these inequalities certify machine bounds.
    local=0
    for t in range(T):
        jump=min(W+1,e[t]-e[t-1]) if t else 0
        if jump:
            bank[jump:]=bank[:-jump]
            real[jump:]=real[:-jump]
            bank[:jump]=0
            real[:jump]=0
        p=int(key[t])
        shifts=np.arange(W,-1,-1,dtype=np.int64)
        state=(bank[:,p]<<shifts[:,None,None,None]).sum(0)*L**2
        live=((1<<shifts)@real[:,p])/((1<<W)*s[t])
        M=A*s[t]
        den=np.array([256*M,Q],np.int64)[:,None,None]
        f=np.array([256*M,M],np.int64)[:,None,None]
        mult=np.array([s[t],1],np.int64)[:,None,None]
        read=f*gains[:,None]*value[t]-state
        u=(read+den//2)//den
        delta=mult*b[t]*u
        z=state+A*delta
        y=(z+den//2)//den
        scores[0,t]=u
        scores[1,t]=y
        if t%241==0 or t==T-1:
            idx=np.flatnonzero((key[:t+1]==p)&(e[t]-e[:t+1]<=W))
            for mode in range(2):
                for j in range(3):
                    c=(j*30+t)%COLS
                    a=sum((1<<(W+int(e[i])-int(e[t])))*int(b[i])*int(scores[0,i,mode,j,c])*
                          (int(s[i]) if not mode else 1)*L**2 for i in idx)
                    assert int(z[mode,j,c])==a
        for N,o in [(read,u),(z,y)]:
            v=N[1]+Q//2-o[1]*Q
            h=np.minimum(B-1,v//C)
            low=v-C*h
            assert h.min()>=0 and low.min()>=0 and low.max()<B
            H=(o[1]+32768)>>16
            assert abs(H).max()<=196 and abs(N[1]).max()<=6400000*2**32
            assert abs(N[1]+Q//2-(C*h+low)-Q*65536*H).max()<=2**56
        bank[0,p]+=delta
        local=max(local,int(abs(bank[0,p]).max()))
        ref[0,t]=value[t]-live
        put=(b[t]/256)*ref[0,t]
        real[0,p]+=s[t]*put
        ref[1,t]=live+put
    assert local*1023*L**2+2**40*16*4096+2**40<2**63
    for role,a,z in zip(("innovation","query"),scores,ref):
        for mode,name in enumerate(("old","prime")):
            for j,g in enumerate(gains):
                w=a[:,mode,j]
                v=w.astype(float)/g
                if mode:
                    v*=Q/(A*s[:,None])
                H=(w+32768)>>16
                diff=v-z
                yield dict(clock=label,model=row["model"],layer=row["layer"],head=row["head"],
                       inc=row["inc"],pattern=arm,role=role,arm=name,g=int(g),sites=w.size,
                       ref_rms=np.sqrt((z*z).mean()),rms=np.sqrt((diff*diff).mean()),
                       peak=float(abs(diff).max()),code=int(abs(w).max()),max_high=int(abs(H).max()),
                       high=int(np.count_nonzero(H)),zero=int(np.count_nonzero(w==0)),bank=local)


if __name__=="__main__":
    search()
    rows=[]
    panel=sorted([r for r in csv.DictReader((root/"retention-energy/heads.csv").open())
                  if r["W"]=="9" and r["N"]=="4096"],key=lambda r:float(r["true"]))
    assert len(panel)==1728
    for j,(name,i) in enumerate([("slow",0),("mid",864),("unit",min(range(len(panel)),
                        key=lambda i:abs(float(panel[i]["true"])-1))),("jump",-1)]):
        for a in ["half","varied","weak","hard"]:
            rows.extend(run(name,panel[i],a,406270+j))
            print(name,a,flush=True)
    save("integer",rows)
    for arm in ["old","prime"]:
        for gain in gains:
            v=[r for r in rows if r["g"]==gain and r["arm"]==arm and r["pattern"] in ("half","varied")]
            print(arm,gain,np.sqrt(np.mean([r["rms"]**2 for r in v])),max(r["code"] for r in v),
                  sum(r["high"] for r in v)/sum(r["sites"] for r in v))
