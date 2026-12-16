"""I0493. Integer Gaussian rotation and short signed filters at the archived Q10 heads."""
import csv,sys,struct,math,hashlib,ctypes as ct
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/"research/attention"))
from measure import tensor,qr,clipped_dot
root,lib=map(Path,sys.argv[1:])
out=base/"results/rotary-rectangle"
ref={(r["case"],int(r["layer"]),int(r["head"])):r for r in
     csv.DictReader((out.parent/"attention/quotient.csv").open())}
test=ct.CDLL(str(lib.resolve())).probe
test.argtypes=[ct.c_int]*6+[ct.c_uint64]*2+[ct.c_void_p]*4
test.restype=None
P=2**64-59
B,D=65536,1<<24
K=31473663
K128=1024*65535
def seed(s):return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8],"little")
def peak(a):return int(abs(a).max())
def save(name,rows):
    with (out/(name+".csv")).open("w") as f:
        w=csv.DictWriter(f,rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
filters=[]
symbol=[]
phases=[]
prices=[]
def project(mode,x):
    for ix,v in enumerate(np.split(x,x.shape[1]//8,axis=1)):
        key=f"RoPE/{case}/{layer}/{mode}/{ix}"
        rng=np.random.Generator(np.random.PCG64(seed(key)))
        sign=lambda n:np.where(rng.integers(0,2,n),1,-1)
        v=v.reshape(t,1024)
        u=(v+B//2)//B
        h=v-u*B
        assert peak(u)<=127 and peak(h)<=32768
        data=np.ascontiguousarray((sign(t)[:,None]*h*sign(1024)).T,dtype="<i4")
        ans=np.zeros(2431,dtype="<i8")
        work=np.zeros(2,dtype="<i8")
        value=np.zeros(1,dtype="<u8")
        z=seed(key+"/z")%P
        test(t,1024,2048,384,37,25,seed(key+"/fg"),z,*(v.ctypes.data for v in [data,ans,work,value]))
        total=0
        for a in reversed(ans.tolist()):total=(total*z+a)%P
        assert total==int(value[0]) and int(work.sum())==t*(1024*25+384*37)
        filters.append(dict(case=case,layer=layer,mode=mode,group=ix,n=v.size,
            peak=peak(v),high=int(np.count_nonzero(u)),maxh=peak(u),coeff=peak(ans),
            passed=int(peak(ans)<=K),wide=int(peak(ans)<=K128),sha=hashlib.sha256(ans).hexdigest()))
def pair(v):return np.split(v,2,axis=2)
def rotate(a,b,c,s):return np.concatenate((c*a-s*b,s*a+c*b),axis=2)
def grouped(count,bits):
    r=16//bits
    return (count+r-1)//r
def head(x,g,c,s,p,odd):
    S=(x*x).sum(axis=2)
    assert int(S.max())<=2**53 and peak(g)<=98816
    rt=np.fromiter((math.isqrt(32*int(w)+4295) for w in S.flat),np.int64).reshape(S.shape)
    sig=(((1<<31)+rt)//(2*rt))[:,:,None]
    assert int((abs(x)*sig).max())<=322122547
    raw=x*sig*g+D//2
    y=raw>>24
    e=raw&(D-1)
    v=rotate(*pair(y),c,s)
    z=(v+8)>>4
    tau=v-16*z
    u0,u1=pair(tau)
    assert int(tau.min())>=-8 and int(tau.max())<8
    assert not np.any(u0%p) and not np.any(u1%p) and not np.any(((u0//p-u1//p)%2)*odd)
    assert peak(z)<=2**23 and peak(raw-e)<2**45 and peak(raw)<2**46
    assert np.array_equal(rotate(*pair(raw-e),c,s),D*(16*z+tau))
    det=c*c+s*s
    assert int(det.min())>0 and int(det.max())<=512
    back=rotate(*pair(16*z+tau),c,-s)
    assert peak(back)*D<2**63
    lim=np.concatenate([det,det],axis=2)
    norms=raw-B*(e>>16)
    assert np.array_equal(lim*norms-D*back,lim*(e&(B-1)))
    for i,j,u in [(0,0,0),(-1,-1,-1)]:
        w=int(lim[i,0,u])
        x0=(int(norms[i,j,u])-D*pow(w,-1,P)*int(back[i,j,u]))%P
        assert x0==int(e[i,j,u])%B
    units=np.gcd(g,B//256)
    assert np.all(e%units==0)
    used=e//units
    assert np.all(used//B<256//units)
    cap=int(np.sum(g.astype("i8")**2))
    counts=np.bincount((8-np.log2(units).astype(int)).reshape(-1),minlength=9)
    symbol.append(dict(case=case,layer=layer,values=x.size,max_S=int(S.max()),over46=int((S>=2**46).sum()),
        g=peak(g),gain_ss=cap,raw=peak(raw),upr=peak(raw-e),z=peak(z),y=peak(y),v=peak(v),rem=peak(tau),
        h_nonzero=int(np.count_nonzero(used>>16)),zero_bits=t*int(counts[0]),
        fixed_h=x.size//2,grouped_h=sum(grouped(t*int(counts[a]),a) for a in range(1,9)),
        h_bits=sum(t*a*int(counts[a]) for a in range(1,9)),**{f"cells{a}":t*int(counts[a]) for a in range(9)}))
    return y,z
def census(c,s,p,odd):
    unique=set(zip(c.ravel().tolist(),s.ravel().tolist()))
    tkeys=pairkeys=active=tbits=0
    for a in [1,2,4,8,16]:
        for d in (0,1):
            n=int(np.sum((p==a)&(odd==d)))
            if not n:continue
            n*=24
            bits=8-2*(a.bit_length()-1)-d
            assert bits>=0
            row=dict(case=case,T=t,U=pad,p=a,parity=d,rotations=len(unique),pairs=n,
                     valid=2**bits,weighted_bits=n*bits,groups=grouped(n,bits) if bits else 0)
            phases.append(row)
            tkeys+=row["groups"];tbits+=n*bits
            if bits:pairkeys+=n;active+=2*n
    vals=np.arange(256,dtype=np.int64)
    x,y=vals//16-8,vals%16-8
    for c0,s0 in unique:
        div=math.gcd(c0,s0,16)
        two=(c0//div)&(s0//div)&1
        terms=(x%div==0)&(y%div==0)&((two==0)|(((x//div-y//div)%2)==0))
        image=lambda w:(w+8)%16-8
        assert set(zip(image(x*c0-y*s0),image(x*s0+y*c0)))==set(zip(x[terms],y[terms]))
    return dict(used_t=28*active,t_pairs=28*pairkeys,grouped_t=28*tkeys,t_bits=28*tbits)
for case in list(dict.fromkeys(k[0] for k in ref))+["p1001"]:
    here=root/case if case.startswith("p") else root/"pnext"/case
    reg=here if case.startswith("p") else here.parent
    n,r=struct.unpack_from("<II",(here/"request").read_bytes())
    t=n+r-1
    pad=1<<(t-1).bit_length()
    gains=np.fromfile(reg/"model","<i4",28*2304).reshape(28,-1).astype("i8")
    pos=28*9216+4096
    c,s=np.fromfile(reg/"model","i1",128*pad,offset=pos).reshape(2,pad,1,64)[:,:t].astype("i8")
    lookup=np.fromfile(reg/"model","i1",4096,offset=pos+128*pad).astype("i8")
    p=np.gcd(np.gcd(c,s),16)
    odd=(c//p)&(s//p)&1
    assert peak(c)<=16 and peak(s)<=16 and np.all(16%(p*(1+odd))==0)
    phase=census(c,s,p,odd)
    mask=np.tri(t,dtype=bool)
    hints=np.memmap(here/"hints",mode="r",dtype="<i2")[t*1024:]
    maximum=0
    for layer,gain in enumerate(gains):
        a=[]
        for _ in range(6):
            x,hints,_=tensor(hints,t*1024)
            a.append(x)
        x=np.concatenate(a[:3],axis=1).reshape(t,24,128)
        g=np.repeat(gain[1024:1280].reshape(2,128),[16,8],axis=0)
        y,z=head(x,g,c,s,p,odd)
        q,k=z[:,:16],z[:,16:]
        assert np.array_equal(q,qr(x[:,:16].reshape(t,-1),gain[1024:1152],c,s))
        assert np.array_equal(k,qr(a[2],gain[1152:1280],c,s))
        v=a[3].reshape(t,8,128)
        vv=(v*v).sum(axis=2)
        symbol[-1].update(v_energy=int(vv.max()),v_over46=int((vv>=2**46).sum()))
        o=np.empty_like(q)
        for h in range(16):
            score=clipped_dot(q[:,h],k[:,h//2].T)
            gap=np.where(mask,np.where(mask,score,-2**62).max(axis=1,keepdims=True)-score,-1)
            weight=np.where(mask,lookup[(gap>>20).clip(0,4095)],0)
            den=weight.sum(axis=1,keepdims=True)
            num=clipped_dot(weight,v[:,h//2])
            o[:,h]=(2*num+den)//(2*den)
            slack=2*num+den-2*den*o[:,h]
            top=max(int(slack.max()),int((2*den-1-slack).max()))
            maximum=max(maximum,top)
            if case!="p1001":
                old=ref[case,layer,h]
                assert (int(gap.max()),int(den.max()),top)==tuple(int(old[f]) for f in ("max_gap","den_max","round_max"))
        for tag,vv in zip("XYZVO",(x,y,z,v,o)):project(tag,vv)
    assert len(hints)==r*(1 if case=="pmax" else 2)
    items=[r for r in filters if r["case"]==case]
    zitems=[r for r in items if r["mode"]!="Y"]
    ns=28*128*t
    assert sum(r["n"] for r in items)==96*ns
    parts={key:sum(r[key] for r in symbol if r["case"]==case) for key in ("fixed_h","grouped_h","h_bits")}
    retained=56*ns+28*8*t*t
    choices=[r for r in zitems if r['wide']]
    failed=sum(r["n"] for r in zitems if not r["wide"])
    hcost=parts['grouped_h']
    tcost=phase['grouped_t']
    assert sum(r["n"] for r in zitems)==72*ns
    prices.append(dict(case=case,t=t,pad=pad,planes=len(items),failed=sum(1-r['passed'] for r in items),
        peak=max(r["coeff"] for r in items),other_slacks=maximum,old=200*ns+28*8*t*t,
        old_padded=200*28*128*pad+28*8*pad*pad,loose_saved=sum(r["n"]*r["passed"] for r in items),
        fallback=sum(r["n"]*(1-r["passed"]) for r in zitems),loose_bytes=sum(r["passed"]*2431*4 for r in zitems),
        retained=retained,**parts,**phase,wide_failed=len(zitems)-len(choices),
        wide_fallback=failed,wide_bytes=4*2431*len(choices),wide_terms=(1024*25+384*37)*t*len(zitems),
        coarse=retained+failed+parts['fixed_h']+phase['t_pairs'],
        compact=retained+failed+hcost+tcost,compact_with_response=retained+failed+hcost+tcost+2*2431*len(choices),
        ratio=(retained+failed+hcost+tcost)/(200*ns+28*8*t*t)))
    print(case,prices[-1]["failed"],prices[-1]["fallback"],maximum,flush=True)
    for name,rows in zip(["filters","layers","classes","prices"],[filters,symbol,phases,prices]):save(name,rows)
