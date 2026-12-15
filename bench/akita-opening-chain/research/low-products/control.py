"""Unpaid host checks. Use the released parameter file and both signed rotation modes."""
from pathlib import Path
import ctypes as ct,hashlib,struct,sys
import numpy as np
import torch
import h100,trace,dense,sweep,worker,low
from low import f,ONE,ZERO,P,add,sub,mul,scale,poly,line,eq,dot,little
lib=ct.CDLL(sys.argv[1])
def addr(x):return ct.c_void_p(x.ctypes.data)
def pairs(a):return list(zip(a[::2],a[1::2],strict=True))

def host():
    p=h100.Parameters.read('policy.txt')
    ref=trace.IntegerModel(p,None,'cpu')
    assert len(trace.inputs()[1])==24
    ptx=Path("model.ptx").read_text()
    names=Path("dense.py").read_text().split('for name in "')[1].split('"')[0].split()
    assert len(names)==ptx.count('.visible .entry')==30
    assert all('.visible .entry '+n+'(' in ptx for n in names)
    c,s=map(lambda a:np.array(a,dtype='<i8'),sweep.j.trig())
    assert c.tolist()==ref.tables.cos.flatten().tolist() and s.tolist()==ref.tables.sin.flatten().tolist()
    rng=np.random.default_rng(251)
    sites=cells=0
    for l,roles in enumerate(low.roles):
        assert max(low.factor(l))<1<<31
        for name,tag in worker.tags.items():
            rows=sorted(q[1:] for q in roles if q[0]==tag)
            if not rows:continue
            k=getattr(p.layers[l],sweep.shifts[name])
            mode=(1 if p.layers[l].rp else 2) if name in ('Wq','Wk') else 0
            e=(28 if mode else 17)-k
            assert [q[0] for q in rows]==list(range(len(rows))) and all(q[2:]==(k,e) for q in rows)
            n=sum(q[1] for q in rows)
            pos=[0,1,128,1023][(sites+l)%4]
            z=rng.integers(-(1<<34),1<<34,n,dtype='<i8')
            half=1<<(k-1)
            z[:6]=[-half-1,-half,half-1,half,0,-1]
            actual=np.empty(n,dtype='<i4')
            lib.fixture(addr(z),n,k,e,mode,pos,addr(c),addr(s),addr(actual))
            y=ref._rotary(torch.from_numpy(z[None,:]),l,pos)[0].numpy() if mode else z
            assert np.array_equal(actual,((y+half)*(1<<e))%(1<<17))
            cells+=n
            sites+=1
    assert sites==408
    for i in range(64):
        a,b,x,y,w,r=f.elements(b'helper'+bytes([i]),6)
        if i<3:w=[ONE,ZERO,(P-1,0)][i]
        if i<2:r=[ONE,ZERO][i]
        args=np.array([a,b,x,y,w,r],dtype='<u8')
        out=np.zeros_like(args)
        lib.fixtureRound(addr(args),addr(args[4:]),addr(out))
        values=[mul(w,mul(a,b)),mul(w,mul(x,y)),mul(w,mul(sub(x,a),sub(y,b))),line(a,x,r),line(b,y,r)]
        assert out.tobytes()==little(values+[low.table([65537],[a,b])[0]])
    print('checked 30 kernel names, signed rounding sites',sites,'cells',cells,'arithmetic fixtures',64)

def proof(l):
    # Build full child vectors of the small tree. Retain the copy axis until level 8.
    slot=l%24
    keys=[None]*512
    counts=[0]*131072
    for i,(_,_,height,_,exp) in enumerate(low.roles[l]):
        for j,row in enumerate([0,127,128,1023]*2):
            if row>=height:continue
            t=((i>>1)+32*(i%2))*8+j
            keys[t]=((l*71113+t*3991)<<exp)%131072
            counts[keys[t]]+=1
    hist=struct.pack('<131072I',*counts)
    digest=low.hash256(hist)
    st,poles=low.begin(l,slot,digest,3)
    tape=bytearray()
    def send(a,b):
        nonlocal st
        raw=little((a,b))
        tape.extend(raw)
        st,t=low.nextcoin(st,raw)
        return t
    def leaf(z):
        return [ONE if k is None else sub(z,(k,0)) for k in keys]
    tree=[None]*10
    tree[9]=list(map(leaf,poles))
    for m in reversed(range(9)):
        n=1<<m
        tree[m]=[[mul(a,b) for a,b in zip(col[:n],col[n:],strict=True)] for col in tree[m+1]]
    roots=[col[0] for col in tree[0]]
    assert roots==low.table(counts,poles)
    t=send(*roots)
    claim=line(*roots,t)
    old=[t]
    inv=[pow(1<<q[4],-1,P) for q in low.roles[l]]
    for m in range(9):
        n=1<<m
        if m==8:
            t=old.pop()
            shift=line(*poles,t)
            a,b=leaf(shift)[:n],leaf(shift)[n:]
            claim=dot(eq(old),[mul(x,y) for x,y in zip(a,b,strict=True)])
        else:
            a=tree[m+1][0][:n]+tree[m+1][1][:n]
            b=tree[m+1][0][n:]+tree[m+1][1][n:]
        fresh=[]
        for i,r in enumerate(old):
            if m==8 and i==3:
                a=[scale(x,inv[2*j]) for j,x in enumerate(a)]
                b=[scale(y,inv[2*j+1]) for j,y in enumerate(b)]
            w=eq(old[i+1:])
            u,v=sub(ONE,r),r
            if m==8 and i>=3:
                g,h=low.factor(l)
                if i==7:u,v=scale(u,g),scale(v,h)
                else:w=[scale(x,g if j<len(w)//2 else h) for j,x in enumerate(w)]
            def evaluation(at):
                return dot(w,[mul(line(x,y,at),line(z,q,at)) for (x,y),(z,q) in zip(pairs(a),pairs(b),strict=True)])
            lo,hi,two=map(evaluation,[ZERO,ONE,(2,0)])
            assert claim==add(mul(u,lo),mul(v,hi))
            cur=scale(add(sub(two,add(hi,hi)),lo),(P+1)//2)
            at=send(lo if v!=ZERO else hi,cur)
            claim=evaluation(at)
            fresh.append(at)
            a,b=([line(x,y,at) for x,y in pairs(col)] for col in (a,b))
        assert len(a)==len(b)==1 and claim==mul(a[0],b[0])
        t=send(a[0],b[0])
        claim=line(a[0],b[0],t)
        old=fresh+[t] if m==8 else fresh[:-1]+[t,fresh[-1]]
    final=[scale(v,inv[2*((j>>3)%32)+(j>>8)]) for j,v in enumerate(leaf(shift))]
    direct=little([dot(eq(old),final)])
    assert little([claim])==direct
    raw=bytes(tape)
    assert low.verify(l,slot,digest,direct,raw,hist,3)==(old,shift,st)
    return low.negative(l,slot,digest,direct,raw,3)

host()
n=sum(proof(l) for l in range(48))
assert n==48*16
print('48 paired product descents, public roots and direct endpoints, rejected',n)
print('transcript bytes',low.total(3),'for 3 row/time bits and',low.total(20),'for 20')
