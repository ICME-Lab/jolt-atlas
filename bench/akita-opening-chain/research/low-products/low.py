"""I0251. Public comparison and local verifier over the fixed diagnostic field."""
from pathlib import Path
import csv,hashlib,struct,sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'single-root'))
import check as f
from check import ONE,ZERO,P,add,sub,mul,little,hash256,eq,dot
if not __debug__:raise RuntimeError('checks require assertions')
HERE=Path(__file__).resolve().parent
SCHEDULE='e1a752c6c51a1a9c533133491f473c810ef38464e4f88aadb26debaaa4ae5fbc'
INPUTS='de6c61f1258eedd3fc390a3ba3a49d8d6e39c11d2aa7384ab989b748cf395802'
SOURCE='8eb2316c2e8b1566df6e50d11052113ba232f777aa0dd1b6c59969b0a9ffc392'
LABEL=b'I0251/product/e2/paired/v1'+bytes.fromhex(SOURCE+INPUTS+SCHEDULE)
path=HERE/'layout.csv'
if not path.exists():path=HERE.parents[1]/'results/late-scale/layout.csv'
assert hashlib.sha256(path.read_bytes()).hexdigest()==SCHEDULE
roles=[[] for _ in range(48)]
for row in csv.DictReader(path.open()):
    l,i=int(row['layer']),int(row['role'])
    assert len(roles[l])==i
    roles[l].append((row['site'],*(int(row[k]) for k in ('piece','live_rows','shift','exponent'))))
def scale(x,k):return x[0]*k%P,x[1]*k%P
def inv(x):
    a,b=x
    return scale((a,-b),pow((a*a-2*b*b)%P,-1,P))
def line(x,y,t):return add(x,mul(t,sub(y,x)))
def poly(x,y,k,t):return add(line(x,y,t),mul(mul(t,sub(t,ONE)),k))
def read(data):
    values=list(struct.iter_unpack('<QQ',data))
    assert all(a<P and b<P for a,b in values)
    return values
def mass(l):return 49*(1<<20)+(l%2)*(1<<17)
def factor(l):
    e=[row[-1] for row in roles[l]]
    sums=[x+y for x,y in zip(e[::2],e[1::2],strict=True)]
    assert sums==[sums[0]]*16+[sums[16]]*16
    return (1<<sums[0],1<<sums[16])
def active(l,pt,bits):
    # The two live rows of a pair intersect on min(left height,right height).
    # The reduced host fixture uses rows 0,127,128,1023 at two times.
    assert bits in (20,3)
    mask=eq(pt[7:10])[0] if bits==20 else sub(ONE,pt[1])
    v={0:ZERO,128:mask,1024:ONE}
    return dot(eq(pt[bits:bits+5]),[v[min(a[2],b[2])] for a,b in zip(roles[l][::2],roles[l][1::2])])
def begin(l,s,h,bits):
    assert len(h)==32 and 0<=s<24 and 0<=l<48
    st=hash256(LABEL+bytes([bits,l,s])+h)
    return st,f.elements(st,2)
def nextcoin(state,raw):
    assert len(raw)==32
    st=hash256(state+raw)
    return st,f.elements(st,1)[0]
def total(bits):
    n=bits+5
    return 32*(1+(n*(n+1))//2+n+n+1)
def table(values,shifts):
    def power(a,n):
        y=ONE
        while n:
            if n&1:y=mul(y,a)
            a=mul(a,a)
            n>>=1
        return y
    out=[ONE,ONE]
    for i,n in enumerate(values):
        if not n:continue
        for j,z in enumerate(shifts):
            out[j]=mul(out[j],power(sub(z,(i,0)),n))
    return out
def verify(l,s,h,expected,blob,histogram=None,bits=20):
    assert len(blob)==total(bits) and len(expected)==16
    st,(a,b)=begin(l,s,h,bits)
    first=read(blob[:32])
    if histogram is not None:
        assert len(histogram)==4<<17 and hash256(histogram)==h
        counts=struct.unpack('<131072I',histogram)
        assert sum(counts)==(mass(l) if bits==20 else 49*8+4*(l%2))
        assert table(counts,(a,b))==first
    st,t=nextcoin(st,blob[:32])
    claim=line(*first,t)
    old=[t]
    off=32
    bottom=bits+5
    g,k=factor(l)
    for level in range(bottom+1):
        if level==bottom:
            last=old.pop()
            shift=line(a,b,last)
            term=mul(mul(last,sub(ONE,last)),mul(sub(b,a),sub(b,a)))
            claim=sub(claim,mul(term,active(l,old,bits)))
        assert len(old)==level+(level<bottom)
        point=[]
        for i,r in enumerate(old):
            raw=blob[off:off+32]
            m,c=read(raw)
            off+=32
            u,v=sub(ONE,r),r
            if level==bottom and i==bottom-1:u,v=scale(u,g),scale(v,k)
            if v!=ZERO:lo,hi=m,mul(sub(claim,mul(u,m)),inv(v))
            else:lo,hi=mul(sub(claim,mul(v,m)),inv(u)),m
            st,t=nextcoin(st,raw)
            claim=poly(lo,hi,c,t)
            point.append(t)
        raw=blob[off:off+32]
        x,y=read(raw)
        off+=32
        assert mul(x,y)==claim,('terminal',l,s,level)
        st,t=nextcoin(st,raw)
        claim=line(x,y,t)
        old=point[:-1]+[t,point[-1]] if level<bottom else point+[t]
    assert off==len(blob) and little([claim])==expected
    return old,shift,st

def negative(l,s,h,expected,raw,bits=20):
    bad=0
    def flip(b,i):return b[:i]+bytes([b[i]^1])+b[i+1:]
    def reject(*args):
        nonlocal bad
        try:verify(*args,bits=bits)
        except AssertionError:
            bad+=1
            return
        raise AssertionError('accepted change')
    for i in (0,16,32,64,128,len(raw)-64,len(raw)-48,len(raw)-32,len(raw)-16):
        reject(l,s,h,expected,flip(raw,i))
    for z in (raw[:-1],raw+b'x',struct.pack('<Q',P)+raw[8:]):
        reject(l,s,h,expected,z)
    reject(l,(s+1)%24,h,expected,raw)
    reject((l+1)%48,s,h,expected,raw)
    reject(l,s,flip(h,0),expected,raw)
    reject(l,s,h,flip(expected,0),raw)
    return bad
