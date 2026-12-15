"""I0252. The verifier needs one slot. All shared challenges bind that slot."""
from pathlib import Path
import hashlib,json,struct,sys
here=Path(__file__).resolve().parent
for name in ('low-products','shift-opening','maverick-products'):
    sys.path.insert(0,str(here.parent/name))
import joint as j,low
from low import ZERO,ONE,P,sub,add,mul,scale,eq,dot,little,read,hash256 as H
from joint import r
L=24
RECORD=48+low.total(20)
SIDE=48*80+16+52*16
def start(pin):
    return H(b'I0252/local/v1'+j.start(pin)+bytes.fromhex(low.SCHEDULE))
def begin(base,s):return H(base+bytes([s]))
def prefix(base,st,d,c):return H(b'layer'+base+st+little([d,c]))
def nextcap(cap,st,v):return H(cap+st+little([v]))
def capitem(cap,head):
    u=struct.unpack('<8I',cap)
    return list(zip(u[::2],u[1::2]))+[head]
def headpoint(cap):return r.elements(H(b'head'+cap),10+198)
def kappa(st):return r.elements(st+b'layers',49)
def column(base,st):return H(b'column'+base+st)
def mix(y,values):
    a=eq(y)
    return ([dot(a,values[i:240:15]) for i in range(15)]
        +[dot(a[:5],values[i:360:24]) for i in range(240,264)]+[tuple(x) for x in values[360:]])
def install(base,st,point):
    assert len(point)==14
    basis=eq(point[10:])
    r.digest=j.digest
    r.bind=j.bind
    r.domain=lambda t:column(base,st)
    r.tags=lambda t:basis+basis[:5]
    j.old.rowpoint=lambda:point[:10]
def statement(domain,state,q,x,values):
    assert len(x)==10 and len(q)==20 and len(values)==373
    addr=q[:3]+q[8:15]+x+q[3:8]+q[15:]
    return H(domain+state)+little(addr)+little(values)
def size(s):
    return 4+48*(16+low.total(20)-32+7*32)+36*j.path_bytes(s)+34*32+373*16

def parse(pin,s,packet,side,counts=None):
    assert len(pin)==32 and 0<=s<24 and len(side)==SIDE
    off=0
    def take(n):
        nonlocal off
        a=packet[off:off+n]
        assert len(a)==n
        off+=n
        return a
    n,=struct.unpack('<I',take(4))
    assert 0<n<=1<<20 and len(packet)==size(s)+n
    base=start(pin)
    cap=begin(base,s)
    claims=[]
    if counts is not None:assert len(counts)==48
    for l in range(48):
        block=side[80*l:80*(l+1)]
        h,roots,c=block[:32],block[32:64],read(block[64:])[0]
        d=take(16)
        proof=roots+take(low.total(20)-32)
        _,_,st=low.verify(l,s,h,d,proof,None if counts is None else counts[l])
        d=read(d)[0]
        st=prefix(base,st,d,c)
        v=sub(c,d)
        for _ in range(7):
            raw=take(32)
            st,t=low.nextcoin(st,raw)
            v=j.advance(v,read(raw),t)
        cap=nextcap(cap,st,v)
        claims.append(v)
    head,*inputs=read(side[80*48:])
    claims.append(head)
    width=j.path_bytes(s)
    state=j.absorb(base,s,capitem(cap,head),take(width))
    value=dot(kappa(state),claims)
    x=[]
    q=[]
    for i in range(34):
        if i==14:
            domain=column(base,state)
            state=j.absorb(domain,s,[value],take(width))
        a,c=read(take(32))
        msg=[a,sub(value,a),c]
        state=j.absorb(state,s,msg,take(width))
        t=r.draw(state)
        value=r.evaluate(msg,t)
        (x if i<14 else q).append(t)
    values=read(take(373*16))
    assert value==dot(mix(x[10:],values),inputs)
    assert off==size(s)
    return statement(domain,state,q,x[:10],values),take(n)

def build(root):
    pin=bytes.fromhex((root/'pin.txt').read_text().strip())
    loc=(root/'prefix.bin').read_bytes()
    raw=(root/'transcripts.bin').read_bytes()
    ext=(root/'boundaries.bin').read_bytes()
    common=json.loads((root/'common.json').read_text())
    col=json.loads((root/'rounds.json').read_text())
    proof=(root/'proof.bin').read_bytes()
    assert len(raw)==48*24*RECORD and len(loc)==48*24*240 and len(ext)==24*848
    wire=[bytearray(struct.pack('<I',len(proof))) for s in range(L)]
    side=[bytearray() for s in range(L)]
    base=start(pin)
    for i in range(48*24):
        s=i%24
        p=raw[i*RECORD:(i+1)*RECORD]
        u=loc[i*240:(i+1)*240]
        wire[s].extend(p[32:48]+p[80:]+u[16:])
        side[s].extend(p[:32]+p[48:80]+u[:16])
    def emit(rows,send):
        assert len(rows)==24
        digests=[j.digest(s,row) for s,row in enumerate(rows)]
        for s in range(L):
            if send:wire[s].extend(little([rows[s][0],rows[s][2]]))
            wire[s].extend(j.path(digests,s))
    head=list(map(tuple,common['head']))
    emit([capitem(bytes.fromhex(h),q) for h,q in zip(common['caps'],head,strict=True)],False)
    assert len(common['rounds'])==14 and len(col['rounds'])==20
    for row in common['rounds']:emit(row,True)
    emit([[v] for v in col['anchors']],False)
    for row in col['rounds']:emit(row,True)
    for s in range(L):
        values=ext[s*848:(s+1)*848]
        assert read(values[:16])[0]==tuple(col['anchors'][s])
        side[s].extend(little([head[s]])+values[16:])
        wire[s].extend(little(col['model'])+proof)
        yield bytes(wire[s]),bytes(side[s])
