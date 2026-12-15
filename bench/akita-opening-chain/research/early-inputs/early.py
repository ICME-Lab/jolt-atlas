"""I0253 public relative column order, local reads and downstream transcript."""
from pathlib import Path
import csv,functools,hashlib,json,struct,sys
from typing import NamedTuple
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'reunite'))
import merge as m
from merge import low,j,r,eq,dot,sub,add,mul,scale,read,little,ZERO,ONE,H
L=24
CAT='e048fe202cd24b3f65bff75a999c8c96abf0e402df32f9a621f4acaf5055f1dd'
path=here/'pieces.csv'
if not path.exists():path=here.parents[1]/'results/single-root/pieces.csv'
assert hashlib.sha256(path.read_bytes()).hexdigest()==CAT
def start(pin):return H(b'I0253/early/v1'+m.start(pin)+bytes.fromhex(CAT))
def stepbase(base,l):return H(b'local'+base+bytes([l]))
def finish(cap,state,a,x):return H(b'early'+cap+state+little([a]+x))
def route(l):return l<48 and l%2==1
def rotary(l):return l<48 and l%4!=3
def bits(l):return 13 if l==48 else 20 if route(l) else 14
def nf(l):return 1 if l==48 else 4+int(rotary(l))+2*route(l)
def bases(l):
    return [(0,0,5120),(1,0,5120),(2,0,5120),(4,0,8192 if route(l) else 16384)]+(
           [(0,1,5120)] if rotary(l) else [])+([(3,3,5120),(5,4,8192)] if route(l) else [])
class Bank(NamedTuple):
    name:str
    ne:int
    k:int
    ny:int
    first:int
    kind:int
    family:int
    slots:tuple
    begin:int
    def count(self):return len(self.slots)
    def indices(self):return range(self.begin,self.begin+self.count())
# kind 0 ordinary, 1 routed gate/up, 2 shared down, 3 routed down.
semantic=dict(Q=0,K=5,V=6,O=7,G=12,U=28,GR=20,UR=36,D=44,R=49)
desc=dict(attn_q=('Wq',0),attn_k=('Wk',5),attn_v=('Wv',6),attn_output=('Wo',7),
    ffn_gate=('Wg',12),ffn_up=('Wu',28),ffn_gate_inp=('Wr',49),ffn_down=('Wd',44),
    ffn_gate_exps=('Wgr',20),ffn_up_exps=('Wur',36),ffn_down_exps=('Wdr',44))
def catalog():
    raw=[{} for _ in range(49)]
    for row in csv.DictReader(path.open()):
        name=row['tensor']
        if name=='output.weight':l,t,f=48,'Wh',0
        else:
            prefix,l,label,_=name.split('.')
            assert prefix=='blk'
            l=int(l)
            t,f=desc[label.removesuffix('_shexp')]
        raw[l].setdefault((t,f),[]).append(row)
    out=[]
    for l,groups in enumerate(raw):
        banks=[]
        dc=0
        for (name,i),rows in groups.items():
            a=rows[0]
            k,ne,ny=map(lambda key:int(a[key]),('inputs','experts','outputs'))
            assert len(rows)==(ny+1023)//1024 and k%1024==0 and k*ne<=1<<bits(l)
            kind=1 if name in ('Wgr','Wur') else 2 if name=='Wd' else 3 if name=='Wdr' else 0
            fam={'Wq':4*int(rotary(l)),'Wk':4*int(rotary(l)),'Wv':0,'Wo':1,'Wg':2,'Wu':2,'Wr':2,
                'Wd':3,'Wgr':nf(l)-2,'Wur':nf(l)-2,'Wdr':nf(l)-1,'Wh':0}[name]
            if ne==1:
                slots=tuple(int(row['first_slab'])-321*1024 for row in rows)
                assert min(slots)>=39*1024
            else:
                assert ne==128 and route(l)
                base=(l//2)*ne*(k//1024)
                slots=(base+(15*1024 if kind==3 else 0),)*len(rows)
                for q,row in enumerate(rows):
                    b0=240 if kind==3 else 120 if name=='Wur' else 0
                    assert int(row['first_slab'])==base+(b0+(24 if kind==3 else 15)*q)*1024
            banks.append(Bank(name,ne,k,ny,i,kind,fam,slots,dc))
            dc+=len(rows)
        assert set(b.family for b in banks)==set(range(nf(l)))
        out.append(banks)
    return out
banks=catalog()
width=[sum(b.count() for b in layer) for layer in banks]
assert sum(map(nf,range(49)))==277 and sum(width)==2694
def grid(l):
    for b in banks[l]:
        if b.name=='Wur':continue
        n=b.k//1024
        for j,i in enumerate(b.indices()):
            if b.ne>1 and j:continue
            for d in range(n*b.ne):
                yield b.slots[j]+d,i,(d%n)*b.ne+d//n
def tags(l,p):
    a=[ZERO]*50
    for t,(name,q,h,_,_) in zip(eq([p[25]]+p[20:25]),low.roles[l],strict=True):
        if h:a[semantic[name]+q]=t
    return a
def attrs(l,old,t,point):
    a=dot(eq(old),eq(point[:10]))
    y=eq(point[10:])
    ordinary=mul(a,y[0])
    gate=mul(a,dot(y,t[20:28]+t[36:44])) if route(l) else ZERO
    down=mul(a,dot(y[:5],t[44:49])) if l!=48 else ZERO
    main=[]
    wire=[]
    for bank in banks[l]:
        plain=bank.name in ('Wq','Wk') and not rotary(l)
        for i in range(bank.count()):
            if bank.kind==0:
                c=mul(ordinary,t[bank.first+i])
                if plain:c=scale(c,4096)
                main.append(c)
                wire.append(c)
            else:
                v=gate if bank.kind==1 else down
                j0=i+(8 if bank.name=='Wur' else 0)
                main.append(v)
                wire.append(mul(v,y[j0]))
    return main,wire
def amounts(l,bare,values):
    return [mul(bare[i],values[b.family]) for b in banks[l] for i in b.indices()]
def global_factors(l,x,y,s,row):
    p,w=eq(x[:10]),eq(x[10:])
    a=mul(s,dot(p,eq(y[:10])))
    v=eq(y[10:])
    direct=mul(a,w[0])
    g=mul(a,dot(w,v))
    d=mul(a,dot(w[:5],v[:5]))
    return [mul(row[i],direct if b.kind==0 else g if b.kind==1 else
        mul(d,w[j0]) if b.kind==2 else d) for b in banks[l] for j0,i in enumerate(b.indices())]

@functools.lru_cache(maxsize=50)
def overlap(l,q,final):
    feat=dot(eq(q[:10]),eq(final[:3]+final[8:15]))
    rel,phys=eq(q[10:]),eq(final[3:8]+final[15:])
    sums={}
    for at,i,r0 in grid(l):
        key=(at>>10,i)
        sums[key]=add(sums.get(key,ZERO),mul(rel[r0],phys[at&1023]))
    return [(f,i,mul(feat,w)) for (f,i),w in sums.items()]
def reconstructed(points,final,mix,query,scalars):
    result=[ZERO]*52
    for l,(p,q) in enumerate(points):
        w=global_factors(l,final,p,mix[l],scalars[l])
        for f,i,v in overlap(l,tuple(q),tuple(query)):
            result[f]=add(result[f],mul(w[i],v))
    return result

SIDE=48*80+16+277*16
def size(s):
    a=sum((14+bits(l))*(32+j.path_bytes(s))+j.path_bytes(s) for l in range(49))
    return m.size(s)+a

def parse(pin,s,packet,side,counts=None,return_inputs=False):
    assert len(pin)==32 and 0<=s<24 and len(side)==SIDE
    off=0
    def take(n):
        nonlocal off
        x=packet[off:off+n]
        assert len(x)==n
        off+=n
        return x
    length,=struct.unpack('<I',take(4))
    assert 0<length<=1<<20 and len(packet)==size(s)+length
    head,*xs=read(side[48*80:])
    assert len(xs)==277
    base=start(pin)
    cap=m.begin(base,s)
    claims=[]
    coefs=[]
    points=[]
    w=j.path_bytes(s)
    def rounds(st,value,n):
        v=[]
        for _ in range(n):
            a,c=read(take(32))
            msg=[a,sub(value,a),c]
            st=j.absorb(st,s,msg,take(w))
            v.append(r.draw(st))
            value=r.evaluate(msg,v[-1])
        return st,value,v
    if counts is not None:assert len(counts)==48
    for l in range(49):
        if l<48:
            block=side[l*80:(l+1)*80]
            c=read(block[64:])[0]
            d=take(16)
            packet0=block[32:64]+take(low.total(20)-32)
            p,_,st=low.verify(l,s,block[:32],d,packet0,None if counts is None else counts[l])
            t=tags(l,p)
            d=read(d)[0]
            st=m.prefix(base,st,d,c)
            value=sub(c,d)
            old=[]
            for _ in range(7):
                raw=take(32)
                st,v=low.nextcoin(st,raw)
                old.append(v)
                value=j.advance(value,read(raw),v)
            cap=m.nextcap(cap,st,value)
            old+=p[7:10]
        else:
            spec=m.headpoint(cap)
            old,t=spec[:10],spec[10:]
            value=head
        st=j.absorb(stepbase(base,l),s,m.capitem(cap,value),take(w))
        st,value,p=rounds(st,value,14)
        st,value,q=rounds(st,value,bits(l))
        vals,xs=xs[:nf(l)],xs[nf(l):]
        cap=finish(cap,st,value,vals)
        coefs.append(amounts(l,attrs(l,old,t,p)[0],vals))
        claims.append(value)
        points.append((p,q))
    assert not xs
    st=j.absorb(base,s,m.capitem(cap,head),take(w))
    mix=m.kappa(st)
    st,value,final=rounds(st,dot(mix,claims),14)
    domain=m.column(base,st)
    st=j.absorb(domain,s,[value],take(w))
    st,value,q=rounds(st,value,20)
    values=read(take(373*16))
    late=reconstructed(points,final,mix,q,coefs)
    assert value==dot(m.mix(final[10:],values),late)
    assert off==size(s)
    ans=m.statement(domain,st,q,final[:10],values),take(length)
    return (ans,late) if return_inputs else ans

def build(root):
    loc=(root/'prefix.bin').read_bytes()
    lowproof=(root/'transcripts.bin').read_bytes()
    early=(root/'early.bin').read_bytes()
    common=json.loads((root/'common.json').read_text())
    col=json.loads((root/'rounds.json').read_text())
    proof=(root/'proof.bin').read_bytes()
    assert len(lowproof)==48*24*m.RECORD and len(loc)==48*24*240
    wire=[bytearray(struct.pack('<I',len(proof))) for _ in range(L)]
    side=[bytearray() for _ in range(L)]
    head=list(map(tuple,common['head']))
    held=[bytearray(little([v])) for v in head]
    def emit(rows,send):
        digests=[j.digest(s,row) for s,row in enumerate(rows)]
        for s in range(L):
            if send:wire[s].extend(little([rows[s][0],rows[s][2]]))
            wire[s].extend(j.path(digests,s))
    offset=0
    for l in range(49):
        if l<48:
            for s in range(L):
                i=24*l+s
                item=lowproof[i*m.RECORD:(i+1)*m.RECORD]
                v=loc[i*240:(i+1)*240]
                wire[s].extend(item[32:48]+item[80:]+v[16:])
                side[s].extend(item[:32]+item[48:80]+v[:16])
        first=[]
        for s in range(L):
            chunk=early[offset:offset+48]
            offset+=48
            first.append(m.capitem(chunk[:32],read(chunk[32:])[0]))
        emit(first,False)
        for _ in range(14+bits(l)):
            emit([read(early[offset+48*s:offset+48*s+48]) for s in range(L)],True)
            offset+=48*L
        for s in range(L):
            held[s].extend(early[offset:offset+16*nf(l)])
            offset+=16*nf(l)
    assert offset==len(early)
    emit([m.capitem(bytes.fromhex(c),v) for c,v in zip(common['caps'],head,strict=True)],False)
    for row in common['rounds']:emit(row,True)
    emit([[v] for v in col['anchors']],False)
    for row in col['rounds']:emit(row,True)
    for s in range(L):
        wire[s].extend(little(col['model'])+proof)
        yield bytes(wire[s]),bytes(side[s]+held[s])
