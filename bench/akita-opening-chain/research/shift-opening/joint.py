"""I0246 public transcript. The registration tag stays fixed across online protocols."""
from pathlib import Path
import functools,hashlib,json,math,struct,sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'maverick-products'))
import boundary as old
r=old.r
P,L=r.P,r.L
ONE,ZERO=r.ONE,r.ZERO
H,add,sub,mul=r.hash256,r.add,r.sub,r.mul
def scale(x,n):return (x[0]*n%P,x[1]*n%P)
if not __debug__:raise RuntimeError("assertions are required")
ROT='e6cd2ef257f11cceb7415440c46e0289e7e46c53b7a9326bdea03902d18cfb4b'
LABEL=b'I0246/logup17/w13/24/v1'
@functools.lru_cache(maxsize=1)
def trig():
    a=[float(t)*math.pow(500000.,-2.*j/128) for t in range(1024) for j in range(64)]
    def nearest(x):return (1 if x>=0 else -1)*math.floor(abs(x)+0.5)
    c=[nearest(4096*math.cos(x)) for x in a]
    s=[nearest(4096*math.sin(x)) for x in a]
    assert hashlib.sha256(struct.pack('<131072h',*(c+s))).hexdigest()==ROT
    return c,s

def digest(s,item):
    return H(bytes((0,s,len(item)))+r.little(item))
def parent(a,b):return H(b'\x01'+a+b)
def follow(state,root):return H(b'\x02'+state+root)
def tree(items):
    assert len(items)==24
    levels=[items]
    for _ in range(3):
        row=levels[-1]
        levels.append([parent(x,y) for x,y in zip(row[::2],row[1::2],strict=True)])
    a,b,c=levels[-1]
    ab=parent(a,b)
    return parent(ab,c),levels,ab
def path(items,s):
    _,levels,ab=tree(items)
    rest=[levels[-1][(s>>3)^1],levels[-1][2]] if s<16 else [ab]
    return b''.join([levels[i][(s>>i)^1] for i in range(3)]+rest)
def path_bytes(s):return 32*(5 if s<16 else 4)
def absorb(state,s,item,sibs):
    assert 0<=s<L and len(sibs)==path_bytes(s)
    x=digest(s,item)
    for i in range(len(sibs)//32):
        y=sibs[32*i:32*i+32]
        left=((s>>i)&1) if i<3 else ((s>>3)&1 if i==3 and s<16 else int(s>=16))
        x=parent(y,x) if left else parent(x,y)
    return follow(state,x)
def bind(state,items):return follow(state,tree(items)[0])
def group(state,values):
    return bind(state,[digest(s,m) for s,m in enumerate(values)])
def start(pin):
    assert len(pin)==32
    return H(LABEL+old.TAG+pin+old.REQUESTS+bytes.fromhex(ROT))
def initial(v):return add(sub(v[1],v[0]),v[2])
def advance(v,p,x):
    return r.evaluate([p[0],sub(v,p[0]),p[1]],x)
def multiplier0(origin,point):
    a,b=initial_weights(origin)
    return mul(r.dot(a,r.eq(point[:7])),r.dot(b,r.eq(point[7:])))
@functools.lru_cache(maxsize=2)
def initial_weights(origin):
    return r.eq(r.elements(origin+b'row',7)),r.eq(r.elements(origin+b'time',10))
def coefficients(origin):
    c,s=trig()
    a,b=initial_weights(origin)
    def rot(j):
        i,t=j%128,j//128
        h=t*64+i//2
        return mul(b[t],add(scale(a[i],c[h]),scale(a[i^1],s[h] if i%2==0 else -s[h])))
    return [mul(w,x) for w in b for x in a]+[rot(j) for j in range(1<<17)]
@functools.lru_cache(maxsize=4)
def multiplier1(origin,point):
    # Independent contraction of the two parity components, then frequency and time.
    a,b=initial_weights(origin)
    u,v=r.eq(point[:7]),r.eq(point[7:])
    c,s=trig()
    left=[add(mul(u[i],a[i]),mul(u[i+1],a[i+1])) for i in range(0,128,2)]
    right=[sub(mul(u[i],a[i+1]),mul(u[i+1],a[i])) for i in range(0,128,2)]
    out=ZERO
    for t in range(1024):
        x=y=0
        for j in range(64):
            h=t*64+j
            x+=c[h]*left[j][0]+s[h]*right[j][0]
            y+=c[h]*left[j][1]+s[h]*right[j][1]
        out=add(out,mul(mul(v[t],b[t]),(x%P,y%P)))
    return out
def tags0(origin):return r.elements(origin+b'tag',21)
def routed(origin,alpha):return [mul(alpha,x) for x in tags0(origin)]
def combine(origin,alpha,y):
    w=routed(origin,alpha)
    return ([r.dot(w[:16],y[i:240:15]) for i in range(15)]
        +[r.dot(w[16:],y[i:360:24]) for i in range(240,264)]+list(y[360:]))
def session(origin,state):return H(b'\x03'+origin+state)
def statement(origin,last,point,state,q,values):
    assert len(point)==17 and len(q)==20 and len(values)==373
    alpha=multiplier0(origin,point)
    beta=multiplier1(origin,tuple(point))
    seed=H(b'\x04'+session(origin,last)+state+r.little([alpha,beta]))
    rows=point[:7]+r.elements(origin+b'row',10)[7:]
    y=q[:3]+q[8:15]+rows+q[3:8]+q[15:]
    return seed+r.little(y)+r.little(values)

# In the worker, install the common post-lookup point into the original column engine.
def begin(pin):
    global origin,first,oldrow,oldtime,pole
    origin=start(pin)
    first=True
    oldrow=r.elements(origin+b'row',10)
    oldtime=r.elements(origin+b'time',10)
    pole=r.elements(origin+b'pole',1)[0]
    assert pole[1]!=0
    r.digest=digest
    r.bind=bind
def factor(p,name,l):
    if first:return ONE
    if name in ('Wq','Wk'):return beta if p.layers[l].rp else scale(alpha,4096)
    return alpha
def install(last,point,a,b):
    global first,alpha,beta
    assert a==multiplier0(origin,point) and b==multiplier1(origin,tuple(point))
    first=False
    alpha,beta=a,b
    r.domain=lambda t:session(origin,last)
    r.tags=lambda t:routed(origin,a)
    old.rowpoint=lambda:point[:7]+oldrow[7:]
    old.to_statement=lambda state,q,values:statement(origin,last,point,state,q,values)
    return point[7:]

def parse(pin,s,packet,expected):
    assert len(expected)==55*16 and 0<=s<L
    fields=old.fields
    witness=fields(expected)
    origin=start(pin)
    step=path_bytes(s)
    fixed=4+37*32+39*step+373*16
    assert len(packet)>fixed
    length=struct.unpack_from('<I',packet)[0]
    assert 0<length<=1<<20 and len(packet)==fixed+length
    off=4
    def take(n):
        nonlocal off
        p=packet[off:off+n]
        off+=n
        assert len(p)==n
        return p
    state=absorb(origin,s,witness[:3],take(step))
    v=initial(witness)
    point=[]
    for _ in range(17):
        msg=fields(take(32))
        state=absorb(state,s,msg,take(step))
        point.append(r.draw(state))
        v=advance(v,msg,point[-1])
    last=state
    state=absorb(session(origin,last),s,[v],take(step))
    q=[]
    for _ in range(20):
        a,b=fields(take(32))
        msg=[a,sub(v,a),b]
        state=absorb(state,s,msg,take(step))
        q.append(r.draw(state))
        v=r.evaluate(msg,q[-1])
    values=fields(take(373*16))
    assert off==fixed
    assert v==r.dot(combine(origin,multiplier0(origin,point),values),witness[3:])
    return statement(origin,last,point,state,q,values),take(length)

def build(pub):
    pre=json.loads((pub/'prefix.json').read_text())
    col=json.loads((pub/'rounds.json').read_text())
    boundary=(pub/'boundaries.bin').read_bytes()
    proof=(pub/'proof.bin').read_bytes()
    state=start(bytes.fromhex((pub/'pin.txt').read_text()))
    chunks=[[struct.pack('<I',len(proof))] for s in range(L)]
    def emit(st,rows,kind):
        assert len(rows)==L
        items=[digest(s,row) for s,row in enumerate(rows)]
        for s,row in enumerate(rows):
            if kind:chunks[s].append(r.little([row[0],row[-1]]))
            chunks[s].append(path(items,s))
        return bind(st,items)
    inp=pre['inputs']
    assert len(pre['rounds'])==17 and len(col['rounds'])==20 and len(boundary)==24*848
    state=emit(state,inp,0)
    values=list(map(initial,inp))
    for rows in pre['rounds']:
        state=emit(state,rows,1)
        values=[advance(v,m,r.draw(state)) for v,m in zip(values,rows,strict=True)]
    assert values==list(map(tuple,col['anchors']))
    state=emit(session(start(bytes.fromhex((pub/'pin.txt').read_text())),state),[[v] for v in values],0)
    for rows in col['rounds']:
        assert all(add(m[0],m[1])==v for m,v in zip(rows,values,strict=True))
        state=emit(state,rows,1)
        values=[r.evaluate(m,r.draw(state)) for m in rows]
    for s in range(L):
        ext=boundary[s*848:(s+1)*848]
        assert r.little([col['anchors'][s]])==ext[:16]
        yield b''.join(chunks[s])+r.little(col['model'])+proof,r.little(inp[s])+ext[16:]

def audit(pub):
    pin=bytes.fromhex((pub/'pin.txt').read_text())
    good=set()
    sizes=[]
    digests=[]
    changes=0
    for s,(packet,expected) in enumerate(build(pub)):
        good.add(parse(pin,s,packet,expected))
        step=path_bytes(s)
        sizes.append(len(packet))
        digests.append(H(packet).hex())
        def reject(slot=s,raw=packet,local=expected,tag=pin):
            nonlocal changes
            try:parse(tag,slot,raw,local)
            except AssertionError:changes+=1;return
            raise AssertionError(('accepted alteration',s))
        def flip(x,j):return x[:j]+bytes([x[j]^1])+x[j+1:]
        reject((s+1)%24)
        reject(tag=flip(pin,0))
        reject(raw=packet[:-1])
        reject(raw=packet+b'\0')
        reject(raw=packet[:4+step]+struct.pack('<Q',P)+packet[12+step:])
        start2=4+step+17*(step+32)
        for j in [4,4+step,4+step+16,4+step+32,start2,start2+step,start2+step+32,len(packet)-len(next(iter(good))[1])-16]:
            reject(raw=flip(packet,j))
        for j in [0,16,32,48,864]:reject(local=flip(expected,j))
    assert len(good)==1
    return dict(slots=L,negative=changes,sizes=sizes,external_bytes=880,digests=digests)
