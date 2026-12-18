"""Independent small scalar prover. No priced query, lookup or device implementation."""
import hashlib
import sys
from pathlib import Path

exec(Path(__file__).with_name('paired_scatter.py').read_text().split('def diagonal(')[0])
out = Path(sys.argv[1])
out.mkdir(exist_ok=True)
d,c,cut=9,5,4


def enc(x):
    return struct.pack('<QQ', x.a, x.b)


def emit(*xs):
    packet.extend(b''.join(map(enc,xs)))


def coins(n=1):
    global chain,pos
    message=packet[pos:]
    pos=len(packet)
    data=hashlib.shake_256(b'Q4Step01'+chain+struct.pack('<QQ',n,len(message))+message).digest(32+16*n)
    chain=data[:32]
    values=list(struct.iter_unpack('<QQ',data[32:]))
    assert all(max(a,b)<p for a,b in values)
    return [E(a,b) for a,b in values]


def walk_step(w,v):
    # A coroutine pauses at every challenge, including the final child bit.
    assert len(v)==2<<len(w)
    r=[]
    for j,x in enumerate(w):
        a,b=E(),E()
        for i in range(len(v)//4):
            left,right,u,t=v[4*i:4*i+4]
            z=chi(w[j+1:],i)
            a+=z*(left*right if x!=0 else u*t)
            b+=z*(u-left)*(t-right)
        if j:emit(a)
        emit(b)
        t=yield
        r.append(t)
        v=[v[i]+t*(v[i+2]-v[i]) for k in range(0,len(v),4) for i in (k,k+1)]
    emit(*v)
    t=yield
    return [t]+r


def advance(it):
    next(it)
    while True:
        try:it.send(coins()[0])
        except StopIteration as e:return e.value


def ascend(rows):
    layers=[rows]
    while len(rows)>1:
        rows=[x*y for x,y in zip(rows[::2],rows[1::2])]
        layers.append(rows)
    return layers[::-1]


def upper(trees,height):
    n=len(trees)
    cells=sum([t[height] for t in trees],[])+[E(1)]*((16-n)<<height)
    above=ascend(cells)
    assert above[cut]==[t[0][0] for t in trees]+[E(1)]*(16-n)
    emit(*above[cut][:n])
    x=coins(cut)
    for layer in above[cut+1:]:x=advance(walk_step(x,layer))
    return x[:height]


def lower(tree,x):
    level=len(x)
    emit(*(sum(chi(x[1:],k)*v for k,v in enumerate(tree[level][j::2])) for j in [0,1]))
    for layer in tree[level+1:-1]:x=advance(walk_step(x,layer))
    return walk_step(x,tree[-1])


for n in [1,2,8,15,16]:
    chain=hashlib.sha256(b'small-forest'+bytes([n])).digest()
    packet=bytearray(chain)
    pos=32
    refs=bytearray()
    a,b=([ascend([draw() for _ in range(1<<h)]) for _ in range(n)] for h in [d,c])
    xa,xb=upper(a,d-cut),upper(b,c-1)
    for u,v in zip(a,b):
        s,t=lower(u,xa),lower(v,xb)
        next(t)
        next(s)
        xs=[]
        for j in range(d):
            r=coins()[0]
            if j<c:
                try:t.send(r)
                except StopIteration:assert j==c-1
            try:s.send(r)
            except StopIteration:assert j==d-1
            xs.append(r)
        x=[xs[-1]]+xs[:-1]
        refs.extend(enc(u[0][0]*v[0][0]))
        for w,h in [(u,d),(v,c)]:
            refs.extend(enc(-sum(chi(x[:h],i)*a for i,a in enumerate(w[-1]))))
    fields=d*d+(c-1+cut)**2-2*cut**2+n*(5+cut*(2*d-cut)+2*c)
    assert len(packet)==32+fields*16
    (out/f'tiny-{n}.bin').write_bytes(packet)
    (out/f'tiny-{n}.ref').write_bytes(refs+chain)
    print('small',n,fields,len(packet))
