"""Exact paired-head algebra checks and schedule counts for I0762."""
from collections import defaultdict
import csv
from itertools import product
import math
from pathlib import Path
import random
import struct
import tarfile

import numpy as np

root = Path(__file__).resolve().parents[2]/'results/qwen3-4b'
dest = root/'paired-scatter'
dest.mkdir(exist_ok=True)
rand = random.Random(762)
p = 2**64-59
assert pow(2,(p-1)//2,p) == p-1


class E:
    __slots__ = ('a','b')

    def __init__(self,a=0,b=0):
        self.a = a%p
        self.b = b%p

    def __add__(x,y):
        return E(x.a+y.a,x.b+y.b) if isinstance(y,E) else E(x.a+y,x.b)

    __radd__ = __add__

    def __neg__(x):
        return E(-x.a,-x.b)

    def __sub__(x,y):
        return x + (-y)

    def __rsub__(x,y):
        return (-x) + y

    def __mul__(x,y):
        if not isinstance(y,E):
            return E(x.a*y,x.b*y)
        return E(x.a*y.a+2*x.b*y.b,x.a*y.b+x.b*y.a)

    __rmul__ = __mul__

    def __pow__(x,n):
        if n == -1:
            return E(x.a,-x.b)*pow((x.a*x.a-2*x.b*x.b)%p,-1,p)
        assert n>=0
        v = E(1)
        while n:
            if n&1:
                v *= x
            n >>= 1
            x *= x
        return v

    def __eq__(x,y):
        return (x.a,x.b)==((y.a,y.b) if isinstance(y,E) else (y%p,0))


def draw():
    return E(rand.randrange(p),rand.randrange(p))


def dot(x,y):
    assert len(x)==len(y)
    return sum(a*b for a,b in zip(x,y))


def chi(xs,i):
    return math.prod(v if (i>>j)&1 else 1-v for j,v in enumerate(xs))


def diagonal(rows,weights,table,r,arity):
    # Check the entire sent polynomial and then both rational identities.
    v = [E()]*(2*arity-1)
    late = defaultdict(E)
    paid = []
    for i,x in enumerate(rows):
        w = weights[i]
        assert len(w)==arity
        f = table.get(x,[E()]*arity)
        for l,a in enumerate(w):
            for j,b in enumerate(f):
                v[l+arity-1-j] += a*b
        y = dot(w,[r**k for k in range(arity)])
        paid.append(y)
        if x in table:
            late[x] += y
    assert dot(v,[r**k for k in range(len(v))])==sum(
        late[x]*dot(f[::-1],[r**k for k in range(arity)]) for x,f in table.items())
    passed = True
    for _ in range(2):
        z = draw()
        left = sum(y*(z-x)**-1 for x,y in zip(rows,paid))
        right = sum(y*(z-x)**-1 for x,y in late.items())
        passed &= left==right
    return v[arity-1],paid,passed


def probe(n,mode):
    H = 4
    z,r,s,a,b = (draw() for _ in range(5))
    u = E(0,1)
    gap,truth = {},{}
    groups = defaultdict(list)
    for h in range(H):
        for t in range(n):
            for k in range(t+1):
                g = rand.randrange(8)
                e,f = g%4,(g*3)%5
                gap[h,t,k] = g
                truth[h,t,k] = e,f
                if e or f:
                    groups[h*n+t,e,f].append(h*n+k)
    groups[0,23,15].extend([0,0])
    groups[0,-46,-30].append(0)
    groups[1,-1,33]  # a physical chunk with no keys
    if mode=='future':
        groups[n,12,4].append(n+1)
    if mode=='cross':
        groups[0,12,4].append(2*n)
    if mode=='unknownq':
        groups[-1,12,4].append(0)
    if mode=='unknownk':
        groups[0,12,4].append(H*n+8)
    if mode=='wrong':
        groups[0,17,-4].append(0)
    if mode=='cancel':
        groups[n,16,8].append(n+1)
        groups[n,-16,-8].append(n+1)
    xs = [draw() for _ in range((n-1).bit_length())]
    ys = [draw() for _ in range(((n+1)*H//2-1).bit_length())]
    X = [chi(xs,i) for i in range(n)]
    Y = [chi(ys,i) for i in range((n+1)*H//2)]
    acc = defaultdict(lambda:[0,0])
    for (q,e,f),keys in groups.items():
        for k in keys:
            if 0<=q<H*n and 0<=k<H*n and q//n==k//n:
                a0 = acc[q//n,q%n,k%n]
                a0[0] += e
                a0[1] += f
    # Rebuild the dense product and every nonzero virtual entry via the rectangle.
    lhs,rhs,target = E(1),E(1),E()
    seen = set()
    for j,i,c in product(range(H//2),range(n),range(n+1)):
        side = int(i<c)
        addr = (2*j+1,n-1-i,n-c) if side else (2*j,i,c)
        assert addr not in seen
        seen.add(addr)
        g = gap[addr]
        e,f = truth[addr]
        eh,fh = acc[2*j,i,c]
        el,fl = acc[2*j+1,n-1-i,n-c]
        paid = u*eh+r*fh+(r*u)*el+s*fl
        lhs *= z-g-paid-s*u*side
        true = (r*u)*e+s*f+s*u if side else u*e+r*f
        rhs *= z-g-true
        target += X[i]*Y[j*(n+1)+c]*paid
    assert seen==set(gap)
    assert (lhs==rhs) == (mode not in ('wrong','future'))
    # Separate query and key reductions against a fixed, arbitrarily ordered list.
    tags = [draw(),draw()]
    if mode=='zero':
        tags[0] = E()
    qt,kt,raw = {},{},[]
    for x in range(n*H):
        h,t = divmod(x,n)
        rev = h%2
        l = math.prod(y if (h>>j)&1 else E(1) for j,y in enumerate(tags))
        v = math.prod(E(1) if (h>>j)&1 else y for j,y in enumerate(tags))
        yq = X[n-1-t if rev else t]
        yk = Y[(n+1)*(h//2)+(n-t if rev else t)]
        A,C,B,V = (draw() for _ in range(4))
        qt[x] = [l*A,l*C,l*B,l*yq*(r*u if rev else u),l*yq*(s if rev else r)]
        kt[x] = [v,v*V,v*yk]
        raw.append((A,C,B,V))
    for (h,t,k),(e,f) in acc.items():
        if k<n:
            A,C,B,_ = raw[h*n+t]
            target += e*(A+B*raw[h*n+k][3])+f*C
    qrows,krows,qw,kw,labels = [],[],[],[],[]
    for (q,e,f),keys in groups.items():
        θ = draw()
        L,V,Y0 = [sum((kt[k][i] for k in keys if k in kt),E()) for i in range(3)]
        qrows.append(q)
        qw.append([e*L,f*L,e*V,e*Y0,f*Y0])
        for k in keys:
            krows.append(k)
            kw.append([θ*(e+a*f),θ*a**2*e,θ*a**3*(e+a*f)])
        labels.append((θ,e,f,len(keys)))
    joint,prices,passq = diagonal(qrows,qw,qt,a,5)
    assert (joint==target*math.prod(tags))==(mode!='cross')
    rest,late,passk = diagonal(krows,kw,kt,b,3)
    assert passq==(mode!='unknownq') and passk==(mode!='unknownk')
    assert dot([θ for θ,e,f,m in labels],prices)==rest
    φ = [draw() for _ in late]
    direct = dot(φ,late)
    start = 0
    short = E()
    for θ,e,f,m in labels:
        short += sum(φ[start:start+m])*θ*((1+b**2*a**3)*(e+a*f)+b*a**2*e)
        start += m
    assert start==len(φ) and direct==short
    return len(seen)


def cuts():
    trials = 0
    for width in range(7):
        n = 1<<width
        for c in range(3):
            for cut in [*range(n*4+1),None]:
                t = draw().a if cut is None else int(cut==4*n)
                bits = [draw().a if cut is None else (cut>>j)&1 for j in range(width+2)]
                xs = [draw() for _ in range(width)]
                rs = [draw() for _ in range(width)]
                if width and cut==0:
                    xs[0],rs[0] = E(2),E(3)**-1
                def fold(i,low):
                    P,D = E(t),E(1-t)
                    for j in reversed(range(len(bits))):
                        b = bits[j]
                        if low and j<width:
                            l,h = (1-xs[j])*(1-rs[j]),xs[j]*rs[j]
                        else:
                            h = (i>>j)&1
                            l = 1-h
                        P,D = (l+h)*P+l*b*D,(l*(1-b)+h*b)*D
                    return P
                slow = E()
                for i in range(n):
                    v = fold(c*n+i,False)
                    assert cut is None or v==int(c*n+i<cut)
                    slow += chi(xs,i)*chi(rs,i)*v
                assert slow==fold(c*n,True)
                trials += 1
    return trials


def save(name,rows):
    with (dest/(name+'.csv')).open('w') as f:
        w = csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def real_rows():
    observed = []
    with tarfile.open(root/'run103/rows.tar.xz') as data:
        for mass in [4096,32768]:
            tau = 64*math.sqrt(128)*(26/16)**2
            tab = np.array([math.floor(mass*math.exp(-g/tau)+0.5)
                            for g in range(1<<17)]+[mass+1],dtype='i8')
            if mass==4096:
                b = Path('qwen3-4b-proof/demo/device.reg').read_bytes()
                assert tuple(tab[:-1])==struct.unpack_from('<131072h',b,287472)
            for n in [1024,4096,8192,16384]:
                g = np.frombuffer(data.extractfile(f'{n}-{mass}.gaps').read(),'<i4').reshape(144,n)
                e,f = tab[g],tab[g-1]
                assert np.all((0<=g)&(g<1<<17)) and np.all((0<=e)&(e<=f))
                assert np.all(e.sum(axis=1)<=mass) and np.all(f.sum(axis=1)>mass)
                def counts(i,j):
                    a,b = np.nonzero(f[:,i:j])
                    tag = (a*(mass+1)+e[a,b+i])*64+(f[a,b+i]-e[a,b+i])
                    assert np.all(f[a,b+i]-e[a,b+i]<64)
                    t = np.unique(tag,return_counts=True)[1]
                    return len(tag),len(t),sum(int(x).bit_count() for x in t)
                allsite = counts(0,n)
                spans = [(n-(n>>j),n-(n>>(j+1))) for j in range(8)]
                spans.append((n-(n>>8),n))
                split = tuple(map(sum,zip(*(counts(i,j) for i,j in spans))))
                assert allsite[0]==split[0] and all(x<=y for x,y in zip(allsite,split))
                observed.append(dict(mass=mass,n=n,rows=144,records=allsite[0],
                    full_runs=allsite[1],split_runs=split[1],full_chunks=allsite[2],split_chunks=split[2]))
    save('last',observed)


def ledger():
    H = 36*32
    rows = []
    for old in csv.DictReader((root/'run117/cost.csv').open()):
        n,u = int(old['n']),int(old['mass'])
        h = min(65536//n,(1<<29)//n**2)
        assert h%2==0 and H%h==0
        parts = H//h
        square,edge = h*n*n//2,h*n//2
        sites = parts*(square+edge)
        assert sites==H*n*(n+1)//2
        hist_per = ((1<<31)-1)//(square+edge)
        hist = (parts+hist_per-1)//hist_per
        key_bits = (u.bit_length()-1)
        assert key_bits in [12,15]
        def wire(m):
            d = m.bit_length()-1
            assert 2**d==m
            return 16*(d*d+1)
        split = int(old['batches'])
        strict = int(old['records'])
        active = int(old['active'])
        assert active==strict+int(old['tail'])
        assert 0<active<=sites
        assert int(old['runs'])<=int(old['chunks'])<=strict
        # Across widths a source (head,query,label) appears at most eight times.
        qrlo = (int(old['runs'])+7)//8
        qrhi = int(old['runs'])+int(old['tail'])
        qchi = int(old['chunks'])+int(old['tail'])
        assert qrlo<=qrhi<=qchi<=active
        assert 8*(H*n//2)==4*H*n
        prior_dict = 2*4*H*n
        new_dict = 2*H*n
        # At 16k the product budget requires two 32768-row batches per 65536 heads-by-time entries.
        assert parts*h*n==H*n
        cap = 1<<((h*n-1).bit_length())
        rows.append(dict(mass=u,n=n,sites=sites,records=active,per_head_batch=h,parts=parts,
            square=square,column=edge,heap_bytes=32*(square+edge),dictionary_rows=new_dict,
            previous_rows=prior_dict,late_bytes=new_dict*16,per_batch_pad_bytes=2*parts*cap*16,
            commitment_cover_bytes=2*16*(1<<(H*n-1).bit_length()),
            saved_raw_bytes=16*(prior_dict-new_dict),count_groups=hist,parts_per_group=hist_per,
            count_u32_bytes=hist*2*(1<<17)*4,count_31_short_bytes=hist*2*(1<<17)*31*2,
            dense_tree_bytes=parts*(wire(square)+wire(edge)),
            column_and_split_bytes=(8+4+1)*16*parts,
            prices_saved_8_levels=5*16*split,
            runs_low=qrlo,runs_high=qrhi,chunks_high=qchi))
    save('layout',rows)


modes = ['honest','zero','cancel','wrong','future','cross','unknownq','unknownk']
checks = []
for mode in modes:
    tests = [probe(n,mode) for n in range(2,18)]
    checks.append(dict(mode=mode,instances=len(tests),packed_sites=sum(tests),
        product=int(mode not in ('wrong','future')),tile=int(mode!='cross'),
        query=int(mode!='unknownq'),key=int(mode!='unknownk')))
save('checks',checks)
c = cuts()
(dest/'audit.txt').write_text(f'prime {p}\nnonresidue 2\nseed 762\ncut_trials {c}\n')
real_rows()
ledger()
print('checked',len(checks),'modes',c,'cuts')
