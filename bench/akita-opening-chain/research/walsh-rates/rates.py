"""Finite integer comparisons for I0320. No GPU, timers or external libraries."""
from csv import DictReader, DictWriter
from functools import cache
from itertools import product
from math import comb, cosh, expm1, log, log2, sinh
from pathlib import Path

root = Path(__file__).resolve().parents[2] / 'results'
out = root / 'walsh-rates'
out.mkdir(exist_ok=True)
S, L, security, honest = 128, 32768, 129, 136+40
Q = 1 << 128
grid = 1 << 42

def save(name,rows):
    rows = list(rows)
    with (out / (name+'.csv')).open('w') as f:
        w=DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def ceil(a,b):
    return (a+b-1)//b

def topower(x,n,up):
    y=Q
    def mul(a,b):
        return (a*b+(Q-1 if up else 0))//Q
    while n:
        if n&1:
            y=mul(y,x)
        x=mul(x,x)
        n//=2
    return y

def walks():
    H=90
    unit=[comb(2*i,i) for i in range(H+1)]
    binom=[[comb(2*i,2*j) for j in range(i+1)] for i in range(H+1)]
    def combine(x,y):
        return [sum(c*x[j]*y[i-j] for j,c in enumerate(row))
                for i,row in enumerate(binom)]
    a=unit
    for k in range(1,12):
        s=1<<k
        a=combine(a,a)
        if s<64:
            continue
        if s==S:
            alt=unit
            for _ in range(s-1):
                alt=combine(alt,unit)
            assert a==alt
        h=next(i for i,v in enumerate(a) if v<<security <= (2*s)**(2*i))
        assert 2*(2*h)**2<2**64-59
        for j in (h-1,h):
            yield dict(lanes=s,steps=2*j,returns=a[j],out_of=(2*s)**(2*j),
                       bits=round(2*j*log2(2*s)-log2(a[j]),6),
                       passes=int(j==h))

wr=list(walks())
save('returns',wr)
distance=next(r['steps'] for r in wr if r['lanes']==S and r['passes'])
width=next(i for i in range(S+1) if comb(S,i)<<i >= 1<<security)
assert (distance,width)==(82,31)
assert 8*width**2<2**64-59

def walsh(x):
    if len(x)==1:
        return x
    m=len(x)//2
    a,b=walsh(x[:m]),walsh(x[m:])
    return [u+v for u,v in zip(a,b)]+[u-v for u,v in zip(a,b)]

def correct(x,h):
    if h==0:
        return x
    if len(x)==1:
        return [((x[0]+(1<<(h-1)))>>h)<<h]
    m=len(x)//2
    y=correct(x[m:],h-1)
    z=correct([a+b for a,b in zip(x,y)],h)
    return [a-b for a,b in zip(z,y)]+y

def padding(m,h):
    b=1<<m
    p=[(comb(m,j),1<<(h-j-1)) for j in range(h)]
    return b-sum(a for a,x in p),sum(a*x for a,x in p),sum(a*x*x for a,x in p)

def verify():
    for m in range(1,15):
        b=1<<m
        for h in range((m+1)//2+1):
            f,p,e=padding(m,h)
            free=[i for i in range(b) if i.bit_count()>=h]
            assert len(free)==f
            def check(w):
                x=[0]*b
                for i,a in zip(free,w):
                    x[i]=a
                v=correct(x,h)
                assert all(v[i]==x[i] for i in free)
                assert sum(abs(a-c) for a,c in zip(v,x))<=p
                assert sum((a-c)**2 for a,c in zip(v,x))<=e
                z=walsh(v)
                assert all(a%(1<<h)==0 for a in z)
                assert sum(a*a for a in z)==b*sum(a*a for a in v)
                assert walsh(z)==[b*a for a in v]
            if m<=3:
                for w in product((-1,0,1),repeat=f):
                    check(w)
            else:
                for w in ([9]*f,[(i*29+5)%23-11 for i in free],
                          [(-1)**(i.bit_count()) for i in free]):
                    check(w)
            yield dict(m=m,h=h,free=f,pad_l1=p,pad_l2_squared=e,
                       tests=3**f if m<=3 else 3)

save('padding',verify())

# Population tuple = number of independent draws, cap, numerator and denominator of energy ratio.
def cert(pops,a):
    # t=log(1+a/grid). Each real bound is rounded outwards on the Q grid.
    q=Q+(a*Q)//grid
    num=1<<(honest+1)
    for n,M,u,v in pops:
        assert 0<u<=v and M>0
        ch=ceil(topower(q,M,True)+topower(ceil(Q*Q,q),M,True),2)
        A=Q+ceil(u*(ch-Q),v)
        num*=topower(A,n,True)
    den=topower(q,L,False)*Q**(len(pops)-1)
    return den-num,den

@cache
def tilt(pops):
    if sum(n*M for n,M,u,v in pops)<L:
        return 0,9999
    lo,hi=0.,min(0.25,80/max(M for n,M,u,v in pops))
    for _ in range(39):
        t=(lo+hi)/2
        if sum(n*M*sinh(t*M)/(v/u+cosh(t*M)-1) for n,M,u,v in pops)<L:
            lo=t
        else:
            hi=t
    t=hi
    z=L*t-sum(n*log(1+(cosh(t*M)-1)*(u/v)) for n,M,u,v in pops)
    if z<(honest+1)*log(2)-1e-5:
        return None
    a=max(1,round(grid*expm1(t)))
    margin,den=cert(pops,a)
    if margin>=0:
        return a,round(honest+log2(den)-log2(den-margin),5)

@cache
def options(m):
    # Least direct repetition at a fixed positive Walsh repetition, discard dominated pairs.
    last=distance+1
    a=[]
    for s in range(1,distance):
        r=max(ceil(distance-s*(1<<(m-j)),1<<j) for j in range(m+1))
        if 0<r<last:
            D=min((r<<j)+(s<<(m-j)) for j in range(m+1))
            assert D>=distance
            a.append((r,s,D))
            last=r
    return a

@cache
def radix(bound,p):
    a,b=1,bound
    while a<b:
        c=(a+b)//2
        if (2*c+1)**p<2*bound+1:
            a=c+1
        else:
            b=c
    return a

def candidate(k,bound,m,h,r,s,D):
    b,d=1<<m,1<<h
    f,pad1,pad2=padding(m,h)
    blocks=ceil(k,f)
    z=blocks*b
    def population(c):
        E=k*c*c+blocks*pad2
        M=max(c,d//2)
        T=(min(f,k)*c+pad1)//d
        x=(r*z,M,E,z*M*M)
        if not s:
            return (x,)
        assert T>0
        return x,(s*z,T,min(E*b,z*d*d*T*T),z*d*d*T*T)
    for planes in range(1,16):
        c=radix(bound,planes)
        pops=population(c)
        got=tilt(pops)
        if got:
            break
        if c==1:
            return
    else:
        return
    a,bits=got
    q=planes*z
    shifts=(r+s)*q
    butterflies=m*q
    divs=(h>0)*q
    live=k+blocks*(b-f)
    return dict(k=k,bound=bound,scheme='direct' if not m else 'divided' if h else 'raw',
        b=b,d=d,free=f,blocks=blocks,positions=z,r=r,s=s,D=D,planes=planes,c=c,
        cap0=pops[0][1],cap1=pops[-1][1] if m else 0,tilt_num=a,tail_bits=bits,
        shifts=shifts,butterflies=butterflies,divisions=divs,
        total=shifts+butterflies+divs,stored=q*(1+bool(s)),partial_B=16*z*S,
        live=live,skip_total=shifts+butterflies+divs-planes*r*(z-live))

@cache
def choices(k,bound):
    w=candidate(k,bound,0,0,width,0,0)
    rows=[] if w is None else [w]
    for m in range(1,min(14,k.bit_length())+1):
        for h in range((m+1)//2+1):
            for r,s,D in options(m):
                a=candidate(k,bound,m,h,r,s,D)
                if a:
                    rows.append(a)
    return rows

def select(k,bound):
    rows=choices(k,bound)
    for scheme in ('direct','raw','divided'):
        group=[r for r in rows if r['scheme']==scheme]
        if not group:
            continue
        for metric in ('total','shifts','planes'):
            pick=min(group,key=lambda a:(a[metric],a['total'],a['planes'],a['partial_B'],a['stored']))
            if metric!='total' and scheme=='direct':
                continue
            yield dict(metric=metric,**pick)

def shapes():
    for a in DictReader((root/'orbit-prices'/'inputs.csv').open()):
        n,m,l,bound=map(int,(a['n'],a['m'],a['layers'],a['max_bound']))
        for side,x,y in [('rows',n,m),('columns',m,n)]:
            assert x%S==0
            k=x//S
            chosen=list(select(k,bound))
            for scheme in ('raw','divided'):
                group=[a for a in choices(k,bound) if a['scheme']==scheme]
                def size(a):
                    return a['partial_B']+a['planes']*S*y*2
                if group:
                    v=min(group,key=lambda a:(size(a),a['total']))
                    chosen.append(dict(metric='bytes',**v))
                same=[a for a in group if a['positions']==k]
                if same:
                    v=min(same,key=lambda a:(a['total'],a['planes']))
                    chosen.append(dict(metric='sameY',**v))
                base=next(p for p in chosen if p['scheme']=='direct')
                within=[a for a in group if size(a)<=size(base)]
                if within:
                    v=min(within,key=lambda a:(a['total'],size(a)))
                    chosen.append(dict(metric='within',**v))
            for p in chosen:
                assert p['planes']*S*y*l<=1<<40
                yield dict(shape=a['shape'],side=side,other=y,layers=l,
                           add_div_count=p['total']*S*y*l,
                           G_B=p['planes']*S*y*l*2,Y_B=p['partial_B']*l,
                           sum_B=(p['partial_B']+p['planes']*S*y*2)*l,
                           trim_B=(16*p['live']+p['planes']*y*2)*S*l,**p)

save('shapes',shapes())
save('bounds',(row for bound in (127,4096,32768) for k in
    (8,32,64,128,256,512,1024,2048,4096,5120,8192,16384) for row in select(k,bound)))
print('ok',distance,width,tilt.cache_info())
