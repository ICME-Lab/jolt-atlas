"""I0457. Static signed envelopes for every v16 Down row."""
from pathlib import Path
from math import isqrt
import ctypes as ct
import csv,sys,hashlib
import numpy as np

src,out,lib=map(Path,sys.argv[1:])
packed=ct.CDLL(str(lib.resolve())).packed
packed.argtypes=[ct.c_int]*3+[ct.c_void_p]*4
packed.restype=None
j,l=3072,1024
r,cap,room=2064,32768,2**62
pins={int(a['layer']):a for a in csv.DictReader((out.parent/'virtual-mlp/diagonal.csv').open())
      if (a['h'],a['gate'],a['up'],a['down'],a['label'])==('6','16','20','12','10')}
assert len(pins)==28
table=np.fromfile(src/'lookup','<i4').astype(np.int64)
assert table.shape==(32769,) and (abs(table)<=abs(np.arange(-16384,16385))).all()
assert (table[0],table[-1])==(0,16384)
def read(name,shape,dtype):
    return np.memmap(src/name,dtype,'r',shape=(28,*shape))
arrays=[read(name,(l,),'<i4') for name in ('pre','pg','pu')]
arrays+=[read(name,(j,l),'<i2') for name in ('g','u')]
arrays.append(read('d',(l,j),'<i2'))

def gram(x,y,q):
    assert x.shape==y.shape==(j,l)
    assert int(abs(x).max())*int(abs(y).max())*l<2**53
    h=(x.astype(float)@y.astype(float).T).astype(np.int64)
    assert np.array_equal(h[np.ix_(q,q)],x[q]@y[q].T)
    if x is y:assert np.array_equal(h,h.T) and np.array_equal(h.diagonal(),(x*x).sum(1))
    return h

def forms(u,g,c,d,selected):
    # Exact integer BLAS sums. Only the entries of nonnegative W are
    # rounded upward, never the final square roots.
    a,b,e=[int(abs(h).max()) for h in (u,g,c)]
    m=int(d.sum(1).max())
    assert 0<m<2**26 and d.min()>=0
    w=np.empty((j,j),float)
    scales=[]
    forms=[]
    selection=np.ix_(selected,selected)
    U,G,C=[h[selection].astype(object) for h in (u,g,c)]
    for mode,peak in enumerate((a,a*a,b*b,a*b,a*b+e*e)):
        shift=0
        while m*((peak+(1<<shift)-1)>>shift)>=2**53:shift+=1
        scales.append(shift)
        packed(j,mode,shift,*(x.ctypes.data for x in (u,g,c,w)))
        assert w.min()>=0 and m*int(w.max())<2**53
        exact=abs((U,U*U,G*G,U*G,U*G+C*C.T)[mode])
        check=(exact+(1<<shift)-1)//(1<<shift)
        assert np.array_equal(check,w[selection])
        v=(d.astype(float)@w).astype(np.int64)
        assert v.min()>=0 and v.max()<2**53
        assert np.array_equal(v[:4,selected],d[:4]@w[:,selected].astype(np.int64))
        lo,hi=(d*(v&((1<<26)-1))).sum(1),(d*(v>>26)).sum(1)
        z=[((int(y)<<26)+int(x))<<shift for x,y in zip(lo,hi,strict=True)]
        for k in [0,l-1]:
            assert z[k]==sum(map(int,d[k].astype(object)*v[k]))<<shift
        forms.append(z)
    return forms,scales

def digest(x):return hashlib.sha256(x).hexdigest()
def vector(a):return digest((','.join(map(str,a))+'\n').encode())
def save(file,rows):
    with (out/file).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def roots(a,t=1):return [isqrt(z*t) for z in a]
def times(a,b):return [x*y for x,y in zip(a,b,strict=True)]
def best(*a):return list(map(min,zip(*a,strict=True)))
def report(k,z):
    mx=max(z)
    return dict(method=k,worst=z.index(mx),upper=mx,excess=sum(x>room for x in z),
                fits_twice=sum(2*x<=room for x in z),mass=room//mx,
                bits=(room//mx).bit_length()-1,vector=vector(z))
def analysis(i,selected):
    digest0=hashlib.sha256()
    for w in arrays:digest0.update(w[i])
    assert digest0.hexdigest()==pins[i]['sha256']
    pre,pg,pu,wg,wu,down=[x[i].astype(np.int64) for x in arrays]
    assert all(0<=x.min() and x.max()<16 for x in (pre,pg,pu))
    x,y=wu<<(pre+pu),wg<<(pre+pg)
    d=abs(down)
    u,g,c=gram(x,x,selected),gram(y,y,selected),gram(x,y,selected)
    mu=roots([int(z) for z in u.diagonal()],r*r)
    mg=roots([int(z) for z in g.diagonal()],r*r)
    assert int(pins[i]['up_bound'])==max(mu) and int(pins[i]['gate_bound'])==max(mg)
    assert int(d.sum(1).max())*max(mu)<2**63
    old=list(map(int,d@mu))
    assert max(old)==int(pins[i]['max_coefficient'])
    (A,B,H,P,S),scales=forms(u,g,c,d,selected)
    a=roots(A,r*r)
    u2=roots(B,r**4)
    g2=roots(H,r**4)
    u1=best(a,roots(times(u2,list(map(int,d.sum(1))))),old)
    sep=roots(times(u2,g2))
    mul=roots(P,r**4)
    sym=roots(S,r**4//2)
    mix=best(sep,mul,sym)
    def label(z):return [(p+32*s)//64 for p,s in zip(z,u1,strict=True)]
    estimates=dict(old=[cap*s for s in old],absolute=[cap*s for s in a],
              capped=[cap*s for s in u1],separate=label(sep),mixed=label(mul),
              symmetric=label(sym),uncapped=label(mix))
    estimates['current']=best(estimates['capped'],estimates['uncapped'])
    assert max(estimates['old'])<=room
    info=dict(layer=i,mo=max(old),ma=max(a),m1=max(u1),
              safe_cap=room//max(u1),gate=max(mg),up=max(mu),
              hash=pins[i]['sha256'],scale=' '.join(map(str,scales)),
              best_separate=sum(x==z for x,z in zip(sep,mix)),
              best_mixed=sum(x==z for x,z in zip(mul,mix)),
              best_symmetric=sum(x==z for x,z in zip(sym,mix)))
    return info,[dict(layer=i,**report(k,a)) for k,a in estimates.items()]
layers=[]
rows=[]
rng=np.random.default_rng(3236)
for i in range(28):
    info,part=analysis(i,np.sort(rng.choice(j,32,replace=False)))
    layers.append(info)
    rows.extend(part)
    print(i,info['safe_cap'],*(a['upper'] for a in part),flush=True)
save('weights.csv',layers)
save('bounds.csv',rows)
for k in dict.fromkeys(row['method'] for row in rows):
    a=[v for v in rows if v['method']==k]
    worst=max(a,key=lambda v:v['upper'])
    print(k,'layer',worst['layer'],'row',worst['worst'],'upper',worst['upper'],
          'mass',worst['mass'],'fails',sum(v['excess'] for v in a),
          'twice',sum(v['fits_twice'] for v in a))
