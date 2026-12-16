"""I0458. Explore only the exceptional layer 27 row 35. No prompts."""
from pathlib import Path
import numpy as np
import csv,hashlib,sys,math
src,out=map(Path,sys.argv[1:3])
def save(name,rows):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def read(name,shape,t):
    z=np.memmap(src/name,t,'r',shape=(28,*shape))[27]
    pin.update(z)
    return z.astype(np.int64)
n,j=1024,3072
pin=hashlib.sha256()
pre,pg,pu=[read(k,(n,),'<i4') for k in ('pre','pg','pu')]
g0,u0=[read(k,(j,n),'<i2') for k in ('g','u')]
D=read('d',(n,j),'<i2')[35]
ref=list(csv.DictReader((out.parent/'ffn-gram/weights.csv').open()))[27]
assert int(ref['layer'])==27 and ref['hash']==pin.hexdigest()
L=2064
bound=int(ref['m1'])
G0,U0=g0<<pg,u0<<pu
G,U=G0<<pre,U0<<pre
A,B=G.astype(float),U.astype(float)
table=np.fromfile(src/'lookup','<i4').astype(np.int64)
grid=np.arange(-16384,16385)
assert (((np.minimum(grid,0)<=table)&(table<=np.maximum(grid,0)))).all()

def candidate(x):
    # Input consists of one signed Q10 residual before the FFN.
    assert x.shape==(n,) and abs(x).max()<=2**20
    length=sum(int(a)**2 for a in x)
    d=1+math.isqrt(4*length+4295)
    r=(1<<28)//d
    h=((x*r<<pre)+32768)>>16
    assert abs(h).max()<=16385 and sum(int(z)**2 for z in (h<<(3-pre)))<=(8*L)**2
    assert all(n*16385*int(abs(z).max())<2**63 for z in (G0,U0))
    g,u=G0@h,U0@h
    idx=(g+32)//64
    a=np.where(idx<=-16384,0,np.where(idx>=16384,idx,table[np.clip(idx,-16384,16384)+16384]))
    assert (abs(128*a-g)<=abs(g)+64).all()
    def score(s):
        terms=[int(y)*int(z)*int(t) for y,z,t in zip(D,u,s,strict=True)]
        return sum(terms),sum(map(abs,terms))
    y,ab=score(a)
    y0,b0=score(np.minimum(a,32768))
    assert b0<=bound*32768 and ab<=10575177218884375258
    return dict(xmax=int(abs(x).max()),energy=length,den=d,recip=r,
                hmax=int(abs(h).max()),gate=int(abs(g).max()),up=int(abs(u).max()),
                label=int(abs(a).max()),clipped=int((a>32768).sum()),
                num=y,abs_sum=ab,quotient=(y+2**31)//2**32,capped=y0,capped_abs=b0,
                digest=hashlib.sha256(x.astype('<i4')).hexdigest())

def unit(a):
    return a/np.linalg.norm(a,axis=-1,keepdims=True)
def matrix(sign,ex):
    sq=np.exp2(ex/2)
    z=np.sqrt(abs(D))[:,None]*(B*sq[:,None]+sign*(np.sign(D)/sq)[:,None]*A)
    return z.T@z
def top(a):
    x=unit(np.random.default_rng(3239).normal(size=n))
    for _ in range(60):x=unit(a@x)
    return x,float(x@(a@x))
def scale(v):return (v*L**2+128*bound)/256

if __name__=='__main__':
    results=[]
    upper=[]
    saved={}
    for sign in [-1,1]:
        ratio=np.log2(np.linalg.norm(A,axis=1)/np.linalg.norm(B,axis=1))
        seeds=np.random.default_rng(3238).normal(size=(8,n))
        for label,ex in [('real',ratio),('nearest',np.rint(ratio).clip(-8,8))]:
            a=matrix(sign,ex)
            x,v=top(a)
            seeds=np.vstack([seeds,x,-x])
            upper.append(dict(sign=sign,kind=label,lo=ex.min(),hi=ex.max(),rayleigh=scale(v),
                              frobenius=scale(np.linalg.norm(a)),absolute=scale(top(abs(a))[1])))
        # Leading directions of the largest individual terms.
        ix=np.argsort(abs(D)*np.linalg.norm(A,axis=1)*np.linalg.norm(B,axis=1))[-8:]
        seeds=np.vstack([seeds,unit(A[ix])+sign*np.sign(D[ix,None])*unit(B[ix])])
        x=unit(seeds)
        goal=np.full(len(x),-np.inf)
        best=x.copy()
        for _ in range(72):
            g,u=x@A.T,x@B.T
            q=sign*D*(g>0)
            v=(q*g*u).sum(1)
            best[v>goal]=x[v>goal]
            goal=np.maximum(goal,v)
            gradient=(q*g)@B+(q*u)@A
            x=unit(x+.55*unit(gradient))
        pos=np.argmax(goal)
        vectors=[('iteration',best[pos]),('feature35',np.eye(1,n,35)[0]),('negative35',-np.eye(1,n,35)[0])]
        if sign==1:vectors=vectors[:1]
        for kind,vec in vectors:
            for norm in (4096,8192,32768,131072,524288):
                row=np.floor(norm*vec+.5).astype(np.int64)
                r=candidate(row)
                results.append(dict(sign=sign,kind=kind,norm=norm,**r))
                saved[r['digest']]=row
    save('search.csv',results)
    save('estimates.csv',upper)
    winner=max(results,key=lambda v:abs(v['num']))
    x=saved[winner['digest']]
    np.savetxt(out/'residual.txt',x,fmt='%d')
    assert candidate(np.loadtxt(out/'residual.txt',dtype=np.int64))['num']==winner['num']
    print(upper)
    print(winner)
