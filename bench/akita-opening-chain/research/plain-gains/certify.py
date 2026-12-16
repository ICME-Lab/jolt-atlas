"""I0428. Static head caps and exact paired-gain certificates on two hybrid models."""
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
import csv,hashlib,math,sys
from pathlib import Path
import numpy as np

cache=Path(sys.argv[1])
data=Path(__file__).resolve().parents[2]/'results'
out=data/'plain-gains'
D=2**32
H=1023
def sha(v):return hashlib.sha256(v).hexdigest()
def write(name,rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def get(r):
    a,b=int(r['start']),int(r['end'])
    for p in (cache/r['model']).glob(r['shard']+'-*'):
        lo,hi=map(int,p.name.rsplit('-',2)[-2:])
        if lo<=a and b<=hi:
            raw=p.read_bytes()[a-lo:b-lo]
            assert r['dtype']=='BF16' and r['shape']=='256' and sha(raw)==r['sha256']
            x=1+(np.frombuffer(raw,'<u2').astype('<u4')<<16).view('<f4').astype(float)
            w=np.ldexp(x,24).astype('int64')
            assert (w/2**24==x).all()
            return list(map(int,w))
    raise FileNotFoundError(r['tensor'])

def gap(C):
    # ceil radius in units of 2^-16, then floor the integer gap limit
    a,b=4295*C*C*2**32,4294*16*256**2
    r=math.isqrt(a//b)
    r+=int(b*r*r<a)
    return 2*(r+8*65536)**2//2**32

def last(high,legal):
    lo=0
    assert legal(lo) and not legal(high)
    while high>lo+1:
        mid=(lo+high)//2
        if legal(mid):lo=mid
        else:high=mid
    assert legal(lo) and not legal(lo+1)
    return lo

def rounded(z,num,den):
    # nearest z*sqrt(num/den) with ties to positive infinity
    a=4*z*z*num
    k=math.isqrt(a//den)
    if z>=0:return (k+1)//2
    return -((k+1)//2-int(k%2 and k*k*den==a))

def rotary(W,n):
    maxima=[[max(abs(r[i]),abs(r[i+32])) for i in range(32)] for r in W]
    assert min(map(min,maxima))>0
    return [[rounded(v*n,maxima[1-j][i%32],maxima[j][i%32]*2**48)
             for i,v in enumerate(r[:64])] for j,r in enumerate(W)]

def schedule(caps,budget):
    cuts=sorted(set(caps))
    def candidate(units):
        A=[max(v for v in units if v<=c) for c in caps]
        return sum(Fraction(1,n*n) for n in A),A
    return min(candidate(units) for units in combinations(cuts,min(len(cuts),budget))
               if units[0]==cuts[0])[1]

def loss(N,p,q):return 2*abs(D*p*q-N)+H*D*(p+q)

def factor(N,C):
    assert 0<N<=D*C*C
    m=math.isqrt(4*N//D)
    m+=int(m*m*D<4*N)
    assert D*(m-1)**2<4*N<=D*m*m
    u=(m-1)//2
    v=m-1-u
    assert 0<=u<=v<=C and D*u*v<=N
    a,b=max(0,m-C),m//2
    while b>a:
        x=(a+b)//2
        if D*x*(m-x)>=N:b=x
        else:a=x+1
    p,q=min([(x,m-x) for x in (a-1,a) if 0<=x<=m-x<=C],
            key=lambda z:loss(N,*z))
    assert q==C or 2*(D*p*q-N)<=D*(q-p+1)
    assert q<=p+1 or 2*(N-D*p*q)<=D*(q-p-1)
    assert 2*abs(D*p*q-N)<=H*D or (q==C and D*p*q>=N)
    return min([(0,0),(u,v),(p,q)],key=lambda z:loss(N,*z))

def analyze(W,n,C):
    data=defaultdict(list)
    rotated=rotary(W,n)
    rotmax=257*max(abs(v) for r in rotated for v in r)
    assert rotmax<=C
    clip=0
    for x,y in zip(W[0][64:],W[1][64:],strict=True):
        N=abs(x*y)*n*n
        old=rounded(1,N,D*256**2)*256
        if old>C:
            clip+=1
            old=(C//256)*256
        one=rounded(1,N,D)
        p,q=factor(N,C)
        assert loss(N,p,q)<=min(loss(N,old,old),loss(N,one,one))
        for tag,i,j in [('q8',old,old),('q16',one,one),('fit',p,q)]:
            assert 0<=i<=j<=C
            data[tag].append((N,i if x>0 else -i,j if y>0 else -j))
    return data,rotated,rotmax,clip

def metrics(blocks):
    # Remove the gamma-squared scaling before comparing across layers.
    norm=err=linear=bound=Fraction()
    unequal=split=drop=0
    high=0
    for n,rows in blocks:
        norm+=Fraction(sum(N*N for N,_,_ in rows),n**4)
        err+=Fraction(sum((D*abs(p*q)-N)**2 for N,p,q in rows),n**4)
        linear+=Fraction(sum(loss(N,abs(p),abs(q)) for N,p,q in rows),n**2)
        bound+=Fraction(sum(2*loss(N,abs(p),abs(q))+H*H*D for N,p,q in rows),n**2)
        unequal+=sum(abs(p)!=abs(q) for _,p,q in rows)
        split+=sum(p%256!=0 or q%256!=0 for _,p,q in rows)
        drop+=sum(p*q==0 for _,p,q in rows)
        high=max(high,max(max(abs(p),abs(q)) for _,p,q in rows))
    return dict(cells=sum(len(r) for _,r in blocks),asymmetric=unequal,off_q8=split,
                dropped=drop,peak=high,product_rel=math.sqrt(err/norm),
                mean_linear=float(linear/len(blocks)),
                mean_envelope=float(bound*256/(4*H*H*D*len(blocks))))

def main():
    roles=defaultdict(dict)
    for r in csv.DictReader((data/'qwen-gates/slices.csv').open()):
        a=r['tensor'].split('.')
        if a[-3]=='self_attn' and a[-2] in ('q_norm','k_norm'):
            roles[r['model'],int(a[-4])][a[-2][0]]=get(r)
    assert len(roles)==18
    layers,summary=[],[]
    for model in sorted(set(x[0] for x in roles)):
        keys=sorted(l for t,l in roles if t==model)
        W=[[roles[model,l][j] for j in 'qk'] for l in keys]
        for bits in (16,17):
            B=1<<bits
            C=last(260000,lambda z:gap(z)<B)
            def cap(w):
                high=max(abs(x*y) for x,y in zip(w[0][64:],w[1][64:],strict=True))
                return last(2048,lambda n:high*n*n<=D*C*C and
                    257*max(abs(a) for vec in rotary(w,n) for a in vec)<=C)
            caps=[cap(w) for w in W]
            assert min(caps)>=256
            for menu in (0,1,6,len(keys)):
                plan=schedule(caps,menu) if menu else [256]*len(keys)
                groups=defaultdict(list)
                shared,clipped=0,0
                for l,w,m,n in zip(keys,W,caps,plan,strict=True):
                    arms,R,r,clip=analyze(w,n,C)
                    T=next(i for i in range(1,B) if 65536*math.exp(-i*256/(n*n))<.5)
                    assert T<B
                    clipped+=clip
                    for tag,rows in arms.items():
                        groups[tag].append((n,rows))
                        eff=np.array([v+list(h) for v,h in zip(R,zip(*[(p,q) for _,p,q in rows]),strict=True)],'<i4')
                        assert eff.shape==(2,256)
                        peak=max(r,int(abs(eff[:,64:]).max()))
                        bound=gap(peak)
                        assert bound<B
                        shared=max(shared,bound)
                        layers.append(dict(model=model,bits=bits,budget=menu,layer=l,code=tag,
                              n=n,limit=m,T=T,C=C,rotated=r,gap=bound,clip=clip if tag=='q8' else 0,
                              sha256=sha(eff),**metrics([(n,rows)])))
                for tag,collection in groups.items():
                    y=dict(model=model,bits=bits,budget=menu,code=tag,C=C,units=len(set(plan)),
                           low=min(plan),high=max(plan),mean_inv2=float(np.mean((256/np.array(plan))**2)),
                           max_gap_all=shared,clip=clipped if tag=='q8' else 0,**metrics(collection))
                    summary.append(y)
                    if menu==6:print(model,bits,tag,C,y['low'],y['high'],y['asymmetric'],y['clip'],
                              y['product_rel'],y['mean_envelope'])
    write('layers',layers)
    write('summary',summary)

if __name__=='__main__':main()
