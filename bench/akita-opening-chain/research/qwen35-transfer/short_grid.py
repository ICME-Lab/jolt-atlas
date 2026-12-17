"""I0610. Two short integer rays. Costs and all breakpoint comparisons are exact."""
import collections,csv,hashlib,heapq,itertools,math,random,sys
from pathlib import Path
import numpy as np

out=Path(__file__).resolve().parents[2]/'results/qwen35-transfer'
def save(name,rows):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def integers(x):
    a=[abs(v).as_integer_ratio() for v in x.tolist()]
    d=max(q for _,q in a)
    return [p*(d//q) for p,q in a],d
def near(g,x,y,m):return min(m,(2*g*x+y)//(2*y))
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def norm(a):return dot(a,a)
def price(g,h,D,a,b):return D*norm(a)*norm(b)-2*dot(a,g)*dot(b,h)
def ceilroot(x):return math.isqrt(x-1)+1 if x else 0

def optimize(g,h,D,a,b,limit=32767):
    # Target gh'/D. Squared error times D² equals XY+D*price.
    best=price(g,h,D,a,b)
    winner=(a,b)
    if best>0:best,winner=0,([0]*len(g),[0]*len(h))
    product=norm(g)*norm(h)
    ceiling=(ceilroot(product)+ceilroot(product+D*best)+D-1)//D
    fits=nodes=0
    for side,(x,y) in enumerate(((g,h),(h,g))):
        Y=norm(y)
        mx=max(x)
        if not mx or not Y:continue
        # The minimum separation of two different (2k+1)/x is ≥1/max(x)².
        bits=2*mx.bit_length()+1
        queue=[((1<<bits)//v,1,v,n) for v,n in collections.Counter(x).items() if v]
        heapq.heapify(queue)
        frequencies=[(v,n) for v,n in collections.Counter(y).items() if v]
        bits2=2*max(y).bit_length()+1
        partners=None
        R=U=r=s=inc=0
        while queue:
            key=queue[0][0]
            while queue and queue[0][0]==key:
                _,e,v,n=heapq.heappop(queue)
                R+=e*n
                U+=v*n
                inc+=n
                if e+2<2*limit:
                    heapq.heappush(queue,(((e+2)<<bits)//v,e+2,v,n))
            if R>ceiling:break
            assert inc*inc<=len(x)*ceiling
            nodes+=1
            if U*U*Y < -D*best*R:continue
            fits+=1
            # U/(D R) is nonincreasing. Only visit partner magnitudes that leave.
            if partners is None:
                partners=[]
                for w,n in frequencies:
                    k=near(w,U,D*R,limit)
                    if k:
                        r+=n*k*k
                        s+=n*k*w
                        partners.append((-(((2*k-1)<<bits2)//w),k,w,n))
                heapq.heapify(partners)
            while partners:
                _,k,w,n=partners[0]
                if (2*k-1)*D*R<=2*w*U:break
                heapq.heappop(partners)
                j=near(w,U,D*R,limit)
                assert j<k
                r+=n*(j*j-k*k)
                s+=n*(j-k)*w
                if j:heapq.heappush(partners,(-(((2*j-1)<<bits2)//w),j,w,n))
            p=D*R*r-2*U*s
            if p<best:
                best=p
                winner=(side,e,v,U,D*R)
    if len(winner)==5:
        side,e,v,U,T=winner
        x,y=(g,h) if not side else (h,g)
        one=[near(z,e,2*v,limit) for z in x]
        two=[near(z,U,T,limit) for z in y]
        winner=(one,two) if not side else (two,one)
    assert price(g,h,D,*winner)==best and product+D*best>=0
    return winner,best,ceiling,nodes,fits

def audit():
    rng=random.Random(610)
    for i in range(160):
        x=[rng.randrange(0,16) for _ in range(3)]
        y=[rng.randrange(0,16) for _ in range(2)]
        D=rng.randrange(1,121)
        m=1+i%4
        a=[rng.randint(0,m) for _ in x]
        b=[rng.randint(0,m) for _ in y]
        best=optimize(x,y,D,a,b,m)[1]
        brute=min(price(x,y,D,v[:3],v[3:]) for v in itertools.product(range(m+1),repeat=5))
        assert best==brute
    print('tiny exact comparisons',160,flush=True)

def analyze(x,y,p):
    g,G=integers(x)
    h,H=integers(y)
    assert G*H%(1<<p)==0
    D=(G*H)>>p
    product=norm(g)*norm(h)
    assert product>0
    def rounded(z,den,bit):
        return [near(v,1<<bit,den,32767) for v in z]
    def separate(shift):
        return rounded(g,G,shift),rounded(h,H,p-shift)
    a,b=separate(p//2)
    direct=price(g,h,D,a,b)
    dyadic,up,a,b=min((price(g,h,D,*separate(k)),k,*separate(k)) for k in range(0,p+1))
    (u,d),best,cap,nodes,fits=optimize(g,h,D,a,b)
    assert best<=dyadic<=direct
    U=np.sign(x).astype('<i8')*u
    V=np.sign(y).astype('<i8')*d
    # The two-face converter rounds signed values, including ties, towards +infinity.
    x12=np.floor(4096*x+.5).astype('<i8')
    y12=np.floor(4096*y+.5).astype('<i8')
    x9,y9=(x12+4)//8,(y12+4)//8
    lo=x12-8*x9
    hi=y12-8*y9
    # At f8=8*f5 the atlas residual at scale 2^24 is the Q12 product minus lo*hi.
    X=[int(w)*v for w,v in zip(np.sign(x),g)]
    Y=[int(w)*v for w,v in zip(np.sign(y),h)]
    def gram(terms):
        return sum(a*b*dot(r,t)*dot(s,u) for a,r,s in terms for b,t,u in terms)
    terms=[(1<<24,X,Y),(-G*H,x12.tolist(),y12.tolist()),(G*H,lo.tolist(),hi.tolist())]
    mixed=gram(terms)
    assert mixed>=0
    measured=gram([(1<<p,X,Y),(-G*H,U.tolist(),V.tolist())])
    assert measured==(product+D*best)*(1<<(2*p))
    return U,V,dict(bits=p,split=up,events_bound=math.isqrt(len(x)*cap)*2,
        states=nodes,partners=fits,cap=cap,peak_u=max(u),peak_d=max(d),norm_product=product/(G*H)**2,
        even=(product+D*direct)/product,dyadic=(product+D*dyadic)/product,
        fitted=(product+D*best)/product,mixed=mixed/(product*(1<<48)),
        codes_sha256=hashlib.sha256(np.stack([U,V]).astype('<i2').tobytes()).hexdigest())
def summary(rows):
    result=[]
    for model,p in sorted(set((r['model'],r['bits']) for r in rows)):
        group=[r for r in rows if (r['model'],r['bits'])==(model,p)]
        data=dict(model=model,bits=p,channels=len(group))
        for k in ('even','dyadic','fitted','mixed'):
            data[k]=math.sqrt(sum(r[k]*r['norm_product'] for r in group)/sum(r['norm_product'] for r in group))
        data.update(median_nodes=round(float(np.median([r['states'] for r in group])),1),
            max_nodes=max(r['states'] for r in group),max_partner_count=max(r['partners'] for r in group),
            median_ratio=float(np.median([math.sqrt(r['fitted']/r['dyadic']) for r in group])),
            peak=max(max(r['peak_u'],r['peak_d']) for r in group),
            beats_mixed=sum(r['fitted']<r['mixed'] for r in group))
        result.append(data)
    return result
if __name__=='__main__':
    audit()
    rows=[]
    root=Path(sys.argv[1])
    for f in sorted(root.glob('Qwen*.npz')):
        archive=np.load(f)
        model=f.stem.rsplit('-',1)[0]
        for p in (18,21):
            codes=[]
            for i,(x,y) in enumerate(zip(archive['X'],archive['Y'])):
                u,d,b=analyze(x,y,p)
                codes.append((u,d))
                rows.append(dict(model=model,layer=int(archive['layer']),channel=int(archive['offset'])+i,**b))
            np.save(root/f'codes-{f.stem}-{p}',np.array(codes,dtype='<i2'))
            print(f.stem,p,len(rows),flush=True)
    assert len(rows)==1152
    save('short-grid',rows)
    save('short-summary',summary(rows))
