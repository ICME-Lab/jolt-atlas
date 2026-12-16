"""I0462. Exhaustive ideal tests and arithmetic counts. No field library."""
from itertools import product
from math import comb, isqrt
from pathlib import Path
import csv, struct, sys, tarfile

out, original = map(Path, sys.argv[1:])
out.mkdir(exist_ok=True)
P, A = 2**64-59, 32*65536*(2064+16)

def save(stem, rows):
    with (out / (stem + '.csv')).open('w') as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def mul(f,g):
    return tuple(sum(x*y for i,x in enumerate(f) for j,y in enumerate(g) if i+j==k)
                 for k in range(len(f)+len(g)-1))

def tiny():
    b,p = 3,1009
    words = list(product(range(2), repeat=b))
    pairs = list(product(words, repeat=4))
    tensors = [list(zip(*(mul(x[i],x[2+j]) for i in range(2) for j in range(2)))) for x in pairs]
    tests = [
        ('integral',(4,9),(4,-8,9,-9)),
        ('half',(4,9),(2,0,9,-9)),
        ('shared factor',(8,12),(4,4,12,-12)),
        ('two prime powers',(8,9),(4,-4,-3,6)),
        ('unrelated primes',(7,11),(1,2,-5,4)),
        ('opposite errors',(4,4),(1,-1,-1,1)),
        ('reducible',(12,18),(6,12,9,0)),
    ]
    rows=[]
    for label,t,w in tests:
        z = [w[i]*pow(t[i//2],-1,p)%p for i in range(4)]
        mass = [sum(map(abs,w[j:j+2])) for j in (0,2)]
        K = b*sum(a//s for a,s in zip(mass,t))
        limit = max(2*K*s+b*a for s,a in zip(t,mass))
        assert limit < p and 2*K<p
        bad = any(w[i]%t[i//2] for i in range(4))
        ok = 0
        for hist in tensors:
            coeff = [sum(x*y for x,y in zip(terms,z))%p for terms in hist]
            ok += all(min(y,p-y)<=K for y in coeff)
        assert ok*2**b<=2*len(pairs) if bad else ok==len(pairs)
        if label=='half':assert ok==(2*len(words)-1)*len(words)**2
        rows.append(dict(case=label,p=p,b=b,t=' '.join(map(str,t)),W=' '.join(map(str,w)),
            K=K,lift_lhs=limit,integral=int(not bad),passed=ok,total=len(pairs)))
    # 50*2 == -1 in the field. The known numerator mass bound is 100.
    p,b,t,w,K = 101,2,50,-1,4
    words = list(product(range(2), repeat=b))
    products = [mul(f,g) for f,g in product(words, repeat=2)]
    assert w%t and K==b*(100//t) and (w*pow(t,-1,p))%p==2
    ok = sum(max(2*a for a in x)<=K for x in products)
    assert ok==len(products)
    rows.append(dict(case='no lift',p=p,b=b,t=t,W=w,K=K,lift_lhs=2*K*t+b*abs(w),
                     integral=0,passed=ok,total=len(products)))
    save('exact',rows)
    # t=2,W=1. Exhaust every allowed list before and after z.
    K=2
    assert 2*K*2+b < p
    def mask(c):
        a,d,e=c
        return sum(1<<z for z in range(p) if (a+z*(d+z*e))%p==0)
    draws = []
    for (f,g),x in zip(product(words, repeat=2),products):
        best=possible=0
        for a in product(range(-K,K+1),repeat=3):
            s=mask([2*y-i for i,y in zip(x,a)])
            best=max(best,s.bit_count())
            possible |= s
        assert best==p if not any(x) else best<=2
        draws.append(dict(f=''.join(map(str,f)),g=''.join(map(str,g)),p=p,b=b,t=2,W=1,K=K,
                          bound_first=best,point_first=possible.bit_count()))
    save('order',draws)
    old,new = (sum(x[k] for x in draws) for k in ('bound_first','point_first'))
    assert old<=len(draws)*(2+p/2) < new
    print('ordered,after,all',old,new,len(draws)*p)

def packed(t,k):
    groups=[]
    start=total=size=0
    for end,x in enumerate(sorted(t)):
        y=k*(A//x)
        if 2*(total+y)*x+k*A>=P:
            groups.append((size,start,last,total))
            start=total=size=0
        if not size:start=x
        size+=1
        last=x
        total+=y
    groups.append((size,start,last,total))
    assert sum(u[0] for u in groups)==len(t)
    assert all(s and 2*K*h+k*A<P and K<2**63 for s,l,h,K in groups)
    return groups

def archived():
    rows=[]
    audit=[]
    with tarfile.open(original/'public.tar.xz','r:xz') as f:
        for case in ['p54','p54-jp']:
            request,wire=[f.extractfile(case+'/'+name).read() for name in ['request','state']]
            a,b=struct.unpack_from('<II',request)
            n=a+b-1
            assert sum(struct.unpack_from('<65536I',wire))==4*57*64*1024
            pos=4*65536
            scales=[]
            for stage in range(57):
                energy=struct.unpack_from('<64q',wire,pos)
                assert not any(energy[n:])
                energy=energy[:n]
                pos+=8*64
                counts=[]
                for _ in range(2):
                    m,=struct.unpack_from('<I',wire,pos)
                    pos+=4
                    c=struct.unpack_from('<%dI'%m,wire,pos)
                    pos+=4*m
                    assert all(1<=abs((i&255)-128)<=127 and i>>8<1024*n for i in c)
                    assert all(i>>8<j>>8 for i,j in zip(c,c[1:]))
                    counts.append(m)
                d=[1+isqrt(4*x+4295) for x in energy]
                if case=='p54':
                    with (original/'residual.csv').open() as src:
                        r=next(r for r in csv.DictReader(src) if r['case']==case and int(r['step'])==stage)
                    assert [min(d)-1,max(d)-1,max(energy),*counts]==[
                        int(r[k]) for k in ['Hmin','Hmax','Smax','Xhigh','Yhigh']]
                t=[2**28//h for h in d]
                assert min(t)>0 and max(t)<=2**22
                audit.append(dict(case=case,stage=stage,n=n,x_high=counts[0],y_high=counts[1],
                    d_min=min(d),d_max=max(d),t_min=min(t),t_max=max(t),
                    above_B=sum(h>65536 for h in d)))
                scales.append((t,counts[0]))
            for label,src in [('all',scales),('post',scales[1::2])]:
                t=[u for a,_ in src for u in a]
                count=sum(b for _,b in src)
                G=packed(t,129)
                print(case,label,len(t),min(t),max(t),len(G),4*count,8*257*len(G))
                for i,(n,l,h,K) in enumerate(G):
                    rows.append(dict(case=case,subset=label,rows=len(t),plane_B=len(t)*1024*2,
                        x_high_payload_B=4*count,coeff_B=8*257*len(G),band=i,size=n,
                        lo=l,hi=h,K=K,lift_lhs=2*K*h+129*A))
    save('archive',rows)
    save('stages',audit)

def prices():
    rows=[]
    n=57*1024
    for length in [129,192,256,384,512,768,1024,1536,2048,4096]:
        dense=length==129
        k=129 if dense else next(k for k in range(length+1) if comb(length,k)>=2**129)
        cap=(P-1-k*A)//(2*n*k*A)
        ratio=2**(cap.bit_length()-1)
        bands=1
        while ratio**bands<2**22:bands+=1
        assert 2*n*ratio*k*A+k*A<P
        # Expected binary accumulations. Include the first addition to zero.
        col=n*1024*(129 if dense else 2*k)//2
        row=n*length*129//2
        rows.append(dict(length=length,max_weight=k,ratio_cap=cap,ratio=ratio,bands=bands,
            coeff_B=8*(128+length)*bands,degree=127+length,plane_B=2*n*1024,
            matrix_adds=col,row_adds=row,total_adds=col+row))
    save('cost',rows)
    pick=min(rows,key=lambda r:r['total_adds'])
    print('fewest additions in grid',pick)

tiny()
archived()
prices()
