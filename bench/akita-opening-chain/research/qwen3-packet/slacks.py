"""I0620. Decode the old accepted direction records using exact Python integers."""
from pathlib import Path
from disclosure import cases,save
import struct,sys
if not __debug__:raise RuntimeError('enable assertions')
B=65536
E=4295<<46
def encode(x,u):
    high=min(B-1,x//u)
    low=x-high*u
    assert 0<=high<B and 0<=low<B and low+u*high==x
    return low,high
def four(x):
    first=x%B
    second=x//B%B
    third,last=encode(x//B**2,4096)
    assert x==first+second*B+third*B**2+last*2**44
    return first,second,third,last
def check(name,packet,ids):
    i=9+16*packet.startswith(b'Q3pair02')
    start=i
    t=sum(struct.unpack_from('<II',ids))-1
    jump=wide=small=middle=large=base=0
    stats=[0]*8
    units=[0,0]
    for stage in range(57):
        r,b=(8192,8209) if stage%2 else (32768,32786)
        for _ in range(t):
            d,n,c,j=struct.unpack_from('<QIqB',packet,i)
            i+=21
            assert 65536<=d<2**40 and 0<=n<=b*b and abs(c)<2**61
            k=((d-1)//B).bit_length()
            m=1<<k
            z=0
            if j:
                jump+=1
                z=struct.unpack_from('<q',packet,i)[0]
                i+=8+3*j
                assert 0<z<2**60 and j<=64
            if k:
                h,rem=divmod(d-B,m-1)
                first=(B*m//2-B+m-2)//(m-1)+1
                assert not rem and 1<=first<=h<=B and k<=24
                a=B*m//2 if h==first else d-m+1
                assert 0<d-a<2*m
            else:
                base+=1
                a,h=0,0
                assert d==B and not z
            code=k*B+(h-1 if k else 0)+(bool(j)<<21)
            assert 0<=code<2**22 and ((code>>16)&31)==k
            assert (B+((code% B)+1)*(m-1))==d and code>>21==int(bool(j))
            if k>16:
                wide+=1
                i+=1024
            if d<=2**32:
                u=B
                small+=1
            elif d<=2**36:
                u=512
                middle+=1
            else:
                u=64
                large+=1
            q=b*b-n
            v=d*(r*r-n)-2*c-(E-1)//d-1
            w=(2*d-a)*n+2*c-a*r*r+(E-1)//a+z if a else 0
            l=z-w-1 if z else 0
            assert d*(r*r-n)-(E-1)//d-1==2*c+v
            assert (not a and not w) or v+w==(d-a)*(n+r*r)+(E-1)//a-(E-1)//d-1+z
            def score(x):return 2*x*(d*n+c)-x*x*(n+r*r)+E
            assert score(d)<=0 and score(a)+a*z>0 and (score(a)<=0)==bool(z)
            words=encode(q,u)+four(v)+four(w)+four(l)
            assert len(words)==14 and max(words)<B and min(words)>=0
            assert abs(2*c)<=32*b*d and z<=2**54 and max(v,w,l)<2**60
            cap=(b*b-r*r)*d+(d-a)*(n+r*r)+32*b*d+E+2**54
            if a:assert q*d<=cap
            stats=list(map(max,stats,(n,abs(c),z,q,v,w,l,max(words))))
            units=list(map(max,units,(d,k)))
    n=57*t
    assert small+middle+large==n
    return dict(case=name,live=t,rows=n,base=base,through32=small,through36=middle,larger=large,
        jumps=jump,wide=wide,d_max=units[0],k_max=units[1],N_max=stats[0],C_abs_max=stats[1],
        z_max=stats[2],Q_max=stats[3],V_max=stats[4],W_max=stats[5],J_max=stats[6],digit_max=stats[7],
        old_B=i-start,proposed_B=i-start-18*n+jump,saving_B=18*n-jump)
out=[check(name,p,r) for name,p,r,_ in cases(*map(Path,sys.argv[1:4]))]
save('direction-slack',out)
print(len(out),{k:sum(x[k] for x in out) for k in 'rows base through32 through36 larger jumps'.split()})
print(next(o for o in out if o['case']=='vfresh'))
