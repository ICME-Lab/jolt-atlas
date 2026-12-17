"""I0636. Price the exact fallback on every run 69 row and check the entire ladder."""
from math import isqrt
from pathlib import Path
from disclosure import cases,read,save,out
import struct,sys
if not __debug__:raise RuntimeError('enable assertions')
B=65536
E=4295<<46
def ceil(a,b):return (a+b-1)//b
def nearest(a,b):return (a+b//2)//b
def box(k):
    q=(1<<k)-1
    return 1+ceil((B<<k)//2-B,q)
modes={'constant':1,'affine':1,'constant6':6,'affine6':6}
def build(k,parity,mode,bucket):
    parts=modes[mode]
    q=(1<<k)-1
    lo=box(k)+1
    lo+=(parity-lo)%2
    hi=B-parity
    width=(hi-lo)//2+1
    lo,hi=lo+2*(bucket*width//parts),lo+2*((bucket+1)*width//parts-1)
    assert lo<=hi and hi<=B
    label=64+(k-1)+16*parity+32*bucket
    assert 64<=label<256 and 1+((label-64)%16)==k and ((label-64)//16)%2==parity and (label-64)//32==bucket
    lb=B+q*lo;ub=B+q*hi
    p=ceil(E,lb);g=(E-1)//(ub-q)
    r=v=0
    if mode.startswith('affine'):
        r=nearest(q*E,lb*ub)
        p=max(p+r*lo,ceil(E,ub)+r*hi)
        v=nearest(q*(E-1),(lb-q)*(ub-q))
        g=(isqrt(4*q*v*(E-1))-v*(B-q))//q
        assert v>0 and 0<q*g+v*(B-q) and (q*g+v*(B-q))**2<=4*q*v*(E-1)
    assert (p-r*lo)*lb>=E and (p-r*hi)*ub>=E and g-v*hi>=0
    m0=m1=0
    for c in range(lo,hi+1,2):
        d=B+q*c;a=d-q
        f=p-r*c;b=g-v*c
        assert 1<=f<=2**43 and f*d>=E and 0<=b<=2**43 and b*a<E
        assert (d-1).bit_length()-16==k and c>box(k) and B<a<d<=2**32
        assert (d//2)==lb//2+q*((c-lo)//2)
        m0=max(m0,f-ceil(E,d));m1=max(m1,(E-1)//a-b)
    return dict(mode=mode,k=k,parity=parity,bucket=bucket,label=label,low=lo,high=hi,rows=(hi-lo)//2+1,
        P=p,r=r,G=g,v=v,max_d_gap=m0,max_a_gap=m1)
params={(k,b,mode,i):build(k,b,mode,i) for k in range(1,17) for b in range(2) for mode,count in modes.items() for i in range(count)}
for mode in modes:
    assert sum(r['rows'] for r in params.values() if r['mode']==mode)==576917
save('stride-bands',list(params.values()))
prior={r['case']:r for r in read(out/'direction-slack.csv')}
def scan(key,packet,req):
    n=sum(struct.unpack_from('<II',req))-1
    i=9+16*packet.startswith(b'Q3pair02')
    rows={(k,mode):[0]*8 for k in range(25) for mode in modes}
    for s in range(57):
        R=8192 if s%2 else 32768
        for t in range(n):
            d,N,C,jump=struct.unpack_from('<QIqB',packet,i)
            i+=21+(8+3*jump if jump else 0)
            k=((d-1)//B).bit_length()
            if k>16:i+=1024
            if k:
                q=(1<<k)-1
                c,rem=divmod(d-B,q)
                assert rem==0 and box(k)<=c<=B
            else:c=q=0
            for mode in modes:
                z=rows[k,mode];z[0]+=1
                if k>16:z[7]+=128*(24-k)
                if not 1<=k<=16 or jump or c<=box(k):
                    z[1]+=1
                    continue
                a=d-q
                lower=box(k)+1
                lower+=(c-lower)%2
                length=(B-lower)//2+1
                idx=(c-lower)//2
                which=(modes[mode]*(idx+1)-1)//length
                h=params[k,c&1,mode,which]
                u=(c-h['low'])//2
                w=(h['high']-h['low'])//2-u
                assert 0<=u<B and 0<=w<B and h['low']+2*u==c and h['high']-2*w==c
                V=d*(R*R-N)-2*C-(h['P']-h['r']*c)
                W=(2*d-a)*N+2*C-a*R*R+h['G']-h['v']*c
                assert V<=d*(R*R-N)-2*C-ceil(E,d)<2**60
                assert W<=(2*d-a)*N+2*C-a*R*R+(E-1)//a<2**60
                if V<0:z[2]+=1
                if W<0:z[3]+=1
                if min(V,W)<0:
                    z[4]+=1
                    continue
                assert d*(2*C+d*(N-R*R))+E<=0<a*((2*d-a)*N+2*C-a*R*R)+E
                z[5]+=1
                z[6]+=u!=0
    info=prior[key]
    assert i==9+16*packet.startswith(b'Q3pair02')+int(info['old_B'])
    for (k,mode),x in rows.items():
        if x[0]:
            yield dict(case=key,k=k,mode=mode,total=x[0],explicit=x[1],pass_loss=x[2],prior_loss=x[3],
                       either=x[4],hidden=x[5],nonzero=x[6],packing=x[7])
parts=[];table=[]
for key,p,req,_ in cases(*map(Path,sys.argv[1:4])):
    m=list(scan(key,p,req))
    parts.extend(m)
    for mode in modes:
        sums={f:sum(v[f] for v in m if v['mode']==mode) for f in list(m[0])[3:]}
        x=sums['hidden'];N=sums['total'];P=int(prior[key]['proposed_B'])
        assert N==int(prior[key]['rows']) and N==x+sums['explicit']+sums['either']
        t=N//57
        lanes=1 if key in ('vfresh','basefresh') else 2
        # One additional field for the claimed stride contribution and two endpoints.
        delta=16*(2*(6+max(4,(t-1).bit_length()))+3) if x else 0
        table.append(dict(case=key,mode=mode,**sums,old_B=P,new_B=P-2*x,saved_B=2*x,
                          lanes=lanes,app_lane_B=delta,net_B=2*x-delta*lanes,packed_B=P-2*x-sums["packing"]))
save('stride-cases',table)
save('stride-frequency',parts)
print(len(table),sum(r['rows'] for r in params.values() if r['mode']=='affine'))
for r in table:
    if r['case'] in ('vfresh','constant'):print(*r.values())
