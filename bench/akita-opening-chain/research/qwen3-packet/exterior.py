"""I0642/I0643. Use archived signed keys to test a private exterior, then synthetic scalar tests."""
from pathlib import Path
import math,sys,struct,random
import numpy as np
from disclosure import read,out,save,sha,cases
if not __debug__:raise RuntimeError('enable checks')
raw,inputs,verify=map(Path,sys.argv[1:])
S=1<<18
D=1<<14
A,B=2224128,4198400
def label(x):
    r=runs[np.searchsorted(runs[:,0],x,side='right')-1]
    return tuple(np.where(x< -16*S,0,np.where(x>16*S,(x+m)//(2*m),r[:,j]))
                 for j,m in enumerate([4096,512],1))
def exterior(x):
    neg=x[x< -A]
    pos=x[x>=B]
    assert len(neg)<=S-D and len(pos)<=D
    a=np.full(S-D,-A-1,dtype='<i8')
    b=np.full(D,B,dtype='<i8')
    a[:len(neg)]=neg
    b[:len(pos)]=pos
    v=(b+4096)//8192
    w=(b+512)//1024
    p=np.r_[-A-1-a,v-513]
    y=w-8*v+4
    e=b+512-1024*w
    d=1024*y+e-512
    words=np.r_[p%65536,p//65536,y,e,1023-e,d,8191-d]
    assert len(words)==37*D and words.min()>=0 and words.max()<65536
    trace=(words[:34*D]-32768).astype('<i2')
    l,h,t,r=np.split(trace.astype('<i8')+32768,[S,2*S,2*S+D])
    u=l+65536*h
    c=513+u[S-D:]
    f=8*c-4+t
    assert np.array_equal(-A-1-u[:S-D],a)
    assert np.array_equal(1024*f+r-512,b)
    assert np.array_equal(np.r_[1023-r,1024*t+r-512,8703-1024*t-r],words[34*D:])
    left,right=label(np.r_[a,b])
    assert not left[:S-D].any() and not right[:S-D].any()
    assert np.array_equal(left[S-D:],c) and np.array_equal(right[S-D:],f)
    ix=np.where(x< -A,25*S+np.searchsorted(neg,x),
        np.where(x>=B,26*S-D+np.searchsorted(pos,x),S//2+A+x))
    assert np.array_equal(x,np.r_[np.arange(-A,B,dtype='<i4'),a,b][ix-S//2])
    return len(neg),len(pos),sha(trace.tobytes()),sha(words.astype('<u2').tobytes())
reg=(inputs/'device.reg').read_bytes()
assert sha(reg)=='230f4dcab02aade2c47d3e1c1ee207a33b20beba2b9504293439e0b59998109c'
offset=len(b'Q3once24-reg-G\0')+64
c=reg[offset:offset+712616]
assert sha(c)=='dac4a386ac50a606e3bdb29f15ffa4f24faa26759645df708d3ff42e1d083ee0'
runs=np.frombuffer(c,'<i4',4769*3,len(c)-4769*12).reshape(-1,3)
assert (np.diff(runs[:,0])>0).all() and tuple(runs[0])==(-4194304,0,0)
assert runs[(runs[:,1:]!=0).any(axis=1)][0,0]==-2191985
assert (A+B+S//2)==25*S and 16*S<B
exterior(np.array([],dtype='<i8'))
exterior(np.r_[-2**30,np.arange(-A-2,-A+2),np.arange(B-2,B+24576,2),2**30])
exterior(np.r_[np.arange(-A-(S-D),-A),np.arange(B,B+D)])
one=np.arange(8192,dtype='<i8')
for base in [B,B+8192,8192*65536-4096,2**30-4096]:exterior(base+one)
prior={r['case']:r for r in read(out/'sizes.csv')}
cover={r['case']:r for r in read(out/'cover-prices.csv') if r['policy']=='blocks'}
ctrl={r['case']:r for r in read(out.parent/'qwen3-row-cost/run86/verified.csv') if r['arm']=='contracted'}
rows=[]
for key,packet,req,r in cases(raw,inputs,verify):
    s=prior[key]
    t=int(s['live']);n=1<<max(4,(t-1).bit_length())
    at=r['profile'][0]['bytes']-int(s['gate_tail'])+16*packet.startswith(b'Q3pair02')
    count=struct.unpack_from('<I',packet,at)[0]
    x=np.frombuffer(packet,'<i4',count,at+4).astype('<i8')
    assert len(x)>=int(cover[key]['blocks']) and (np.diff(x)>0).all()
    neg,pos,tr,words=exterior(x)
    m=n*1024
    p=(34*D+m-1)//m
    le=1 if key in ('basefresh','vfresh') else 2
    full=int(ctrl[key]['bytes']);old=int(cover[key]['wire'])
    active=n>=256
    saving=old-4 if active else 0
    app=(42-p)*16 if active else 0
    total=84*m+448*n*(n+1)//2
    width=1<<(total-1).bit_length() if n<1024 else (1<<28)+(1<<26)
    start=(total+S-1)//S*S
    if active:
        assert start+26*S<=width and 959*m+37*D<=(960 if n==1024 else 1024)*m
        assert 470+65536*128//m+p<=512
    rows.append(dict(case=key,live=t,n=n,lanes=le,exact=count,left=neg,right=pos,
        active=int(active),planes=p if active else 0,occupied=total,aligned=start,
        available=(width-start)//S,gate_B=old,saved_gate=saving,saved_lane=app,
        prior=full,predicted=full-saving-le*app,source_sha256=tr,words_sha256=words))
assert len(rows)==18
save('exterior',rows)
for r in rows:print(*[r[k] for k in ['case','left','right','active','available','saved_gate','saved_lane','predicted']])

# Scalar reference over the registered base field. Synthetic values only.
P=18446744073709551557
rng=random.Random(4318)
def rr():return rng.randrange(P)
def chi(r):return [math.prod([(v if i>>j&1 else 1-v) for j,v in enumerate(r)])%P for i in range(1<<len(r))]
def dot(a,b):return sum(i*j for i,j in zip(a,b,strict=True))%P
def flip(a,t):return [(b+(c-b)*t)%P for b,c in zip(a[::2],a[1::2],strict=True)]
trials=[]
for case in range(18):
    points=[rr() for _ in range(6)]
    if case<6:points[case]=0
    if case==6:points=[1]*6
    if case==7:points=[0]*6
    eta=0 if case==8 else rr()
    poles=[rr(),rr(),rr()]
    if case==9:poles[1]=poles[0]
    def f(x):
        a,b,c=poles
        return (c-x)*pow((a-x)*(b-x),-1,P)%P
    x=[[rr() for _ in range(64)] for _ in range(26)]
    x[25][1:6]=[x[25][0]]*5
    x[25][-1]=x[0][0]
    label=lambda z:(z*z+1)%P
    w=[[rr() for _ in range(64)] for _ in range(26)]
    label0=[[label(v) for v in q] for q in x]
    frac=[[f(v) for v in q] for q in x]
    tab=[[(a+eta*b)%P for a,b in zip(q,r)] for q,r in zip(label0,frac)]
    k=sum(dot(h,r) for h,r in zip(w,frac))%P
    g=sum(dot(h,l) for h,l in zip(w,label0))%P
    theta=1
    for point in points:
        z=sum(dot(h[::2],v[::2]) for h,v in zip(w,tab))
        curv=sum(dot([j-i for i,j in zip(h[::2],h[1::2])],[j-i for i,j in zip(v[::2],v[1::2])]) for h,v in zip(w,tab))
        g=(z+point*(g-2*z)+point*(point-1)*curv)%P
        w=[flip(q,point) for q in w]
        tab=[flip(q,point) for q in tab]
        theta=theta*point%P
        assert sum(dot(h,v) for h,v in zip(w,tab))%P==(g+eta*theta*k)%P
    a=[v[0] for v in w]
    u=theta or 1
    low=chi(points)
    weight=[-v*pow(u,-1,P)%P for v in a]
    root=(int(theta!=0)*k+sum(dot([t*b%P for b in low],row) for t,row in zip(weight,frac)))%P
    pub,priv=([dot(low,l) for l in label0[:-1]],dot(low,label0[-1]))
    assert (dot(a[:-1],pub)+a[-1]*priv-g-eta*u*root)%P==0
    t=[rr() for _ in range(6)]
    high=chi([rr() for _ in range(6)])[33:59]
    eq=chi(t)
    val=sum(dot([z*b%P for b in eq],[v*r%P for r in low]) for z,v in zip(high,weight))%P
    assert val==dot(high,weight)*dot(eq,low)%P
    trials.append(dict(index=case,zero=int(theta==0),eta_zero=int(eta==0),repeated=int(poles[0]==poles[1]),
                       theta=theta,root=root,low_dot=dot(eq,low),weight=val))
save('histogram-column',trials)
