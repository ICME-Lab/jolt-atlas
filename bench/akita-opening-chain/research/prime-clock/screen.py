"""I0554. Rational innovation scales on a causal 128-channel synthetic head."""
from pathlib import Path
import math, csv, subprocess, hashlib, ctypes as ct, sys, bisect
import numpy as np
from fractions import Fraction as F
base=Path(__file__).resolve().parents[2]
prior=base/'research/feedback-cover'
out=base/'results/prime-clock'
work=Path(sys.argv[1]).resolve()
work.mkdir(exist_ok=True,parents=True)
out.mkdir(exist_ok=True,parents=True)
f=base/'research/prime-innovation/scan.py'
env={'__file__':str(f)}
exec(compile(f.read_text().split('def run(label')[0],str(f),'exec'),env)
clock=env['clock']
T,V,B=4096,128,65536
# The two implementations of the same recursion use identical expiration and read routines.
old=(prior/'replay.cpp').read_text()
cpp=old[:old.index('extern "C" void pairs')]+old[old.index('extern "C" void pairs'):].replace(
    'int mode,int coord,I gain','I qp,int coord,I gain').replace('const I* g,I* out','const I* g,const I* scale,I* out')
cpp=cpp[:cpp.index('        I a=g[t]')]+'        I D=g[t];\n'+cpp[cpp.index('        const int p=coord?',cpp.index('        I a=g[t]')):]
cpp=cpp.replace('rnd(M[u],D)','rnd(scale[t]*M[u],D)').replace('rnd(L[u],B*128)','rnd(L[u],qp)')
cpp+=r"""
using W128=__int128_t;
static W128 sq(I a){return W128(a)*a;}
static I root(W128 x){
    I a=I(std::sqrt(double(x)));
    while(sq(a)<x)++a;
    while(a && sq(a-1)>=x)--a;
    return a;
}
extern "C" void screen(const I* e,const I* s,I gain,const I* h,const I* buf,I* out){
    I row[N]={};
    W128 live=0;
    int first=0;
    for(int t=0;t<N;++t) {
        W128 l2=0,u2=0;
        for(int i=0;i<V;i++){
            l2+=sq(buf[3*N*V+t*V+i]);
            u2+=sq(buf[t*V+i]);
        }
        assert(u2<(W128(1)<<63));
        row[t]=root(u2)*h[t];
        if(t && e[t]>e[t-1]) {
            I jump=e[t]-e[t-1];
            while(first<t && e[t]-e[first]>W) {
                I f=W-e[t-1]+e[first];
                assert(0<=f && f<=W);
                live-=W128(row[first++])<<f;
            }
            assert(live>=0 && jump<64 && (live%(W128(1)<<jump))==0);
            live>>=jump;
        }
        live+=W128(row[t])<<W;
        W128 eps=(sq(128*B*s[t]*gain)+999999)/1000000;
        constexpr I K=128*2048*2048+32;
        I d=root((l2+eps+K-1)/K);
        W128 room=(W128(d)*((I(1)<<32)-7));
        W128 whole=root(128*sq(6400000*(I(1)<<25)));
        assert(sq(root(l2))>=l2 && root(l2)<=live*128);
        out[t*4]=d;
        out[t*4+1]=room<whole;
        out[t*4+2]=room<live*128;
        out[t*4+3]=root(u2);
    }
}
"""
src=work/'pair.cpp'
src.write_text(cpp)
dylib=work/'pair.dylib'
subprocess.run(['clang++','-O3','-Wall','-Wextra','-Werror','-std=c++17','-ffp-contract=off',
    '-fPIC','-dynamiclib','-fsanitize=undefined','-fsanitize-trap=undefined',src,'-o',dylib],check=True)
lib=ct.CDLL(str(dylib))
p=np.ctypeslib.ndpointer(dtype='<i8',flags='C')
q=np.ctypeslib.ndpointer(dtype='<f8',flags='C')
lib.real.argtypes=[ct.c_int]+[p]*5+[q]*4
lib.pairs.argtypes=[ct.c_int64,ct.c_int,ct.c_int64]+[p]*11
lib.screen.argtypes=[p,p,ct.c_int64,p,p,p]
lib.real.restype=lib.pairs.restype=lib.screen.restype=None
hist=(prior/'replay.py').read_text()
exec(hist[hist.index('def write('):hist.index('def decode(')])
incs={a['clock']:int(a['inc']) for a in load('prime-innovation')}
matched={(a['clock'],a['pattern'],int(a['gain']),a['arm']):a
         for a in csv.DictReader((out.parent/'feedback-cover/cases.csv').open())}
arms=['short','max','joint','fixed','wide_short','wide_joint']
def primes(n):
    a=[B+(n-1)*c for c in range(1,B+1) if (n-1)*c%8==5 and
       all((B+(n-1)*c)%p for p in range(3,math.isqrt(B+(n-1)*c)+1,2))]
    assert all(pow(2,(p-1)//4,p)**2%p==p-1 for p in a)
    return a
qp=primes(128)[-1]
assert qp==8380861
qp_stride=(qp-B)//127
options={n:primes(n) for n in (256,512)}
def select(j,arm):
    wide=arm.startswith('wide')
    size=512 if wide else 256
    arr=options[size]
    mind=B*(8 if wide else 2)
    if not j:return (0,1,arr[-1])
    # floor of the largest radius before snapping. The lower radius is
    # ceil(sqrt(j*minimum/131072)).
    high=math.isqrt(arr[-1]*j//(2*B))
    low=math.isqrt(j*(mind//(2*B))-1)+1
    assert low<=high
    if arm.endswith('short'):radii=[low]
    elif arm=='max':radii=[high]
    elif arm=='fixed':radii=range(low,high+1)
    else:radii=range(max(low,(9*high+9)//10),high+1)
    choice=[]
    for h in radii:
        floor=max(mind,512*h*h)
        aim=2*B*h*h
        for a in range(1,min(arr[-1]//floor,128)+1):
            k=bisect.bisect_left(arr,(aim*a+j-1)//j)
            for idx in ([len(arr)-1] if arm=='fixed' else (k-1,k)):
                if not 0<=idx<len(arr):continue
                p=arr[idx]
                if p<a*floor:continue
                choice.append((F(abs(aim*a-j*p),j*p),-h,a,p))
    _,nh,a,p=min(choice)
    return -nh,a,p
mapping={}
policy=[]
for arm in arms:
    wide=arm.startswith('wide')
    width=512 if wide else 256
    rad=3200 if wide else 6400
    data=[]
    for j in range(257):
        h,a,v=select(j,arm)
        c=(v-B)//(width-1)
        assert v==B+(width-1)*c and 0<c<=B and a*512*h*h<=v
        assert 1<=a<=128 and v>=a*B*(8 if wide else 2) and v<=B*width
        assert v*(1<<23)<=a*(B*257)**2
        # At a >= 4, D <= 2^23, otherwise a/rho <= 6.
        cost=102*(128*6400000*(1<<25)+v)+v*(rad+1)*137000000
        assert cost<(1<<64)-59
        err=F(131072*h*h*a,v*max(j,1))-(j>0)
        policy.append(dict(arm=arm,j=j,h=h,a=a,p=v,c=c,root=pow(2,(v-1)//4,v),
                    relative=float(err),absolute=float(err*j/256),radix=rad,limit=cost))
        data.append((h,a,v))
    mapping[arm]=np.array(data,'<i8')
    print(arm,max(abs(x['relative']) for x in policy if x['arm']==arm),flush=True)
write('policy',policy)
def decompose(x,D,count):
    C=(D-B)//(count-1)
    y=np.minimum(x//C,count-1)
    assert (y>=0).all() and (x-C*y>=0).all() and (x-C*y<B).all()
def split(v,radix):
    hi=(v+radix//2)//radix
    lo=v-hi*radix
    assert int(abs(lo).max())<=radix//2 and hi.min()>=-32768 and hi.max()<32768
    return int(np.count_nonzero((v<-32768)|(v>32767)))
def normalized(x):
    return x/np.sqrt(np.sum(x*x,axis=1)[:,None]+.016384)
def measure(label,pattern,coord,e,s,j,ix,v,k,q,Q,Y):
    for arm in ['25exact','finest']+arms:
        ctrl=arm not in arms
        if ctrl and (label,pattern,1,arm) not in matched:continue
        if ctrl:
            h,g=modes(j,0 if arm=='25exact' else 256)
            a=np.ones_like(j)
            D=2*B*g
        else:
            h,a,D=np.ascontiguousarray(mapping[arm][j].T)
        K=direction(k,h)
        assert np.all((K*K).sum(1)<=h*h)
        actualQ=B*128 if ctrl else qp
        for gain in (1,16):
            buf=np.empty((4,T,V),'<i8')
            lib.pairs(actualQ,coord,gain,e,s,j,ix,v,K,Q,h,D,a,buf)
            u,y,m,l=buf
            assert np.array_equal((a[:,None]*m+D[:,None]//2)//D[:,None],u)
            assert np.array_equal((l+actualQ//2)//actualQ,y)
            digest=hashlib.sha256(buf[:2]).hexdigest()
            if ctrl:assert digest==matched[label,pattern,gain,arm]['digest']
            else:
                decompose(a[:,None]*m+D[:,None]//2-D[:,None]*u,D[:,None],512 if arm.startswith('wide') else 256)
                decompose(l+actualQ//2-actualQ*y,actualQ,128)
            screen=np.empty((T,4),'<i8')
            lib.screen(e,s,gain,h,buf,screen)
            d,global_fail,local_fail,_=screen.T
            raw=l/(gain*B*s[:,None])
            decoded=y*actualQ/(gain*B*s[:,None])
            r=3200 if arm.startswith('wide') else 6400
            x=decoded-Y
            if ctrl:assert abs(rms(x)-float(matched[label,pattern,gain,arm]['err']))<1e-8
            rows.append(dict(clock=label,pattern=pattern,gain=gain,arm=arm,sites=y.size,
                    ref=rms(Y),err=rms(x),raw=rms(raw-Y),isolated=rms(decoded-raw),peak=float(abs(x).max()),
                    angular=rms(normalized(decoded)-normalized(Y))*math.sqrt(V),
                    raw_angular=rms(normalized(raw)-normalized(Y))*math.sqrt(V),
                    max_u=int(abs(u).max()),max_y=int(abs(y).max()),high_u=split(u,r),high_y=split(y,6400),
                    max_input=int(abs(a[:,None]*m).max()),zero=int(((K==0).all(1)&(j>0)).sum()),
                    dmin=int(min(d)),dmax=int(max(d)),short=int((d<B).sum()),one=int((d<=B).sum()),
                    large=int((d>B*B).sum()),global_fail=int(global_fail.sum()),local_fail=int(local_fail.sum()),
                    both=int((global_fail&local_fail).sum()),digest=digest))
    print(label,pattern,len(rows),flush=True)
exec(hist[hist.index('def build('):hist.index('    for side in (0,1,16')]+
     '    measure(label,pattern,coord,e,s,j,ix,v,k,q,Q,Y)\n')
rows=[]
for j,label in enumerate(('slow','mid','unit','jump')):
    for ptn in ('half','varied','weak','hard','independent','aligned','low','tiny'):
        build(label,ptn,j+406270)
    write('cases',rows)
groups=[]
for key in sorted(set((r['pattern'],r['gain'],r['arm']) for r in rows)):
    rr=[r for r in rows if (r['pattern'],r['gain'],r['arm'])==key]
    assert len(rr)==4
    d=dict(zip(('pattern','gain','arm'),key))
    for name in ['ref','err','raw','isolated','angular','raw_angular']:d[name]=rms(np.array([x[name] for x in rr]))
    for name in ['sites','zero','high_u','high_y','short','one','large','global_fail','local_fail','both']:
        d[name]=sum(x[name] for x in rr)
    d['dmin']=min(x['dmin'] for x in rr)
    for name in ['dmax','peak','max_u','max_y','max_input']:d[name]=max(x[name] for x in rr)
    groups.append(d)
write('summary',groups)
print(len(rows),len(groups))
