"""I0552. Integer divisors and sufficient no-wrap tests on frozen prefixes."""
import sys, subprocess, hashlib, ctypes as ct, csv, math, struct
from pathlib import Path
import numpy as np
folder=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(folder/a) for a in ('folded-prefix','attention')]
import registered as reg
from measure import tensor
trace,model,work,out=map(Path,sys.argv[1:])
work.mkdir(parents=True,exist_ok=True)
out.mkdir(parents=True,exist_ok=True)
radius=(folder/'discrete-radius/radius.cpp').read_text()
stage=(folder/'prefix-history/stage.cpp').read_text()
code=radius[:radius.index('static Point ceilGrid')]+r"""
#include <vector>
static std::vector<z> ladder;
static std::vector<int> primes;
static bool prime(z x) {
    for(int p:primes) {
        if(z(p)*p>x) return true;
        if(x%p==0) return false;
    }
    return true;
}
constexpr z cut=1<<24;
extern "C" z make(int products,z *out) {
    ladder={B};
    if(primes.empty()) for(int p=2;p<=(1<<18);p++) if(prime(p)) primes.push_back(p);
    std::vector<int> good(cut);
    if(products) {
        good[1]=1;
        for(int p=2;p<cut;p++) if(!good[p]) {
            bool admit=p>=37 && p%8==5;
            for(z t=p;t<cut;t+=p) good[t]=admit ? p:-1;
        }
        // Strip the largest prime. Every factor must be eligible.
        for(int i=2;i<cut;i++) if(good[i]>0 && good[i/good[i]]<0) good[i]=-1;
    }
    while(ladder.back()<(z(1)<<35)) {
        z a=ladder.back(),d=a+(a+65534)/65535;
        if(products) while(d<cut && good[d]<0) ++d;
        if(!products || d>=cut) {
            d+=(13-d%8)%8;
            while(!prime(d)) d+=8;
        }
        assert(d<(z(1)<<36) && 65536*(d-a)>=d && ladder.size()<(1<<21));
        ladder.push_back(d);
    }
    std::copy(ladder.begin(),ladder.end(),out);
    return ladder.size();
}
static Point ceilGrid(w s,z q) {
    auto it=std::lower_bound(ladder.begin(),ladder.end(),s,[q](z t,w v){return sq(t)*q<v;});
    assert(it!=ladder.begin() && it!=ladder.end());
    z d=*it;
    z k=64-__builtin_clzll(uint64_t(d-1))-16;
    return {d,*(it-1),k,it-ladder.begin()};
}
"""+radius[radius.index("static void one"):radius.index('extern "C"')]+stage[stage.index('static w ceilp'):].replace('14<=p','12<=p')
src=work/'factor.cpp'
src.write_text(code)
lib=work/'factor.dylib'
subprocess.run(['clang++','-O3','-std=c++17','-Wall','-Wextra','-Werror','-fPIC','-dynamiclib',src,'-o',lib],check=True)
dll=ct.CDLL(str(lib.resolve()))
dll.make.argtypes=[ct.c_int,ct.c_void_p]
dll.make.restype=ct.c_int64
dll.apply.argtypes=[ct.c_int64]*3+[ct.c_void_p]*3
dll.apply.restype=None
def read(f):
    return list(csv.DictReader((out.parent/f).open()))
def signature(x):
    return hashlib.sha256(x).hexdigest()
def ceilroot(x):
    return math.isqrt(x-1)+1 if x else 0
def elements(a):
    return [int(x) for x in a]
def norm(v):
    return ceilroot(sum(x*x for x in elements(v)))
def peak(v):
    return int(np.abs(v).max())
B=1<<16
P=(1<<64)-59
R=8192
L=reg.limit(8)
r=61
eps=4295<<46
K,Z=max((int(s['alpha_l1']),int(s['z_bound'])) for s in read('weak-pairs/profiles.csv')
        if s['case'].startswith('byte-'))
assert (K,Z)==(62,1081311)
grids=[]
for mode in (0,1):
    arr=np.empty(1<<21,'<i8')
    v=arr[:dll.make(mode,arr.ctypes.data)]
    lo,hi=v[:-1],v[1:]
    assert v[0]==B and v[-1]>=1<<35 and ((hi-lo)*65536>=hi).all()
    assert v.nbytes<1<<27
    # Independent trial factorization below the cutoff by smallest factors.
    if mode:
        sp=np.arange(1<<24,dtype='<i4')
        for p in range(2,4096):
            if sp[p]==p:np.minimum(sp[p*p::p],p,out=sp[p*p::p])
    factors={}
    for d in elements(hi):
        x=d
        while x>1:
            p=int(sp[x]) if mode and x<1<<24 else x
            assert p>=37 and p%8==5 and x%p==0
            if p not in factors:
                assert pow(2,(p-1)//4,p)**2%p==p-1
                factors[p]=1
            x//=p
    for e in (0,*range(16,36)):
        idx=np.flatnonzero((lo>=1<<e)&(lo<2<<e)) if e else np.arange(len(lo))
        if not len(idx):continue
        a,d=lo[idx],hi[idx]
        fail=(d-a)*16384>=a
        at=int(np.argmax((d-a)/a))
        grids.append(dict(products=mode,band=e,count=len(a),first=a[0],last=d[-1],
            failed=int(fail.sum()),worst_a=a[at],worst_d=d[at],ppm=1e6*(d[at]-a[at])/a[at],
            composite=int((sp[d[d<1<<24]]!=d[d<1<<24]).sum()) if mode else 0,sha256=signature(d)))
    print(next(x for x in grids if x['products']==mode and not x['band']),flush=True)
    if mode:
        arr[:len(v)].tofile(work/'ladder.i64')
reg.save(out,'ladder',grids)
raw=reg.read(model)
ref={int(s['layer']):int(s['p14']) for s in read('folded-prefix/heads.csv') if s['h']=='8'}
def bound(w,z):
    a=np.abs(w).astype(float)
    assert int(a.sum(1).max())*max(1<<25,peak(z)>>25)<1<<53
    return [int(x)*(1<<25)+int(y) for x,y in zip(a@(z>>25).astype(float),a@(z%(1<<25)).astype(float))]
def split(w,r):
    v=np.floor(w.astype(float)*(256*r)+.5).astype('<i8')
    a=(v+r//2)//r
    return a,v-r*a
def env(w,x,b=1):
    assert peak(w)<1<<24
    return np.array([math.isqrt(int(k)*x*x)//b for k in (w*w).sum(1)],'<i8')
def bounds(l):
    def get(k):return raw(f'model.layers.{l}.'+k)
    vv=reg.pack(get('self_attn.v_proj')*get('input_layernorm'),18)[0]
    vo=(reg.envelope(vv,8)+(1<<15))>>16
    op=reg.grid(get('self_attn.o_proj'),12)
    att=[z<<14 for z in bound(op,np.repeat(vo.reshape(8,128),2,axis=0).reshape(-1))]
    assert max(att)==ref[l]
    gain=get('post_attention_layernorm')
    gate=reg.envelope(reg.pack(get('mlp.gate_proj')*gain,10)[0],8)
    up=split(get('mlp.up_proj')*gain,r)
    down=split(get('mlp.down_proj'),r)
    result=[0]*1024
    for k,D in enumerate(down):
        mix=np.zeros(3072,'<i8')
        for i,U in enumerate(up):
            # Rounded labels on a Q18 Gate. Scales 256r, 256, 256/r.
            def label(j):
                a,b=(1<<10)*r**max(0,j),r**max(0,-j)
                return (b*gate+a//2)//a
            j=i+k
            m=env(U,L+16*r,r)
            f=env(U,L)
            g=label(j) if j<2 else 0
            h=r//2 if j<2 else label(j-1)
            assert peak(mix)+peak(m)*int(np.max(h))+peak(f)*int(np.max(g))<1<<63
            mix+=m*h+f*g
        result=[a+b for a,b in zip(result,bound(D,mix))]
    # The integer FFN output is at E=22. The score uses four times that unit.
    shifted=[4*x for x in result]
    assert max(shifted)==4*max(result)
    return att,shifted
caps=[{}]
for l in range(28):
    for u in bounds(l):
        assert max(u)<1<<62
        caps.append(dict(stage=len(caps),max=max(u),radius=norm(u),
                         sha256=signature(np.array(u,'<i8'))))
reg.save(out,'caps',caps[1:])
cases=dict.fromkeys(x['case'] for x in read('centered-normalization/geometry.csv'))
details=[]
exceptions=[]
for case in cases:
    here=trace/case if case.startswith('p') else trace/'pnext'/case
    p,f=struct.unpack_from('<II',(here/'request').read_bytes())
    t=p+f-1
    data=np.memmap(here/'hints',mode='r',dtype='<i2')
    x=data[:t*1024].astype('<i8').reshape(t,1024)
    data=data[t*1024:]
    prev=np.zeros(t,'<i8')
    for i in range(57):
        y=np.empty(x.shape,'<i4')
        b=x<<24
        log=np.empty((t,22),'<i8')
        dll.apply(12,8,t,b.ctypes.data,y.ctypes.data,log.ctypes.data)
        d,a=log[:,0],log[:,1]
        assert np.array_equal(v[log[:,3]],d) and np.array_equal(v[log[:,3]-1],a)
        assert np.array_equal(((b+d[:,None]//2)//d[:,None]),y)
        assert np.array_equal((y.astype('<i8')**2).sum(1),log[:,5])
        A=(y+30)//61
        J=y-61*A
        exc=(A<-128)|(A>127)
        assert peak(J)<=30 and peak(A)<=135 and int(exc.sum(1).max())<=1
        rec=A-8*np.sign(A)*exc
        assert rec.min()>=-128 and rec.max()<=127
        for k in np.flatnonzero(exc.any(1)):
            j=int(np.argmax(exc[k]))
            exceptions.append(dict(case=case,stage=i,time=k,channel=j,H=y[k,j],A=A[k,j]))
        # One independent exact crossing check per stage plus all escapes and special rows.
        audit=np.union1d([(37*i+1)%t],np.flatnonzero(log[:,8]+log[:,14]))
        for idx in audit:
            X=elements(b[idx])
            def score(q):
                return eps-sum((w-q*((w+q//2)//q))**2 for w in X)+sum(w*w for w in X)-(R*q)**2
            assert score(int(a[idx]))>0>=score(int(d[idx]))
        cap=caps[i] if i else dict(max=peak(b),radius=max(map(norm,b)))
        W=cap['radius']
        T=cap['max']
        # d and prior are in the same shifted units as W and T.
        old=prev*(L+16)
        assert int(old.max())+max(W,32*T)+31*int(d.max())<1<<63 and isinstance(T,int)
        budget=[K*(T+int(q)+31*int(dd))+61*int(dd)*(Z+8*K) for q,dd in zip(old,d)]
        useful=[(2**32-17)*int(dd)-int(g) for g,dd in zip(old,d)]
        margin=min(useful)-W
        error=np.sqrt(((y/R-x/np.sqrt((x*x).sum(1)[:,None]+4295/4))**2).sum(1))
        details.append(dict(case=case,stage=i,rows=t,audit=len(audit),dmin=d.min(),dmax=d.max(),
            composite=sum(1 for dd in d if dd<1<<24 and sp[dd]!=dd),wide=int((d>1<<26).sum()),
            rough=int(((d-a)*16384>=a).sum()),second=log[:,7].sum(),correction=int((log[:,8]>0).sum()),
            fallback=log[:,14].sum(),window=log[:,20].sum(),extra=exc.sum(),weak=max(budget),
            refused=sum(b>=P for b in budget),max_only=sum(u<32*T for u in useful),
            failed=sum(u<W for u in useful),slack=margin,min_limit=min(useful),ratio=W/min(useful),
            error2=float(error@error),worst=float(max(error)),sha256=signature(y.tobytes()+log.tobytes())))
        prev=d.copy()
        if i<56:
            for _ in range(5 if i%2==0 else 1):w,data,_=tensor(data,t*1024)
            x+=w
    assert len(data)==f*(1 if case=='pmax' else 2)
    print(case,'finished',flush=True)
reg.save(out,'stages',details)
if exceptions:reg.save(out,'exceptions',exceptions)
def summary(stage):
    rows=[x for x in details if stage==-1 or x['stage']==stage]
    s=dict(stage=stage)
    for name in ['rows','audit','composite','wide','rough','second','correction','fallback','window','extra','refused','max_only','failed']:
        s[name]=sum(int(x[name]) for x in rows)
    for name in ['dmin','slack','min_limit']:s[name]=min(x[name] for x in rows)
    for name in ['dmax','weak','ratio','worst']:s[name]=max(x[name] for x in rows)
    s['rms']=math.sqrt(sum(x['error2'] for x in rows)/s['rows'])
    return s
summaryrows=[summary(i) for i in range(-1,57)]
assert summaryrows[0]['rows']==482334
reg.save(out,'summary',summaryrows)
print(summaryrows[0],flush=True)
