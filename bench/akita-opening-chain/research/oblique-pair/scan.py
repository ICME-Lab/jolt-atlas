"""I0528. Frozen heads at the folded normalization, all real causal edges."""
from pathlib import Path
import ctypes as ct, math, hashlib, sys
import numpy as np
folder=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(folder/d) for d in ('folded-prefix','gram-cap','raw-head')]
import registered as reg
import iterate
import bounds
from iterate import P
trace,root,work,out=map(Path,sys.argv[1:])
stage=ct.CDLL(str(work.parent/'prefix-history/stage.dylib')).apply
stage.argtypes=[ct.c_int64]*3+[ct.c_void_p]*3
stage.restype=None
dll=ct.CDLL(str(work/'pair.dylib'))
i,u=ct.c_int64,ct.c_uint64
a,b,c0=[np.ctypeslib.ndpointer(dtype=d,flags='C') for d in ('<i8','<f8','<u8')]
dll.calc.argtypes=[i,a,a,a,i,u,c0,a,a,i,i,a,a]
dll.calc.restype=None
dll.rows.argtypes=[i,a,b,b,b]
dll.rows.restype=None
n=1024
Q=65437
def save(name,rows):reg.save(out,name,rows)
def upper(k,s):return (s*s<<max(0,2*k-21))>>max(0,21-2*k)
def cells():
    grid=[]
    for t in range(3,65537,8):
        q=65536+255*t
        if 2*q>1<<24 and all(q%d for d in range(3,1+math.isqrt(q),2)):
            w=pow(2,(q-1)//4,q)
            assert q%8==5 and w*w%q==q-1
            grid.append((q,t,w))
    lo=4295<<15
    for k in range(-12,21):
        for j,(q,t,w) in enumerate(grid):
            s=q+grid[min(j+1,len(grid)-1)][0]
            hi=min(P-1,upper(k,s))
            if hi<lo:continue
            assert upper(k,grid[-1][0])<lo<=hi<=upper(k,2*grid[-1][0])
            assert (700<<max(0,-k))**2*hi<=(q<<max(0,k))**2
            yield dict(q=q,stride=t,root=w,k=k,lo=lo,hi=hi,width=hi-lo+1)
            lo=hi+1
    assert lo==P
grid=list(cells())
save('cells',grid)
hi,ks,pr=[np.array([r[key] for r in grid],d) for key,d in [('hi','<u8'),('k','<i8'),('q','<i8')]]
get=bounds.model(root)
g0=np.array([[get(l,f'self_attn.{s}_norm') for s in 'qk'] for l in range(28)]).reshape(28,2,2,64)
p=np.sqrt(np.linalg.norm(g0[:,1],axis=1)/np.linalg.norm(g0[:,0],axis=1))
g=np.floor(g0*(256*26/16)*np.stack([p,1/p],axis=1)[:,:,None,:]+.5).astype('<i2')
assert hashlib.sha256(g).hexdigest()=='607a8246d947f2831903f909257eec210fdf301502101012ebe4e901283262b9'
tau=64*np.sqrt(128)*(26/16)**2
exp=np.floor((1<<20)*np.exp(-np.arange(131072)/tau)+.5).astype('<i4')
assert hashlib.sha256(exp).hexdigest()=='06cf5d742eeced84c544adc7de9af9fc9edefeefb221c74fa3855df5ff94ec94'
exp=exp.astype('<i8')
theta=np.arange(n)[:,None]*1e6**(-np.arange(0,128,2)/128)
co,si=(np.floor(x*256+.5).astype('<i8') for x in (np.cos(theta),np.sin(theta)))
other=np.arange(128)^64
tri=np.tri(n,dtype=bool)
count=n*(n+1)//2
coords,heads,pairs=[],[],[]
names=['nearest','fixed','dynamic','dense','naf']
def rotate(z,v,A,C):
    val=np.ldexp(z.astype(float),-v)
    return (A*val+C*val[:,other])/np.sqrt((1<<19)*(val**2).sum(1)+4295/64)[:,None]
def shaped(z,A,C):
    x=(z+32768)>>16
    s=32*(x*x).sum(1)+4295
    d=np.fromiter((128*math.isqrt(int(t)) for t in s),'<i8')
    m=np.maximum(1,(d-2)//65535)
    for k in (1,2,4,8):m|=m>>k
    d=np.where(d<65536,d,65536+(2*((d-65536+m-1)//(2*m))+1)*m)[:,None]
    return (A*x+C*x[:,other]+d//2)//d
def verify(z,v,A,C,values,meta):
    r=sum(int(t)**2 for t in z)+(4295<<(2*v-25))
    d=r<<19
    cell=grid[int(meta[0])]
    assert cell['lo']<=r<=cell['hi']
    def near(x):return (1 if x>=0 else -1)*((math.isqrt(4*x*x//d)+1)//2)
    def naf(t):
        j,y=0,0
        while t:
            h=2-t%4 if t%2 else 0
            y+=h*near(Q<<j)
            j+=1
            t=(t-h)//2
        return y
    for k in range(64):
        a,b,c,f,x,y=map(int,(A[k],C[k],C[64+k],A[64+k],z[k],z[64+k]))
        assert values[0,k]==near(a*x+b*y) and values[0,k+64]==near(c*x+f*y)
        for mode,coef in enumerate((lambda t:near(t*Q),naf),3):
            m=coef(256*a-11*c)*x+coef(256*b-11*f)*y
            n1=coef(256*c-9*a)*x+coef(256*f-9*b)*y
            h=(m+14570*n1+32718)//Q
            assert values[mode,k]==(256*h-57*n1+32718)//Q
            assert values[mode,k+64]==(9*h-2*n1+32718)//Q
def layer(l,role,h,Y,Y0):
    gains=g[l,int(role=='k')].astype(np.int64)
    A=np.concatenate([co*gains[0],co*gains[1]],axis=1)
    C=np.concatenate([-si*gains[1],si*gains[0]],axis=1)
    W=get(l,f'self_attn.{role}_proj')*get(l,'input_layernorm')
    answers=[]
    yf=Y.astype(float)
    for j,w in enumerate(W.reshape(-1,128,1024)):
        ideal=rotate(Y0@w.T,0,A,C)
        eff=rotate(yf@w.T,h,A,C)
        cases={}
        def product(v):
            # Select the same column scales as in the full registered projection.
            wi=full[v][128*j:128*j+128].astype('<i8')
            assert int(abs(wi).max())*int(abs(Y).max())*1024<2**53
            return wi,np.ascontiguousarray(yf@wi.astype(float).T,dtype='<i8')
        def emit(tag,ref,t):
            err=t-ideal
            local=t-ref
            shift=ref-eff
            coords.append(dict(layer=l,role=role,head=j,h=h,mode=tag,sites=t.size,
              sse=float((err*err).sum()),peak=float(abs(err).max()),SSE_weight=float((shift*shift).sum()),
              local_sse=float((local*local).sum()),local_peak=float(abs(local).max()),
              changed=int(np.count_nonzero(t!=np.floor(ref+.5))),peak_code=int(abs(t).max())))
            cases[tag]=t.astype(float)
        if not j:full={v:reg.pack(W,v-h)[0] for v in (26,22)}
        _,z=product(26)
        emit('control',rotate(z,26,A,C),shaped(z,A,C))
        for target in (26,22):
            v=target
            while True:
                if v not in full:full[v]=reg.pack(W,v-h)[0]
                w0,z=product(v)
                cap=int(iterate.caps(w0,4)[-1])*reg.limit(h)**2+(4295<<(2*v-25))
                if cap<P:break
                v-=1
                assert v>=20
            nu=max(0,int(ks[np.searchsorted(hi,cap)]))
            ans=np.empty((len(names),n,128),'<i8')
            meta=np.zeros((n,12),'<i8')
            dll.calc(n,z,A,C,v,cap,hi,ks,pr,len(hi),nu,ans,meta)
            at=(331*j+279*l+int(role=='k')*409)%n
            verify(z[at],v,A[at],C[at],ans[:,at],meta[at])
            ref=rotate(z,v,A,C)
            assert abs(ref-ans[0]).max()<.5000001
            for mode,t in zip(names,ans):emit(f'{mode}{target}',ref,t)
            heads.append(dict(layer=l,role=role,head=j,h=h,target=target,v=v,cap=cap,nu=nu,
              min_k=meta[:,1].min(),max_k=meta[:,1].max(),labels=len(np.unique(meta[:,0])),
              **{s:meta[:,k].sum() if k in [6,7] else meta[:,k].max() for k,s in enumerate(
                 ['max_fixed','max_dynamic','max_dense','max_naf','cross_dense','cross_naf',
                  'err_a_dense','err_a_naf','err_b_dense','err_b_naf'],2)}))
        answers.append((ideal,cases))
    return answers
def measure(l,h,j,q,k):
    ideal=q[0]@k[0].T
    ma=np.where(tri,ideal,-np.inf)
    base=np.exp((ma-ma.max(1,keepdims=True))/tau)
    base=np.ascontiguousarray(base/base.sum(1,keepdims=True))
    for name,q0 in q[1].items():
        s=np.ascontiguousarray(q0@k[1][name].T)
        st=np.zeros(5)
        dll.rows(n,exp,s,base,st)
        e=np.where(tri,(s-ideal)/tau,0)
        pairs.append(dict(layer=l,head=j,h=h,mode=name,pairs=count,sse=float((e*e).sum()),
          peak=float(abs(e).max()),tv=st[0],worst=st[1],max_gap=int(st[3]),bad=int(st[4])))
for l,x in enumerate(bounds.states(trace/'p1001','p1001')):
    raw=np.ascontiguousarray(x*(1<<32),dtype='<i8')
    Y0=x*32/np.sqrt((x.astype(float)**2).sum(1)+4295/4)[:,None]
    for h in (10,8):
        Y=np.empty((n,1024),'<i4')
        log=np.empty((n,22),'<i8')
        stage(20,h,n,raw.ctypes.data,Y.ctypes.data,log.ctypes.data)
        assert not np.any(log[:,14]) and int(log[:,5].max())<=reg.limit(h)**2
        Qs,Ks=[layer(l,r,h,Y,Y0) for r in 'qk']
        for j,qh in enumerate(Qs):measure(l,h,j,qh,Ks[j//2])
        del Qs,Ks
    print('layer',l,'heads',len(heads),'scores',len(pairs),flush=True)
save('coordinates',coords)
save('heads',heads)
save('scores',pairs)
summary=[]
for h in (10,8):
    for mode in dict.fromkeys(r['mode'] for r in coords):
        z=[r for r in coords if r['h']==h and r['mode']==mode]
        s=[r for r in pairs if r['h']==h and r['mode']==mode]
        assert len(z)==672 and len(s)==448
        def rms(t,key,count):return math.sqrt(sum(r[key] for r in t)/sum(r[count] for r in t))
        summary.append(dict(h=h,mode=mode,sites=sum(r['sites'] for r in z),
          rms=rms(z,'sse','sites'),peak=max(r['peak'] for r in z),weight=rms(z,'SSE_weight','sites'),
          local=rms(z,'local_sse','sites'),changed=sum(r['changed'] for r in z),peak_code=max(r['peak_code'] for r in z),
          score_rms=rms(s,'sse','pairs'),score_peak=max(r['peak'] for r in s),
          tv=sum(r['tv'] for r in s)/(448*n),worst=max(r['worst'] for r in s),
          max_gap=max(r['max_gap'] for r in s),bad=sum(r['bad'] for r in s)))
save('summary',summary)
print('done',len(summary),len(grid))
