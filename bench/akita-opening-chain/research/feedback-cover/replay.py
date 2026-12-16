"""I0537. Recurrent arithmetic and coverage, synthetic 128-channel heads."""
from pathlib import Path
import numpy as np
import sys,math,csv,ctypes as ct,hashlib
base=Path(__file__).resolve().parents[2]
out=base/'results/feedback-cover'
f=base/'research/prime-innovation/scan.py'
env={'__file__':str(f)}
exec(compile(f.read_text().split('def run(label')[0],str(f),'exec'),env)
clock=env['clock']
T,V,B=4096,128,65536
lib=ct.CDLL(str(Path(sys.argv[1]).resolve()))
p=np.ctypeslib.ndpointer(dtype='<i8',flags='C')
q=np.ctypeslib.ndpointer(dtype='<f8',flags='C')
lib.real.argtypes=[ct.c_int]+[p]*5+[q]*4
lib.pairs.argtypes=[ct.c_int,ct.c_int,ct.c_int64]+[p]*10
lib.real.restype=lib.pairs.restype=None
def write(file,rows):
    with (out/(file+'.csv')).open('w') as fp:
        w=csv.DictWriter(fp,rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def load(i):
    return list(csv.DictReader((out.parent/i/'integer.csv').open()))
def rms(x):return math.sqrt(float(np.mean(x*x)))
def direction(x,R):
    target=abs(x)*R[:,None]
    y=np.floor(target+.5).astype('<i8')
    while True:
        j=np.flatnonzero(np.sum(y*y,1)>R*R)
        if not j.size:break
        u=y[j]
        loss=1-2*(u-target[j])
        choice=np.argmin(np.where(u>0,loss/np.maximum(1,2*u-1),2.),axis=1)
        y[j,choice]-=1
    return y*np.sign(x).astype('<i8')
def modes(b,which):
    a=np.maximum(1,b)
    h=b.copy()
    while True:
        select=(h<which)&(b>0)&(a<=64)
        if not np.any(select):break
        a[select]*=4
        h[select]*=2
    assert (a<=256).all() and (h*h==a*b).all()
    return h,a
def decode(R,S,A):
    c=256*A
    t=257*c-B
    w=B+255*c
    b=(R>=w).astype('<i8')
    j=np.minimum(255,(R-t*b)//c)
    k=S//B
    x=R-c*j-t*b
    z=S-B*k
    for d,cap in ((x,B),(z,B),(j,256),(k,128),(b,2)):
        assert d.min()>=0 and d.max()<cap
    assert np.array_equal(x+256*A*(j+257*b)-B*b,R)
    assert np.array_equal(z+B*k,S)
    return b,j,k,(t<=R)&(R<w)
def checked():
    rows=[]
    keys=np.arange(B)
    u=keys//256-128
    b=(keys//128)%2-1
    t=keys%128-64
    assert np.unique(u+(b<<20)+(t<<40)).size==B
    for g in range(1,257):
        c=256*g
        d=2*B*g
        w=B+255*c
        t=d-w
        starts=np.sort(np.r_[c*np.arange(256),t+c*np.arange(256)])
        assert starts[0]==0 and starts[-1]+B==d and np.diff(starts).max()<=B
        r=np.unique((starts[:,None]+[-1,0,1,B-1,B]).reshape(-1))
        r=r[(0<=r)&(r<d)]
        decode(r,(r*3217+127)%(B*128),g)
        rows.append(dict(g=g,D=d,C=c,T=t,W=w,distinct=len(set(starts)),overlap=w-t,
                     stride_failure=d!=B+511*((d-B+510)//511),checks=r.size))
    write('gates',rows)
def build(label,pattern,seed):
    rng=np.random.default_rng(seed)
    e,s=clock(incs[label])
    v=rng.integers(-4096,4097,(T,V))
    ix=rng.integers(V,size=T)
    j=rng.integers(257,size=T)
    coord=pattern in ('half','varied','weak','hard')
    if pattern=='half':j[:]=128
    if pattern in ('weak','tiny'):
        j[:]=1
        ix[:]=0
        v[:]=np.where(np.arange(V)%2,1,-1)
    if pattern=='hard':
        j[:]=256
        ix[:]=0
        v[:]=4096*(1-2*(np.arange(T)%2))[:,None]
    if coord:
        k=q=np.eye(V)[ix]
    else:
        k=rng.normal(size=(T,V))
        k/=np.linalg.norm(k,axis=1)[:,None]
        if pattern=='tiny':k[:]=k[0]
        q=k
        if pattern=='independent':
            q=rng.normal(size=(T,V))
            q/=np.linalg.norm(q,axis=1)[:,None]
        if pattern=='low':j[:]=rng.integers(1,17,T)
        if pattern in ('aligned','independent'):j[:]=rng.permutation(np.arange(T)%257)
    U,Y=np.empty((2,T,V),float)
    lib.real(coord,e,s,j,ix,v,k,q,U,Y)
    Q=direction(q,np.full(T,128))
    for side in (0,1,16,32,64,256):
        if coord and side>1 and pattern!='weak':continue
        h,g=modes(j,side)
        K=direction(k,h)
        assert (np.sum(K*K,axis=1)<=h*h).all()
        assert (np.sum(Q*Q,axis=1)<=128**2).all()
        d=(2*B*g)[:,None]
        Da=d if side!=1 else B+511*((d-B+510)//511)
        for gain in (1,4,16):
            if not coord and gain==4:continue
            buf=np.empty((4,T,V),'<i8')
            lib.pairs(side==1,coord,gain,e,s,j,ix,v,K,Q,h,g,buf)
            a,y,m,l=buf
            assert np.array_equal((m+Da//2)//Da,a)
            assert np.array_equal((l+B*64)//(B*128),y)
            R=m+Da//2-Da*a
            S=l+B*64-B*128*y
            assert (R>=0).all() and (R<Da).all() and (S>=0).all() and (S<B*128).all()
            err=y*(128/(gain*s))[:,None]-Y
            result=dict(clock=label,pattern=pattern,gain=gain,arm=names[side],sites=y.size,
                max_m=int(abs(m).max()),max_post=int(abs(l).max()),max_u=int(abs(a).max()),
                max_y=int(abs(y).max()),zero=int(((K==0).all(1)&(j>0)).sum()),ref=rms(Y),
                err=rms(err),peak=float(abs(err).max()),same_input=int((a!=(m+d//2)//d).sum()),
                innovation_tie=int((R==0).sum()),query_tie=int((S==0).sum()),off_axis=int((S%128!=0).sum()),
                bit=-1,free=-1,byte_high=-1,t_nonzero=int((S>=B).sum()),
                digest=hashlib.sha256(buf[:2]).hexdigest())
            if side!=1:
                bit,byte,top,free=decode(R,S,g[:,None])
                result.update(bit=int(bit.sum()),free=int(free.sum()),byte_high=int((byte==255).sum()))
                assert result['same_input']==0
            if coord and side in (0,1):
                row=control[label,pattern,gain,names[side]]
                for a1,a2 in [('u','max_u'),('y','max_y'),('m','max_m'),('l','max_post'),('t_nonzero','t_nonzero')]:
                    assert result[a2]==int(row[a1])
                assert abs(result['err']-float(row['query_rms']))<1e-8
            rows.append(result)
    print(label,pattern,len(rows),flush=True)
names={0:'25exact',1:'25stride',16:'r16',32:'r32',64:'r64',256:'finest'}
control={(a['clock'],a['pattern'],int(a['g']),a['arm']):a for a in load('packed-feedback')}
incs={a['clock']:int(a['inc']) for a in load('prime-innovation')}
checked()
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
    for k in ['ref','err']:d[k]=rms(np.array([r[k] for r in rr]))
    for k in ('sites','zero','same_input','innovation_tie','query_tie','off_axis','bit','free','byte_high','t_nonzero'):
        d[k]=sum(r[k] for r in rr) if rr[0][k]>=0 else -1
    for k in ('max_m','max_post','max_u','max_y','peak'):d[k]=max(r[k] for r in rr)
    groups.append(d)
write('summary',groups)
