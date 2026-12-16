"""I0521. Frozen update histories. All changing arithmetic is after replay."""
import csv,ctypes as ct,hashlib,math,struct,sys
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/'research/attention'))
from measure import tensor
trace,lib=map(Path,sys.argv[1:])
out=base/'results/discrete-radius'
cases=dict.fromkeys(r['case'] for r in csv.DictReader((out.parent/'centered-normalization/geometry.csv').open()))
norm=ct.CDLL(str(lib)).radius
norm.argtypes=[ct.c_int64,ct.c_int64]+[ct.c_void_p]*3
norm.restype=None
D=1<<32
B=1<<16
E=4295<<62

def audit(R,p,given,meta):
    d,a,k,c,top,S,M,second,changed,l1,high,peak=map(int,meta)
    x=list(map(int,p))
    h=list(map(int,given))
    z=sum(i*i for i in x)+E
    def check(t):
        j=((t-1)//B).bit_length()
        A=1<<j
        assert 0<j<=32 and (t-B)%(A-1)==0
        assert B*A//2+A-1<=t<=B*A
        return A
    m=check(d)
    assert d==B+(m-1)*c and k==m.bit_length()-1
    def prev(t):
        A=check(t)
        return t-A+1 if t-2*(A-1)>=B*A//2 else B*A//2
    assert prev(d)==a and (d==top or d==prev(top))
    assert (R*prev(top))**2<z<=(R*top)**2
    assert h==[(v+d//2)//d for v in x]
    r=[v-d*u for u,v in zip(h,x)]
    assert S==sum(i*i for i in h) and M==sum(u*v for u,v in zip(h,r))
    assert high==sum(not -32768<=u<32768 for u in h) and peak==max(map(abs,h))
    assert all(0<=i+d//2-min(m-1,(i+d//2)//c)*c<B and i+d//2>=0 for i in r)
    assert z-(d*R)**2-sum(i*i for i in r)<=0
    assert second==int(z<=a*a*(R*R+256))
    def score(g):return z-(a*R)**2-sum((v-a*u)**2 for u,v in zip(g,x))
    h0=[(v+a//2)//a for v in x]
    assert score(h0)>0
    if score(h)<=0:
        assert changed>0 and changed==sum(u!=v for u,v in zip(h,h0))
        assert l1==sum(abs(u-v) for u,v in zip(h,h0))
    else:assert changed==l1==0

def save(name,rows):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def summary(case,R,mode,q):
    a=np.concatenate(q)
    d,b,k,c,top,s,m,second,j,l1,high,peak=a[:,:12].astype(np.int64).T
    err,delta=a[:,12:].T
    return dict(case=case,R=R,carry=mode,rows=len(a),changed=int(sum(d!=top)),second=int(second.sum()),
                corrections=int((j>0).sum()),support=int(j.sum()),l1=int(l1.sum()),
                high=int(high.sum()),peak=int(peak.max()),k_min=int(k.min()),k_max=int(k.max()),
                d_max=int(d.max()),wide=int((k>16).sum()),k_sum=int(k.sum()),
                S_max=int(s.max()),M_bits=int(abs(m).max()).bit_length(),M_peak=int(abs(m).max()),
                rms=float(np.sqrt(np.mean(err))),p99=float(np.sqrt(np.quantile(err,.99))),
                max=float(np.sqrt(err.max())),state_rms=float(np.sqrt(np.mean(delta))),
                state_peak=float(np.sqrt(delta.max())))

def test():
    # One-channel case with the actual epsilon. Select small offsets at the previous threshold.
    R=32768
    k=16
    c=40000
    d=B+((1<<k)-1)*c
    a=d-(1<<k)+1
    assert (a*R)**2>E
    x0=(2*(a*R)**2-E)//(2*a*R)+1
    p=np.zeros((6,1024),np.int64)
    p[:,0]=[x0,-x0,x0+1,-x0-1,0,1]
    p[4:,1]=[B*1024,-B*1024]
    h=np.empty(p.shape,np.int32)
    info=np.empty((len(p),12),np.int64)
    norm(R,len(p),p.ctypes.data,h.ctypes.data,info.ctypes.data)
    for x,y,o in zip(p,h,info):audit(R,x,y,o)
    assert min(info[:4,8])>0
    # Also test the exact no-epsilon counterexample of F3508.
    x,a,d=155533*R+1,155533,155536
    f=lambda t,u:x*x-(t*R)**2-(x-t*u)**2
    assert (x+d//2)//d==R-1 and (x+a//2)//a==R
    assert f(d,R-1)<=0 and f(a,R-1)<0<f(a,R)
    return info[:,8].tolist()

print('controls',test())
allrows={}
details=[]
buckets=[]
checks=[]
exceptions=[]
for case in cases:
    here=trace/case if case.startswith('p') else trace/'pnext'/case
    p,r=struct.unpack_from('<II',(here/'request').read_bytes())
    t=p+r-1
    data=np.memmap(here/'hints',mode='r',dtype='<i2')
    base_x=data[:t*1024].astype(np.int64).reshape(t,1024)
    data=data[t*1024:]
    carry={}
    q={}
    digests={}
    for i in range(57):
        ref=base_x*D
        scale=np.sqrt((base_x*base_x).sum(1)+4295/4)
        h=np.empty((t,1024),np.int32)
        meta=np.empty((t,12),np.int64)
        for R in (8192,16384,32768,65536,131072):
            for mode in ('prefix','decoded'):
                key=R,mode
                src=ref if mode=='prefix' or i==0 else carry[R]+inc
                norm(R,t,src.ctypes.data,h.ctypes.data,meta.ctypes.data)
                d=meta[:,0:1]
                if mode=='decoded':carry[R]=d*h
                a=h/R-base_x/scale[:,None]
                err=(a*a).sum(1)
                diff=(src-ref)/D
                drift=(diff*diff).mean(1)
                sample=np.union1d([(37*i+R//8192)%t],np.flatnonzero(meta[:,8]))
                for l in sample:audit(R,src[l],h[l],meta[l])
                for l in np.flatnonzero(meta[:,8]):
                    exceptions.append(dict(case=case,R=R,carry=mode,stage=i,time=l,
                        d=meta[l,0],a=meta[l,1],k=meta[l,2],S=meta[l,5],M=meta[l,6],
                        support=meta[l,8],l1=meta[l,9]))
                v=np.empty((t,14),dtype=np.longdouble)
                v[:,:12]=meta
                v[:,12:]=np.stack([err,drift],axis=1)
                q.setdefault(key,[]).append(v)
                sig=digests.setdefault(key,hashlib.sha256())
                sig.update(h)
                sig.update(meta)
                checks.append(dict(case=case,R=R,carry=mode,stage=i,checks=len(sample),
                    wide=int(sum(meta[:,2]>16)),changed=int(sum(meta[:,0]!=meta[:,4])),
                    corrections=int(sum(meta[:,8]>0)),M_peak=abs(meta[:,6]).max(),S_max=meta[:,5].max(),
                    high=meta[:,10].sum(),rms=math.sqrt(err.mean()),peak=math.sqrt(err.max()),
                    state_rms=math.sqrt(drift.mean()),state_peak=math.sqrt(drift.max())))
        if i<56:
            for _ in range(5 if i%2==0 else 1):w,data,_=tensor(data,t*1024)
            inc=w*D
            base_x+=w
    assert len(data)==r*(1 if case=='pmax' else 2)
    for (R,mode),values in q.items():
        row=summary(case,R,mode,values)
        row['M_peak']=max(v['M_peak'] for v in checks if (v['case'],v['R'],v['carry'])==(case,R,mode))
        row['M_bits']=int(row['M_peak']).bit_length()
        row['sha256']=digests[R,mode].hexdigest()
        details.append(row)
        allrows.setdefault((R,mode),[]).extend(values)
    print(case,t,len(exceptions),flush=True)
save('cases',details)
save('stages',checks)
totals=[]
for (R,mode),values in allrows.items():
    a=np.concatenate(values)
    for k in np.unique(a[:,2].astype(int)):
        v=a[a[:,2]==k]
        buckets.append(dict(R=R,carry=mode,k=k,rows=len(v),wide=int(k>16),corrections=int((v[:,8]>0).sum())))
    row=summary('all',R,mode,values)
    row['M_peak']=max(v['M_peak'] for v in details if (v['R'],v['carry'])==(R,mode))
    row['M_bits']=int(row['M_peak']).bit_length()
    totals.append(row)
save('summary',totals)
save('widths',buckets)
if exceptions:save('corrections',exceptions)
print('checked',sum(x['checks'] for x in checks),'corrected',len(exceptions),flush=True)
