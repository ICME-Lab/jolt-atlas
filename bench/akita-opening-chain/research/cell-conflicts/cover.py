"""Check all live cells of three Q10 requests. See I0334."""
import csv, ctypes as ct, hashlib, os, subprocess, sys, tempfile
from pathlib import Path
for key in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
here=Path(__file__).resolve()
sys.path.insert(0,str(here.parents[1]/'attention'))
from measure import clipped_dot, public

assert __debug__
src=Path(sys.argv[1])
root=here.parents[2]/'results'
dst=root/'cell-conflicts'
dst.mkdir(exist_ok=True)
names=('p54','p1024','wiki23')
for line in (root/'plateau-plans/sources.sha256').read_text().splitlines():
    digest,path=line.split()
    if set(names).intersection(Path(path).parts) or path=='pnext/model':
        with (src/path).open('rb') as stream:
            assert hashlib.file_digest(stream,'sha256').hexdigest()==digest
with (root/'attention/quotient.csv').open() as file:
    ref={(r['case'],int(r['layer']),int(r['head'])):r for r in csv.DictReader(file)}
with tempfile.TemporaryDirectory() as tmp:
    lib=Path(tmp)/'cc.so'
    subprocess.run([os.environ.get('CXX','c++'),'-std=c++20','-O3','-Wall','-Wextra',
        '-Werror','-fPIC','-shared',str(here.with_name('cover.cpp')),'-o',lib],check=True)
    cover=ct.CDLL(str(lib)).cover
    i32,i64=(np.ctypeslib.ndpointer(dtype=t,flags='C_CONTIGUOUS') for t in (np.int32,np.int64))
    cover.argtypes=[ct.c_int,ct.c_int,i32,i32,i32,i64,i64,i64,i64]
    cover.restype=None
methods=['scalar','rotary','eight','liveRotary','nested']
rows=[]
sums=[]

def save(name,data):
    with (dst/(name+'.csv')).open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=data[0],lineterminator='\n')
        w.writeheader()
        w.writerows(data)

def verify(q,k,s,t,ids,got):
    # Recompute the first batch per head by direct crossed score substitutions.
    expected=np.zeros_like(got)
    for a,p in enumerate(ids[:8]):
        i,j=divmod(int(p),len(q))
        for b,z in enumerate(ids[:a]):
            r,l=divmod(int(z),len(q))
            delta=q[i]*k[l]+q[r]*k[j]-q[i]*k[j]-q[r]*k[l]
            pair=delta.reshape(2,64).sum(axis=0)
            margin=t[i]+t[r]-s[i,j]-s[r,l]
            conflict=lambda v: np.clip(v,0,None).sum()>margin
            tests=(conflict(delta),conflict(pair),conflict(pair.reshape(-1,4).sum(axis=1)),
                   conflict(pair) and l<=i and j<=r, s[i,l]>t[i] and s[r,j]>t[r])
            for h,x in enumerate(tests):
                if x:
                    expected[h,a]+=1<<b
                    expected[h,b]+=1<<a
    assert np.array_equal(expected,got)

def inspect(name,layer,head,q,k,seed):
    n=len(q)
    s=np.ascontiguousarray(clipped_dot(q,k.T))
    live=np.tri(n,dtype=bool)
    m=np.where(live,s,-(1<<54)).max(axis=1)
    t=m-(63<<20)
    zeros=np.flatnonzero(live&(s<=t[:,None])).astype('i4')
    prev=ref[name,layer,head]
    assert len(zeros)==int(prev['pairs'])-int(prev['nonzero'])
    assert (m[:,None]-s)[live].max()==int(prev['max_gap'])
    assert max(abs(q).max(),abs(k).max())<1<<23
    # SplitMix64 finalizer on distinct padded position IDs. Stable across Python versions.
    v=zeros.astype('u8')+np.uint64(seed<<32)
    v=(v^(v>>30))*np.uint64(0xbf58476d1ce4e5b9)
    v=(v^(v>>27))*np.uint64(0x94d049bb133111eb)
    zeros=zeros[np.argsort(v^(v>>31))]
    out=np.zeros((5,10),'i8')
    sample=np.zeros((5,8),'i8')
    cover(n,len(zeros),zeros,np.ascontiguousarray(q,'i4'),np.ascontiguousarray(k,'i4'),
          s,t,out,sample)
    verify(q,k,s,t,zeros,sample)
    for method,line in zip(methods,out):
        sizes=line[2:]
        cap=lambda h: int(sum(min(c,h)*z for c,z in enumerate(sizes,1)))
        assert cap(8)==len(zeros) and int(line[0])==len(zeros)//8*28+sum(range(len(zeros)%8))
        rows.append(dict(case=name,T=n,layer=layer,head=head,method=method,
            pairs=n*(n+1)//2,zeros=len(zeros),compared=int(line[0]),incompatible=int(line[1]),
            **{'size'+str(c):int(z) for c,z in enumerate(sizes,1)},max1=cap(1),max2=cap(2),max4=cap(4)))

for ix,name in enumerate(names):
    start=len(rows)
    for l,n,Q,K,_,table,_ in public(src,name):
        assert all(table[:63]>0) and not table[63:].any()
        for h in range(16):
            inspect(name,l,h,Q[:,h],K[:,h//2],1+448*ix+16*l+h)
        if l%7==6:
            print(name,l+1,'layers',flush=True)
    for method in methods:
        group=[r for r in rows[start:] if r['method']==method]
        assert len(group)==448
        s={k:sum(r[k] for r in group) for k in list(group[0])[5:]}
        sums.append(dict(case=name,method=method,**s))
        print(name,method,s['zeros'],s['max1'],s['max2'],s['max4'],flush=True)
    save('heads',rows)
    save('summary',sums)
assert len(rows)==3*448*5 and len(sums)==15
