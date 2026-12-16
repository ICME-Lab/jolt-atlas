"""I0516. Full X and Y projections after isolating a constant prefix."""
import csv,sys,struct,hashlib,math,ctypes as ct
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/'research/attention'))
from measure import tensor
root,lib=map(Path,sys.argv[1:])
out=base/'results/centered-lanes'
old={(r['case'],int(r['step']),r['family']):r for r in csv.DictReader(
    (out.parent/'short-rectangle/coefficients.csv').open()) if r['b']=='2048'}
test=ct.CDLL(str(lib.resolve())).scan
test.argtypes=[ct.c_void_p]+[ct.c_int]*3+[ct.c_uint64]+[ct.c_void_p]*3
test.restype=None
P=2**64-59
K=2**26-1
def choice(n,m):
    for k in range(1,129):
        chunks=[128//k+int(j<128%k) for j in range(k)]
        scratch=8*m*2**max(chunks)
        if scratch>16*2**20:continue
        d=sum(2**e-1 for e in chunks)
        terms=k*n+(2*d-128)*m
        yield terms,k,d,scratch,min(chunks),max(chunks)

def save(name,r):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,r[0],lineterminator='\n')
        w.writeheader()
        w.writerows(r)

def tail(V,threshold):
    e=-(float(threshold)**2)/(2*np.maximum(1,V.astype(float)))
    h=e.max()
    return min(0.,float((math.log(256)+h+math.log(np.exp(e-h).sum()))/math.log(2)))

def measure(case,src,part,which,order,m,E):
    t=src.shape[-2]
    if order=='time':
        b=(-t)%m
        if b:src=np.pad(src,((0,0),(0,0),(0,b),(0,0)))
        x=np.ascontiguousarray(src.transpose(0,1,3,2)).reshape(-1,m)
    else:x=np.ascontiguousarray(src).reshape(-1,m)
    n=x.size
    V=np.zeros(m,np.int64)
    for start in range(0,n//m,8192):
        a=x[start:start+8192].astype(np.int64)
        V+=(a*a).sum(0)
    if order=='time':
        assert np.array_equal(V,np.pad(E,(0,(-t)%m)).reshape(-1,m).sum(0))
    assert x.dtype==np.int32 and n//m*(1<<24)<2**62 and int(V.sum())==int(E.sum())
    terms,k,d,scratch,small,large=min(choice(n,m))
    seed=int.from_bytes(hashlib.sha256(f'BlockFilter/{case}/{m}'.encode()).digest()[:8],'little')
    check=np.zeros(2+m+128,'<u8')
    z=np.zeros((128,m),'<i8')
    center=np.zeros(m,'<i8')
    test(x.ctypes.data,n,m,k,seed,z.ctypes.data,center.ctypes.data,check.ctypes.data)
    assert np.array_equal(center%2,V%2)
    y=z-(center+V%2)//2
    v,w=check[1:1+m].tolist(),check[1+m:-1].tolist()
    def mix(z):return sum(a*sum(b*h for b,h in zip(v,line)) for a,line in zip(w,z.tolist()))%P
    assert mix(z)==int(check[0]) and 2*mix(y)%P==int(check[-1])
    raw=int(abs(z).max())
    peak=int(abs(y).max())
    print(case,part,which,order,m,raw,peak,round(tail(V,2*K+1),2),flush=True)
    rows.append(dict(case=case,part=part,source=which,order=order,m=m,real=E.size*57*1024*len(which),
      sites=n,parts=k,terms=terms,weight_terms=n//m*k+d,scratch=scratch,peak_energy=int(V.max()),
      energy=int(V.sum()),bound=K,raw_peak=raw,raw_ok=int(raw<=K),center_peak=peak,ok=int(peak<=K),
      raw_log2=tail(V,K+1),center_log2=tail(V,2*K+1),slots=y.size,bytes=4*y.size,
      parity_bytes=0 if which=='X' and order=='time' else (m+7)//8,seed=seed,
      check=int(check[0]),doubled=int(check[-1]),digest=hashlib.sha256(y).hexdigest()))

rows=[]
slots=[]
for case in dict.fromkeys(k[0] for k in old):
    here=root/case if case.startswith('p') else root/'pnext'/case
    model=here/'model' if case.startswith('p') else here.parent/'model'
    p,r=struct.unpack_from('<II',(here/'request').read_bytes())
    t=p+r-1
    ids=np.fromfile(here/'request',dtype='<u4',offset=8,count=t)
    run=int(np.flatnonzero(ids!=ids[0]).min(initial=t))
    assert 0<run<t
    gain=np.fromfile(model,'<i4',28*2304+1024).astype(np.int64)
    data=np.memmap(here/'hints',mode='r',dtype='<i2')
    x=data[:t*1024].astype(np.int64).reshape(t,1024)
    data=data[t*1024:]
    source=np.empty((57,2,t,1024),'<i4')
    energies=np.zeros((2,t),'<i8')
    for i in range(57):
        start=i//2*2304+i%2*1280
        s=(x*x).sum(axis=1)
        assert int(s.max())<=2**56
        h=np.fromiter(map(math.isqrt,4*s+4295),np.int64)[:,None]
        y=(x*(((1<<31)+h)//(2*h))*gain[start:start+1024]+(1<<23))//(1<<24)
        for j,(kind,a) in enumerate([('X',x),('Y',y)]):
            prev=old[case,i,kind]
            b=(a+32768)//65536
            c=a-b*65536
            assert abs(b).max()<=127 and np.count_nonzero(b)==int(prev['high'])
            assert int((c*c).sum())==int(prev['low_ss']) and c.size==int(prev['sites'])
            source[i,j]=a
            energies[j]+=(a*a).sum(1)
            for name,view in [('full',b),('after',b[run:])]:
                occ=np.any(view!=0,axis=0)
                slots.append(dict(case=case,step=i,family=kind,part=name,t=t,run=run,
                   occupied=int(occ.sum()),nonzero=int(np.count_nonzero(view)),peak=int(abs(view).max()),
                   active=int(occ.sum())*len(view),aligned=int(occ.sum())*((t+127)//128)*128))
        if i<56:
            for _ in range(5 if i%2==0 else 1):
                w,data,_=tensor(data,t*1024)
            x+=w
    assert len(data)==r*(1 if case=='pmax' else 2)
    for part in ['full','after']:
        if part=='after':
            source[:,:,:run]=0
            energies[:,:run]=0
        for n,which in [(1,'X'),(2,'XY')]:
            for order in ('channel','time'):
                sizes=[16,32,64,128,256,512] if case=='p1001' and which=='X' and order=='time' else [128]
                for m in sizes:
                    measure(case,source[:,:n],part,which,order,m,energies[:n].sum(0))
    save('projections',rows)
    save('slots',slots)
    del source
totals=[]
for case in [*dict.fromkeys(r['case'] for r in slots),'all']:
  for part in ['full','after']:
    for kind in ['X','Y','XY']:
        sub=[r for r in slots if case in (r['case'],'all') and r['family'] in kind and r['part']==part]
        vals={k:sum(r[k] for r in sub) for k in ['occupied','nonzero','active','aligned']}
        totals.append(dict(case=case,part=part,family=kind,peak=max(r['peak'] for r in sub),**vals))
save('support',totals)
