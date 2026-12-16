"""I0504. Dense words on disjoint lanes. All steps in one projection per request."""
import csv,sys,struct,hashlib,math,ctypes as ct
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/'research/attention'))
from measure import tensor
root,lib=map(Path,sys.argv[1:])
out=base/'results/block-filter'
old={(r['case'],int(r['step']),r['family']):r for r in csv.DictReader(
    (out.parent/'short-rectangle/coefficients.csv').open()) if r['b']=='2048'}
test=ct.CDLL(str(lib.resolve())).scan
test.argtypes=[ct.c_void_p]+[ct.c_int]*3+[ct.c_uint64]+[ct.c_void_p]*2
test.restype=None
P=2**64-59
K=2*31473663
def choice(n,m):
    for k in range(1,129):
        chunks=[128//k+int(j<128%k) for j in range(k)]
        scratch=8*m*2**max(chunks)
        if scratch>16*2**20:continue
        d=sum(2**e-1 for e in chunks)
        terms=k*n+(2*d-128)*m
        yield terms,k,d,scratch,min(chunks),max(chunks)

def measure(case,x,m):
    n=x.size
    count=n//m
    terms,k,d,scratch,small,large=min(choice(n,m))
    seed=int.from_bytes(hashlib.sha256(f'BlockFilter/{case}/{m}'.encode()).digest()[:8],'little')
    check=np.zeros(1+m+128,'<u8')
    z=np.zeros((128,m),'<i8')
    test(x.ctypes.data,n,m,k,seed,z.ctypes.data,check.ctypes.data)
    v,w=check[1:1+m].tolist(),check[1+m:].tolist()
    target=sum(a*sum(b*y for b,y in zip(v,row,strict=True)) for a,row in zip(w,z.tolist(),strict=True))%P
    assert target==int(check[0])
    assert count*32768<2**62
    top=int(abs(z).max())
    print(case,m,k,n,terms,top,target,flush=True)
    rows.append(dict(case=case,m=m,rows=count,sites=n,parts=k,min_bits=small,max_bits=large,
       scratch=scratch,terms=terms,per_site=terms/n,mask_bits=129*count,
       weight_terms=count*k+d,weight_per_site=(count*k+d)/n,slots=z.size,
       bytes=4*z.size,bytes24=3*z.size,peak=top,center_rms=math.sqrt(float((z.astype(float)**2).mean())),
       K=K,ok=int(top<=K),ok24=int(top<2**23),seed=seed,check=target,
       digest=hashlib.sha256(z).hexdigest()))
rows=[]
for case in dict.fromkeys(k[0] for k in old):
    here=root/case if case.startswith('p') else root/'pnext'/case
    model=here/'model' if case.startswith('p') else here.parent/'model'
    p,r=struct.unpack_from('<II',(here/'request').read_bytes())
    t=p+r-1
    gain=np.fromfile(model,'<i4',28*2304+1024).astype(np.int64)
    data=np.memmap(here/'hints',mode='r',dtype='<i2')
    x=data[:t*1024].astype(np.int64).reshape(t,1024)
    data=data[t*1024:]
    source=np.empty((57,2,t,1024),'<i2')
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
            source[i,j]=c
        if i<56:
            for _ in range(5 if i%2==0 else 1):
                w,data,_=tensor(data,t*1024)
            x+=w
    assert len(data)==r*(1 if case=='pmax' else 2)
    for m in ([16,32,64,128,256,512,1024] if case=='p1001' else [64,128,256]):
        measure(case,source,m)
    with (out/'projections.csv').open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
