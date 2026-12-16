"""I0517. Compare stage-dependent permutations of complete historic traces."""
import csv,sys,struct,math
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/'research/attention'))
from measure import tensor
root=Path(sys.argv[1])
out=base/'results/centered-normalization'
old={(r['case'],int(r['step']),r['family']):r for r in csv.DictReader(
    (out.parent/'short-rectangle/coefficients.csv').open()) if r['b']=='2048'}
K=2**26-1
def save(name,r):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,r[0],lineterminator='\n')
        w.writeheader()
        w.writerows(r)

def tail(V,threshold):
    e=-(float(threshold)**2)/(2*np.maximum(1,V.astype(float)))
    h=e.max()
    return min(0.,float((math.log(256)+h+math.log(np.exp(e-h).sum()))/math.log(2)))


rows=[]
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
    T=1<<(t-1).bit_length()
    energies=np.zeros((57,T),'<i8')
    occupied=0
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
            occupied+=int(np.any(b!=0,axis=0).sum())
            energies[i,:t]+=(a*a).sum(1)
        if i<56:
            for _ in range(5 if i%2==0 else 1):
                w,data,_=tensor(data,t*1024)
            x+=w
    assert len(data)==r*(1 if case=='pmax' else 2)
    for m in [2**k for k in range(4,T.bit_length())]:
        for mult in (0,1,2,3,5,7,15,31):
            v=energies.reshape(57,-1,m).sum(axis=1)
            a=np.arange(m)^(mult*np.arange(57)[:,None]%(m))
            V=np.take_along_axis(v,a,axis=1).sum(0)
            assert V.sum()==energies.sum() and energies.max()<2**56
            rows.append(dict(case=case,t=t,padded=T,m=m,mult=mult,occupied=occupied,
                 peak_energy=V.max(),energy=V.sum(),log2=tail(V,2*K+1),bytes=m*512+m//8,
                 support_bytes=16*114*1024*T//m))
    print(case,t,T,occupied,*[(r['m'],round(r['log2'],1)) for r in rows if r['case']==case and r['mult']==1],flush=True)
save('geometry',rows)
