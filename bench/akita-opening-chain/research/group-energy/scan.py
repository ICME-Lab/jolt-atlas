"""I0500. Use all ten prior full state histories without changing any word."""
from pathlib import Path
import csv,ctypes as ct,struct,sys
import numpy as np
base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/"research/attention"))
from measure import tensor
root,lib=map(Path,sys.argv[1:])
scan=ct.CDLL(str(lib.resolve())).scan
P=np.ctypeslib.ndpointer(dtype=np.int64,flags='C')
scan.argtypes=[ct.c_int,P,P]
scan.restype=None
out=base/"results/group-energy"
read=lambda f:list(csv.DictReader((out.parent/f).open()))
ref={(r['case'],int(r['step'])):r for r in read("low-energy/steps.csv")}
filters=[r for r in read("short-rectangle/coefficients.csv") if r['family']=='X']
which={(r['case'],int(r['step']),int(r['b'])):r for r in filters}
def save(name,rows):
    with (out/(name+'.csv')).open('w') as f:
        c=csv.DictWriter(f,rows[0],lineterminator='\n')
        c.writeheader()
        c.writerows(rows)
def exact(t):
    p=np.r_[0,np.cumsum(t)]
    best=np.zeros(len(t)+1,np.int64)
    for j in range(len(t)-1,-1,-1):
        a=np.flatnonzero((p[j+1:]-p[j])<=1073725440)+j+1
        best[j]=1+best[j+1]
        if len(a):best[j]=min(best[j],int(best[a].min())+2)
    return best[0]
groups,summary=[],[]
assert 1024*125894652*125894653<2**64-59
for name in dict.fromkeys(a for a,i in ref):
    here=root/name if name.startswith('p') else root/'pnext'/name
    p,r=struct.unpack_from("<II",(here/"request").read_bytes())
    t=p+r-1
    data=np.memmap(here/'hints',mode='r',dtype='<i2')
    x=data[:t*1024].astype(np.int64).reshape(t,1024)
    data=data[t*1024:]
    rows=[]
    for step in range(57):
        h=(x+32768)//65536
        l=x-65536*h
        u=l*(l+1)
        assert u.min()>=0 and u.max()<=2**30-32768 and abs(h).max()<=127
        check=ref[name,step]
        a=(l*l).sum(1)
        assert int(a.max())==int(check['peak']) and np.count_nonzero(h)==int(check['nonzero'])
        assert int(a.sum())==int(which[name,step,2048]['low_ss'])
        S=u.sum(1)-l.sum(1)+(h*(131072*l+4294967296*h)).sum(1)
        assert S.max()==int(check['energy']) and np.array_equal(S,(x*x).sum(1))
        matrix=np.zeros((2,2,6),np.int64)
        scan(t,l,matrix)
        if step in (0,28,56):
            sample=np.zeros_like(matrix)
            scan(1,l[-1:],sample)
            for j,v in enumerate((l[-1]**2,u[-1])):
                assert exact(v)==1024+2*sample[j,1,0]-sample[j,1,1]
        for j,poly in enumerate(('square','centered')):
            for k,kind in enumerate(('dyadic','runs')):
                n,used,bits,peak,total,whole=map(int,matrix[j,k])
                direct=x.size-used
                assert 3*n<=used<=x.size and total<=int((a.sum(),u.sum())[j])
                if k:assert direct+2*n<=rows[-1]['occurrences']
                rows.append(dict(case=name,step=step,poly=poly,layout=kind,sites=x.size,
                       groups=n,covered=used,direct=direct,largest=peak,whole_rows=whole,
                       occurrences=direct+2*n,early=n,bits=bits,public_moment_bytes=4*n))
        if step<56:
            for _ in range(5 if step%2==0 else 1):
                w,data,_=tensor(data,t*1024)
            x+=w
    assert len(data)==r*(1 if name=='pmax' else 2)
    groups.extend(rows)
    for j,poly in enumerate(('square','centered')):
        for k,kind in enumerate(('dyadic','runs')):
            sel=[a for a in rows if a['poly']==poly and a['layout']==kind]
            assert len(sel)==57
            sites=sum(a['sites'] for a in sel)
            for b in (258,512,2048,4096):
                ff=[which[name,a['step'],b] for a in sel]
                ok=[a for a,f in zip(sel,ff) if int(f['passes'])]
                def total(k):return sum(a[k] for a in ok)
                def work(k):return sum(int(f[k]) for f in ff if int(f['passes']))
                fails=sites-total('sites')
                bits=total('bits')+57
                coeff=sum((b+int(f['c'])-1)*4 for f in ff if int(f['passes']))
                checks=fails+total('occurrences')
                summary.append(dict(case=name,poly=poly,layout=kind,b=b,sites=sites,passing=len(ok),
                    fallback=fails,whole_rows=total('whole_rows'),groups=total('groups'),
                    direct=fails+total('direct'),checks=checks,ratio=checks/sites,
                    all_checks=sites+checks,extra_early=total('early'),
                    partition_bits=bits,partition_bytes=(bits+7)//8,coeff_bytes=coeff,
                    filter_terms=sum(int(f['inner'])+int(f['outer']) for f in ff),
                    passing_terms=work('inner')+work('outer'),moment_bytes=total('public_moment_bytes')))
    print(name,[(s['layout'],s['checks'],s['partition_bytes']) for s in summary if s['case']==name
                and s['poly']=='centered' and s['b']==2048],flush=True)
save('steps',groups)
save('summary',summary)
