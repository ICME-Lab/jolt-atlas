"""I0502. Match the registered full r20 archive and count both plateau conditions."""
import csv,ctypes as ct,hashlib,sys
from pathlib import Path
import numpy as np
root,lib=map(Path,sys.argv[1:])
base=Path(__file__).resolve().parents[2]
out=base/'results/mass-tail'
check=ct.CDLL(str(lib.resolve())).tally
check.argtypes=[np.ctypeslib.ndpointer(dtype=t,flags='C') for t in (np.int32,np.float64,np.int64)]
check.restype=None
meta={r['name']:r for r in csv.DictReader((base/'results/common-quality/fixtures.csv').open()) if r['mode']=='r20'}
def get(name,dtype,shape):
    p=root/name
    assert hashlib.sha256(p.read_bytes()).hexdigest()==meta[name]['sha256']
    return np.memmap(p,mode='r',dtype=dtype,shape=shape)
def save(name,rows):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
q=get('q','<i2',(28,16,1024,128))
k=get('k','<i2',(28,8,1024,128))
e=get('e','<i4',131072)
assert np.all(np.diff(e)<=0) and (e>0).sum()==27832 and not get('mask','u1',224).any()
stats='peak equal_positive unequal zeros boundary fail_lower full_positive exact_total restore nearly_empty'.split()
more='groups omitted wide_slack wide_center peak_slack peak_center top_wide small_sum map_bits'.split()
records=[]
for l in range(28):
    for h in range(16):
        x,y=q[l,h].astype(float),k[l,h//2].astype(float)
        a,b=int((x*x).sum(1).max()),int((y*y).sum(1).max())
        assert a<=2**24 and b<=2**24 and 128*abs(x).max()*abs(y).max()<2**53
        score=np.ascontiguousarray(x@y.T)
        r=np.zeros(46,np.int64)
        check(e,score,r)
        src=dict(layer=l,head=h,qenergy=a,kenergy=b,live=1024*1025//2,**dict(zip(stats,map(int,r[:10]),strict=True)))
        for i,(guard,kind) in enumerate([('both','dyadic'),('both','runs'),('lower','dyadic'),('lower','runs')]):
            rec=dict(guard=guard,layout=kind,**src,**dict(zip(more,map(int,r[10+9*i:19+9*i]),strict=True)))
            assert rec['omitted']<=rec['zeros'] and rec['groups']*2<=rec['omitted']
            if guard=='both':assert rec['omitted']<=rec['zeros']-rec['boundary']
            records.append(rec)
    print(l,sum(r['zeros'] for r in records[-64::4]),flush=True)
save('heads',records)
result=[]
for guard,kind in dict.fromkeys((r['guard'],r['layout']) for r in records):
    data=[r for r in records if (r['guard'],r['layout'])==(guard,kind)]
    assert len(data)==448
    info=dict(guard=guard,layout=kind,rows=448*1024)
    for key in ['live','qenergy','kenergy']+stats+more:
        agg=max if key.startswith('peak') or key.endswith('energy') else sum
        info[key]=agg(r[key] for r in data)
    live,z,g=info['live'],info['omitted'],info['groups']
    info.update(zero_pct=100*info['zeros']/live,coverage_pct=100*z/live,
        free_one=live-z+g,with_slack=live-z+g+info['wide_slack'],
        fixed_two=live-z+2*g,public_bytes=(info['map_bits']+18*g+7)//8)
    result.append(info)
    print(info)
save('summary',result)
