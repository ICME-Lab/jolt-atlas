"""I0456. Reprice projected products on the archived O0082 routing trace."""
from pathlib import Path
import csv,json,hashlib,sys
import numpy as np
out=Path(sys.argv[1])
src=out.parent/'maverick-routes'
file=src/'h100/routes.npy'
meta=json.loads((src/'h100/checked.json').read_bytes())
assert meta['checks']=='passed' and hashlib.sha256(file.read_bytes()).hexdigest()==meta['routes']
routes=np.load(file,allow_pickle=False)
assert routes.shape==(24,24,1024) and routes.dtype==np.uint8 and routes.max()<128
K,L,J,H=128,24,8192,5120
unit=J*H
all_down=L*K*unit
second=3*all_down
assert second==386547056640
def save(name,rows):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def stats(active):
    # counts distinct clients, not token multiplicities
    count=active.sum(1)
    clients=count.sum(1)
    union=(count>0).sum(1)
    solo=(count==1).sum(1)
    parts=solo+5*(union-solo)
    mult=clients.sum()
    same=union.sum()
    occ=mult*unit
    low=same*unit
    return dict(request_experts=mult,unique=same,one_client=solo.sum(),
                five_or_more=(count>=5).sum(),high_rank_cap=np.minimum(count,5).sum(),
                separate=occ,aligned=low,dense=all_down,
                low_extra=5*J*(mult-solo.sum()),
                second=second,early_ratio=low/occ,with_second_ratio=(low+second)/(occ+second),
                independent_peak_B=clients.max()*J*16,
                aligned_peak_B=union.max()*J*16,partial_peak_B=parts.max()*J*16,
                dense_peak_B=K*J*16)

archive=list(csv.DictReader((src/'support.csv').open()))
windows=[]
means=[]
cache={}
for ref in archive:
    t,b,n=map(int,(ref['positions'],ref['requests'],ref['windows']))
    if t not in cache:
        active=np.zeros((24,24,128),bool)
        layer,client=np.indices((24,24))
        active[layer[:,:,None],client[:,:,None],routes[:,:,:t]]=True
        cache[t]=active
    active=cache[t]
    items=[stats(active[:,i:i+b]) for i in range(25-b)]
    sums=[x['unique'] for x in items]
    assert n==len(sums) and sums[0]==int(ref['first_active'])
    assert (min(sums),max(sums))==(int(ref['min_active']),int(ref['max_active']))
    assert round(float(np.mean(sums)),3)==float(ref['mean_active'])
    for i,s in enumerate(items):windows.append(dict(positions=t,requests=b,start=i,**s))
    avg={k:float(np.mean([r[k] for r in items])) for k in items[0]}
    means.append(dict(positions=t,requests=b,windows=n,**avg))
assert len(means)==42 and len(windows)==6*sum(25-b for b in (1,2,4,8,12,16,24))
save('windows.csv',windows)
save('summary.csv',means)
per_pair=[]
full=cache[1024]
for l,(count,ref) in enumerate(zip(full.sum(1),csv.DictReader((src/'layers.csv').open()),strict=True)):
    assert int(ref['sum_single'])==count.sum() and int(ref['batch_experts'])==np.count_nonzero(count)
    for k,v in enumerate(np.bincount(count,minlength=25)):
        per_pair.append(dict(layer=2*l+1,clients=k,experts=v))
save('support.csv',per_pair)
print(windows[-1])
