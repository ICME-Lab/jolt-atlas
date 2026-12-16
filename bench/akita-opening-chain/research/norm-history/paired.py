"""I0501 and I0513. Resample whole fixed histories with all token counts intact."""
from pathlib import Path
import csv,sys
import numpy as np
path=Path(sys.argv[1])
rows=list(csv.DictReader((path/'items.csv').open()))
pairs=[]
draw=np.random.default_rng(3570).integers(0,64,(30000,64))
for family in dict.fromkeys(r['family'] for r in rows):
    rr=[r for r in rows if r['family']==family]
    modes=list(dict.fromkeys(r['rule'] for r in rr))
    def get(mode):
        group=[r for r in rr if r['rule']==mode]
        assert [int(r['index']) for r in group]==list(range(64))
        return group
    old=get('old')
    n=np.array([int(r['targets']) for r in old])
    assert n.sum()==17375
    den=n[draw].sum(1)
    for mode in modes:
        arm=get(mode)
        assert all(all(a[k]==b[k] for k in ('item','inputs','targets','bf_correct','strong'))
                   for a,b in zip(arm,old))
        row=dict(family=family,rule=mode)
        for k in 'nll kl changed strong_changed correct bf_nll bf_correct'.split():
            key=k.removeprefix('bf_')
            v=np.array([float(a[key])-float(b[k]) for a,b in zip(arm,old)])
            v*=n if key in ('kl','nll') else 100
            lo,hi=np.percentile(v[draw].sum(1)/den,[2.5,97.5])
            row[k]=v.sum()/n.sum()
            row[k+'_lo'],row[k+'_hi']=lo,hi
        pairs.append(row)
with (path/'paired.csv').open('w') as f:
    w=csv.DictWriter(f,pairs[0],lineterminator='\n')
    w.writeheader()
    w.writerows(pairs)
