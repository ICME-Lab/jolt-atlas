"""Descriptive contrasts on the same 64 complete histories as norm-history."""
from pathlib import Path
import csv,sys
import numpy as np
p=Path(sys.argv[1])
src=list(csv.DictReader((p/'items.csv').open()))
draw=np.random.default_rng(3570).integers(0,64,(30000,64))
out=[]
for a,b in [('once24','direct24'),('round24h10','once24'),('once24','replay'),
        ('virtual24p8','round24h8'),('virtual26p8','virtual26p10'),
        ('virtual28p8','virtual28p10'),('virtual28p8','round28h8'),
        ('virtual30p10','virtual28p8'),('virtual32p10','virtual28p8')]:
    x,y=([r for r in src if r['rule']==rule] for rule in (a,b))
    assert len(x)==len(y)==64 and all(u['item']==v['item'] and u['targets']==v['targets']
        and u['inputs']==v['inputs'] for u,v in zip(x,y))
    w=np.array([int(i['targets']) for i in x])
    assert w.sum()==17375
    row=dict(first=a,second=b)
    for k in ('kl','nll'):
        d=w*np.array([float(i[k])-float(j[k]) for i,j in zip(x,y)])
        l,h=np.percentile(d[draw].sum(1)/w[draw].sum(1),[2.5,97.5])
        row.update({k:d.sum()/w.sum(),k+'_lo':l,k+'_hi':h,k+'_wins':int((d<0).sum())})
    out.append(row)
with (p/'contrasts.csv').open('w') as f:
    z=csv.DictWriter(f,out[0],lineterminator='\n')
    z.writeheader()
    z.writerows(out)
