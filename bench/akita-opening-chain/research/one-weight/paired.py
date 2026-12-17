"""Resample complete supplied histories. Preserve target weighting in each draw."""
from pathlib import Path
import csv,sys
import numpy as np
out=Path(sys.argv[1])
def read(name):
    with name.open() as f:return list(csv.DictReader(f))
raw=read(out/'fixed.csv')
assert len(raw)==256
base=read(out.parent/'connected-claim/items.csv')
old=read(out.parent/'short-prefix/fixed.csv')
def take(arm):
    v=[x for x in raw if x['arm']==arm]
    assert len(v)==64 and sum(int(x['targets']) for x in v)==17375
    for x,y in zip(v,base,strict=True):
        for k in ['item','inputs','targets']:assert x[k]==y[k]
        assert int(x['gap'])<131072
    return v
before=take('once24')
for x,y,z in zip(before,base,old,strict=True):
    assert x['policy_sha256']==y['policy_sha256'] and x['mismatch']==y['policy_mismatch']
    assert x['pred_sha256']==z['pred_sha256'] and x['trace_sha256']==z['digest']
pick=np.random.default_rng(2979).integers(0,64,size=(50000,64))
rows=[]
v=before
def column(k,x=None):return np.array([float(r[k]) for r in (v if x is None else x)])
n=column('targets')
den=n[pick].sum(1)
def add(label,w,scale=1.):
    draws=scale*w[pick].sum(1)/den
    lo,hi=np.quantile(draws,[.025,.975])
    rows.append(dict(arm=arm,metric=label,estimate=scale*w.sum()/n.sum(),lo=lo,hi=hi))
for arm in ('clip','omit','zero'):
    v=take(arm)
    assert (column('correct')-column('correct',before)==column('gains')-column('losses')).all()
    assert (abs(column('nll')-column('nll',before)-column('nll_delta'))<1e-13).all()
    for k in ('nll_delta','kl','tv'):add(k,n*column(k))
    add('BF16_KL_delta',n*(column('bf_kl')-column('bf_kl',before)))
    for k in ('greedy_change','decisions'):add(k+'_percent',column(k),100.)
    add('top1_target_delta_pp',column('correct')-column('correct',before),100.)
    add('policy_target_delta_pp',column('mismatch',before)-column('mismatch'),100.)
with (out/'paired.csv').open('w') as f:
    writer=csv.DictWriter(f,rows[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
for row in rows:
    if row['metric'] in ('top1_target_delta_pp','nll_delta','policy_target_delta_pp'):
        print(row['arm'],row['metric'],*[round(row[k],7) for k in ('estimate','lo','hi')])
