"""I0655. Resample questions with all four orders kept together."""
import csv
import numpy as np
from single import out,save
rows=list(csv.DictReader((out/'choices4.csv').open()))
assert len(rows)==1024
items=[]
for i in range(0,len(rows),4):
    group=rows[i:i+4]
    key=int(group[0]['target'])
    assert len(set((r['id'],r['split'],r['target']) for r in group))==1
    assert [int(r['shift']) for r in group]==list(range(4))
    rec=dict(split=group[0]['split'],id=group[0]['id'],target=key)
    rec['KL']=np.mean([float(r['KL']) for r in group])
    rec['full_changes']=sum(r['ref_winner']!=r['head_winner'] for r in group)
    orders=[]
    for name in ['ref','head']:
        a=np.array([[float(r[name+'_'+c]) for c in 'ABCD'] for r in group])
        pick=(a.argmax(axis=1)+np.arange(4))%4
        ell=np.stack([np.roll(row,j) for j,row in enumerate(a)]).mean(axis=0)
        rec[name+'_orders']=''.join('ABCD'[k] for k in pick)
        rec[name+'_first']=pick[0];rec[name+'_mean']=ell.argmax()
        rec[name+'_margin']=ell[key]-max(np.delete(ell,key))
        rec[name+'_ties']=int((ell==ell.max()).sum()>1)
        rec[name+'_stable']=int((pick==pick[0]).all())
        rec[name+'_all']=int((pick==key).all())
        rec[name+'_mass']=np.mean([float(r[name+'_mass']) for r in group])
        rec[name+'_strict']=np.mean([int(r[name+'_free']) for r in group])
        rec[name+'_order']=np.mean(pick==key)
        orders.append(pick)
    rec['letter_changes']=np.count_nonzero(orders[0]!=orders[1])
    items.append(rec)
save('choice-items4',items)
rng=np.random.default_rng(71642);res=[]
for split in ['Easy','Challenge','both']:
    sub=[r for r in items if r['split']==split or split=='both']
    size=len(sub)
    assert size==(256 if split=='both' else 128)
    ix=rng.integers(size,size=(20000,size))
    def field(key):return np.array([r[key] for r in sub])
    for metric in ['first','mean','order','strict','stable','all','ties','mass']:
        a,b=[field(name+'_'+metric) for name in ['ref','head']]
        diff=np.count_nonzero(a!=b)
        if metric in ('first','mean'):
            a,b=a==field('target'),b==field('target')
        d=b.astype(float)-a
        lo,hi=np.quantile(d[ix].mean(1),[.025,.975])
        rec=dict(split=split,metric=metric,n=size,ref=a.mean(),head=b.mean(),difference=d.mean(),
            lower=lo,upper=hi,different=diff,gain=np.sum(d>0),loss=np.sum(d<0),
            changes=field('letter_changes').sum(),full=field('full_changes').sum(),KL=field('KL').mean())
        res.append(rec)
        print(split,metric,a.mean(),b.mean(),lo,hi,diff)
save('choice-summary4',res)
