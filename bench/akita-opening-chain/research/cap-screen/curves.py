"""E03090. Ordered quality thresholds, all attempts charged at the given budget."""
from pathlib import Path
import csv,sys
import numpy as np
from certify import cut,save

src,dest=map(Path,sys.argv[1:])
def read(root,name):
    with (root/(name+'.csv')).open() as f:return list(csv.DictReader(f))
crit={int(r['margin_pp']):int(r['c']) for r in read(dest,'critical')}
assert crit=={1:280,3:283,5:284}
N=1063
items=read(src,'items')
def group(tag):
    q=sorted((r for r in items if r['mode']==tag),key=lambda r:int(r['item']))
    assert [int(r['item']) for r in q]==list(range(256,1319))
    return q
def val(q,k):return np.array([int(x[k]) for x in q],np.int64)
reference=group('base')
base=val(reference,'correct')
grid,bounds=[],[]
for tag in dict.fromkeys(r['mode'] for r in items if r['mode']!='base'):
    q=group(tag)
    assert all(x['question_sha256']==y['question_sha256'] for x,y in zip(q,reference,strict=True))
    p=val(q,'prompt')
    t=p+val(q,'generated')-1
    ok=val(q,'eligible')
    raw=val(q,'correct')
    stop=val(q,'stop')
    assert max(t)<=700 and max(p)<=192 and np.all(ok<=raw) and np.all(raw<=stop)
    status={e:True for e in crit}
    records=[]
    for m in range(700,191,-1):
        r=np.minimum(t,m)
        done=t<=m
        xy=ok*done
        gain=int(np.sum(xy>base))
        loss=int(np.sum(xy<base))
        c=int(xy.sum())
        assert gain-loss==c-int(base.sum())
        local=256 if tag in ('sink128','r20sink') else 0
        b=np.minimum(128,r)
        live=int(((448-local)*r*(r+1)//2+local*(r*b-b*(b-1)//2)).sum())
        size=1<<np.ceil(np.log2(r)).astype(np.int64)
        padded=int(((448-local)*size**2//2+local*size*np.minimum(size,128)+(0 if local else 256*size)).sum())
        row=dict(mode=tag,limit=m,cutoff=int(sum(~done)),stop=int(stop@done),raw=int(raw@done),
            credit=c,win=gain,loss=loss,pp=(gain-loss)*100/N,positions=int(r.sum()),
            live=live,padded=padded,positions_per_success=(r.sum()/c if c else ''),
            live_per_success=(live/c if c else ''),padded_per_success=(padded/c if c else ''))
        for e,k in crit.items():
            threshold=cut(N,e,k,gain+loss)
            status[e]&=gain>=threshold
            row[f'min_wins_{e}']=threshold
            row[f'cert_{e}']=int(status[e])
        records.append(row)
    assert records[0]['credit']==int(ok.sum()) and records[0]['cutoff']==0
    assert all(x['credit']>=y['credit'] and x['live']>=y['live'] for x,y in zip(records,records[1:]))
    grid.extend(records)
    for e in crit:
        for policy in ('observed','certified'):
            feasible=[r for r in records if r['credit'] and
                (r[f'cert_{e}'] if policy=='certified' else 100*(r['win']-r['loss'])>=-N*e)]
            for metric in ('positions','live','padded'):
                key=metric+'_per_success'
                best=min(feasible,key=lambda r:r[key]) if feasible else None
                bounds.append(dict(mode=tag,margin_pp=e,scope=policy,unit=metric,
                    minimum=feasible[-1]['limit'] if feasible else '',
                    best=best['limit'] if best else '',credit=best['credit'] if best else '',
                    pp=best['pp'] if best else '',baseline=records[0][key],
                    per_success=best[key] if best else '',ratio=best[key]/records[0][key] if best else ''))
save(dest,'curves',grid)
save(dest,'optima',bounds)
