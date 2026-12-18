"""I0650 and I0651. Aligned comparisons across separately replayed histories."""
import csv,lzma,itertools
import numpy as np
from single import out,save
rows=[]
for tag,files in [('4',{'':['single'],'full':['g26'],'row':['row'],'head':['head']}),
                  ('08',{'':['single'],'delta':['pow5','int5','int9'],
                         'drive':['common','held','key','g16','g2','word','q896']})]:
    arms={}
    for stem,names in files.items():
        with lzma.open(out/(stem+'positions'+tag+'.csv.xz'),'rt') as f: q=list(csv.DictReader(f))
        key=[tuple(r[t] for t in ('history','position','target','margin','ref_choice','ref_nll')) for r in q]
        if not stem:
            pairs=key
            target=np.array([int(r['target']) for r in q])
            ref=np.array([int(r['ref_choice']) for r in q])
            assert len(set(x[0] for x in key))==8
            for i in range(8):
                part=key[1023*i:1023*(i+1)]
                assert len(set(x[0] for x in part))==1
                assert [int(x[1]) for x in part]==list(range(1,1024))
        assert pairs==key and len(q)==8184
        for name in names:
            arms[name]={t:np.array([float(r[name+'_'+t]) for r in q]) for t in ('KL','nll','choice')}
        with (out/(stem+'quality'+tag+'.csv')).open() as f:
            for r in csv.DictReader(f):
                if r['arm'] not in names or r['history']!='all':continue
                a=arms[r['arm']]
                assert int(r['hits'])==(a['choice']==target).sum() and int(r['changed'])==(a['choice']!=ref).sum()
                assert all(abs(a[t].mean()-float(r[t]))<1e-11 for t in ['KL','nll'])
    rng=np.random.default_rng(346611)
    ix=rng.integers(0,8,size=(20000,8))
    for u,v in itertools.combinations(arms,2):
        a,b=arms[u],arms[v]
        x,y=a['choice'],b['choice']
        row=dict(tag=tag,first=u,second=v,disagree=(x!=y).sum(),joint=((x!=ref)&(y!=ref)).sum(),
            same_miss=((x==y)&(x!=ref)).sum(),gain=((x!=target)&(y==target)).sum(),loss=((x==target)&(y!=target)).sum())
        for t in ['KL','nll','accuracy']:
            delta=(y==target)*1.-(x==target) if t=='accuracy' else b[t]-a[t]
            d=delta.reshape(8,1023).mean(axis=1)
            low,high=np.quantile(d[ix].mean(axis=1),[0.025,0.975])
            row[t]=d.mean();row[t+'_low']=low;row[t+'_high']=high;row[t+'_down']=(d<0).sum()
        rows.append(row)
save('paired-paths',rows)
