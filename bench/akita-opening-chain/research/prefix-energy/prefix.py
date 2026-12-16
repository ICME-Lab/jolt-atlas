"""I0515. Join the first token and controls to full integer histories."""
import csv, gc, sys
from pathlib import Path
import numpy as np
import mlx.core as mx
experiment=Path(sys.argv[3]).name
assert experiment in ('norm-history','bounded-scale')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/experiment))
import scan as s
old=experiment=='norm-history'
cols=s.fields[11 if old else 10:]
controls=s.read(experiment+'/items.csv')
results=[]
one,prompt,answer=min(s.panel,key=lambda ix:len(ix[1]+ix[2]))
first=prompt[0]
assert all(p[0]==first and p[1]!=first for _,p,_ in s.panel)
def run(family):
    m,fresh=s.build(family) if old else s.build()
    norm=m.norm
    def save(x,name):
        y=norm(x,name)
        if not name.endswith(('.q_norm','.k_norm')):
            trace.append(np.stack([np.array(x[:width]),np.array(y[:width])]))
        return y
    m.norm=save
    for i,rule in enumerate(s.modes):
        refs=[r for r in controls if r['family']==family and r['rule']==rule]
        assert len(refs)==64
        row=dict(family=family,rule=rule,token=first,control=one)
        for kind,seq,width in [('first',[first],1),('repeat',[first]*4,4),
                               ('full',(prompt+answer)[:-1],1),('other',[284,284,76325],2)]:
            trace=[]
            m.prev=np.zeros((len(seq),1024),np.int32)
            m.info=np.zeros(len(s.fields),np.int64)
            m.rule,m.norms,m.verify,m.peaks=i,0,False,[]
            z=m(seq,fresh(),len(seq))
            mx.eval(z)
            peaks=m.counters if family=='r20' else m.peaks
            assert m.norms==57 and len(peaks)==28
            peaks.clear()
            a=np.stack(trace)
            assert a.shape==(57,2,width,1024)
            v=a[:,:,0]
            diffs=(a!=v[:,:,None])
            row[kind+'_unequal']=int(diffs.sum())
            row[kind+'_first_step']=int(np.where(diffs.any((1,2,3)))[0].min(initial=57))
            metrics=dict(zip(s.fields,map(int,m.info),strict=True))
            if kind=='first':
                base=v.copy()
                row['digest']=s.sha(v.copy().astype('<i4'))
                for k in cols:
                    f=metrics[k]
                    values=[int(r[k])-f for r in refs]
                    assert min(values)>=0,(family,rule,k,min(values))
                    row['first_'+k]=f
                    row['suffix_'+k]=sum(values)
            if kind in ('repeat','full'):
                row[kind+'_vs_first']=int((base!=v).sum())
            if kind=='full':
                ref=next(r for r in refs if int(r['item'])==one)
                pred=mx.argmax(s.lp(z[-len(answer):]),axis=1)
                assert s.sha(np.array(pred).astype('<i4'))==ref['pred_sha256']
                assert all(metrics[k]==int(ref[k]) for k in s.fields)
            if kind=='repeat':
                row['repeat_counts']=sum(metrics[k]!=4*row['first_'+k] for k in cols)
            del z
        results.append(row)
        print(family,rule,row['repeat_unequal'],row['full_vs_first'],row['other_unequal'],flush=True)
    m.norm=norm
for family in s.families if old else ['r20']:
    run(family)
    gc.collect()
    mx.clear_cache()
s.write(s.out/(experiment+'.csv'),results)
