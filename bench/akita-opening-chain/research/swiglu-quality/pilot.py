"""Independent task quality, with all questions of the earlier development panel."""
import sys
labels=sys.argv[5:]
del sys.argv[5:]
from model import *
import gc
from report import save
sys.path.insert(0,str(folder/'quality-confirm'))
from compare import interval
tasks=g.items()
digest=sha(json.dumps(tasks).encode())
completed={}
for label in ['base','g26']+labels:
    m=fresh=None
    seqs=[]
    common=label in ['base','g26']
    root=work.parent/'unit-reasoning' if common else work
    for start in range(0,len(tasks),g.batch):
        path=root/f'{label}-{start}.json'
        if not path.exists():
            assert not common
            if m is None:
                m,fresh=load([] if label=='defer' else [tags(label)])
                m.select(label)
            sample=g.rollout(label,m,fresh,tasks[start:start+g.batch],start in (0,240))
            tmp=path.with_suffix('.part')
            tmp.write_text(json.dumps([digest,sample]))
            tmp.replace(path)
            print(label,start+len(sample),flush=True)
        key,group=json.loads(path.read_text())
        assert key==digest and len(group)==16
        seqs.extend(group)
    if label=='base':reference=seqs
    rows=g.stats(label,tasks,seqs,reference)
    if common:
        prior=[r for r in uc.read('unit-reasoning/items.csv') if r['mode']==label]
        for old,new in zip(prior,rows,strict=True):
            assert all(str(v)==old[k] for k,v in new.items())
    for row in rows:
        for k in ('prefix','pairs','generated','same'):del row[k]
    completed[label]=rows
    results=[]
    for mode,items in completed.items():
        if mode=='base':continue
        controls=['base'] if mode=='g26' else ['base','g26']
        if mode=='v16':controls+=[a for a in ('defer','s16') if a in completed]
        for control in controls:
            ref=completed[control]
            for metric in ('correct','last','boxed','stop','repeated16'):
                n=len(items)
                delta=np.array([s[metric]-r[metric] for s,r in zip(items,ref,strict=True)])
                w,l=int((delta>0).sum()),int((delta<0).sum())
                lo,hi=interval(n,w,l)
                results.append(dict(mode=mode,control=control,metric=metric,n=n,
                            value=sum(r[metric] for r in items),baseline=sum(r[metric] for r in ref),
                            gains=w,losses=l,delta_pp=100*(w-l)/n,lo_pp=lo,hi_pp=hi))
    print(label,sum(r['correct'] for r in rows),flush=True)
    if not common:
        save(out/'development.csv',[row for group in completed.values() for row in group])
        save(out/'tasks.csv',results)
    del m,fresh
    gc.collect()
    mx.clear_cache()

if {'g26','defer','s16','v16'}<=set(completed):
    # Paired difference of changes in strict hit rates. Each observed
    # tuple maps to a single integer in [-2,2] before resampling.
    from collections import Counter
    values=[]
    for group in zip(*(completed[k] for k in ('v16','s16','defer','g26')),strict=True):
        assert len({r['question_sha256'] for r in group})==1
        a,b,c,d=[int(r['correct']) for r in group]
        values.append((a-b)-(c-d))
    n=len(values)
    freq=Counter(values)
    poly=[1]
    for _ in values:
        updated=[0]*(len(poly)+4)
        for d,mass in freq.items():
            for j,k in enumerate(poly):updated[j+d+2]+=k*mass
        poly=updated
    assert sum(poly)==n**n
    def endpoint(q):
        s=0
        for j,k in enumerate(poly):
            s+=k
            if 40*s>=q*n**n:return 100*(j-2*n)/n
    row=dict(metric='correct',n=n,c_m2=freq[-2],c_m1=freq[-1],c_0=freq[0],
             c_p1=freq[1],c_p2=freq[2],delta_pp=100*sum(values)/n,
             lo_pp=endpoint(1),hi_pp=endpoint(39))
    save(out/'interaction.csv',[row])
    print(row,flush=True)
