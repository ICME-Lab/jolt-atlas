"""Author comparison. The unmodified reader checks the byte-identical result."""
from pathlib import Path
import sys

baseline=Path(__file__).resolve().parent.parent/'swiglu-proof'/'trials.py'
op=sys.argv[1]
assert op in ('time','check')
short=Path(sys.argv[7]).resolve()
sys.argv[1]='time'
exec(baseline.read_text().split('def adversarial(')[0])
assert binary!=short and size=='21'
if op=='check':
    panel=[dict(inputs=137,index=0,item='probe')]
else:
    panel=read('answer-proof/fixed.csv')
    fixed=[r for r in read('swiglu-quality/items.csv') if r['mode']=='v16']
    assert len(panel)==len(fixed)==64
records=[]
for i,row in enumerate(panel):
    n=int(row['inputs'])
    pad=1<<(n-1).bit_length()
    k=pad//64
    tile=k*((n+k-1)//k)
    assert i==int(row['index']) and n<=tile<=pad
    if op=='time':
        a=fixed[i]
        assert all(row[k]==a[k] for k in ('index','item')) and n==int(a['t'])
        assert all(sha(data/f'{k}-{i}')==a[k+'_sha256'] for k in ('h','y'))
    stage=pin(i,n)
    for m in modes[::1-2*((i//2)%2)]:
        order=(i+int(m=='activation'))%2
        pair={}
        for engine,path in [('full',binary),('short',short)][::1-2*order]:
            args=command('prove',i,n,m,stage)
            args[0]=str(path)
            proof=run(args,'prove')
            packet=Path('packet').read_bytes()
            side=Path('side').read_bytes()
            if not pair:
                claimed=packet,side
            else:
                assert (packet,side)==claimed
            pair[engine]=proof
        if op=='time':
            assert int(proof['extra'])==int(a['exc21'])
        check=run(command('verify',i,n,m,stage),'verify')
        entry=dict(index=i,item=row['item'],inputs=n,padded=pad,kept=tile,stage=stage,
                   mode=m,short_first=order,packet_sha256=hashlib.sha256(packet).hexdigest(),
                   side_sha256=hashlib.sha256(side).hexdigest(),reader=check['warm'])
        for key in ('full','short'):
            entry.update({key+'_'+k:v for k,v in pair[key].items()})
        if op=='time':
            # Outside both timed processes. Reuse the validated request
            # when comparing algebraically equivalent independent readers.
            Path(f'packet-{m}-{i}').write_bytes(packet)
            Path(f'side-{m}-{i}').write_bytes(side)
        records.append(entry)
        print(i,m,pair['full']['warm'],pair['short']['warm'],flush=True)
    save(op,records)
if op=='check':sys.exit(0)
import numpy as np
rng=np.random.default_rng(3186)
summary=[]
for m in modes:
    group=[r for r in records if r['mode']==m]
    assert [r['index'] for r in group]==list(range(64))
    for label,filt in [('all',lambda r:True),('short_first',lambda r:r['short_first']),
                       ('full_first',lambda r:not r['short_first']),
                       ('all_blocks',lambda r:r['kept']==r['padded']),
                       ('below_75pct',lambda r:4*r['inputs']<=3*r['padded']),
                       ('above_75pct',lambda r:4*r['inputs']>3*r['padded'])]:
        sample=list(filter(filt,group))
        if not sample:continue
        ids=rng.integers(0,len(sample),(30000,len(sample)))
        for metric in ('warm','project','tree','wall','rss','after_prepare'):
            def measure(e):
                return np.array([float(r[e+'_'+metric]) if metric!='after_prepare' else
                    float(r[e+'_warm'])-float(r[e+'_prepare']) for r in sample])
            a,b=measure('full'),measure('short')
            lo,hi=np.percentile(b[ids].sum(1)/a[ids].sum(1),[2.5,97.5])
            summary.append(dict(mode=m,sample=label,metric=metric,n=len(a),full=a.mean(),
                short=b.mean(),ratio=b.sum()/a.sum(),lo=lo,hi=hi,short_smaller=int(sum(b<a))))
save('effects',summary)
