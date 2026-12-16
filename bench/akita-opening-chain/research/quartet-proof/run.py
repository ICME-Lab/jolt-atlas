"""Run in scratch. See README for regenerated data and the two binaries."""
import itertools
from pathlib import Path
import sys

literal=Path(sys.argv[7]).resolve()
source=Path(__file__).resolve().parents[1]/'swiglu-proof/trials.py'
exec(source.read_text().split('def adversarial(')[0])
assert size=='21' and literal!=binary and not os.getenv('AKITA_QUARTET')
probe=kind=='check'
assert probe or kind=='time'
if probe:
    panel=[dict(index='0',item='probe',inputs='137')]
else:
    panel=read('answer-proof/fixed.csv')
    fixed=[r for r in read('swiglu-quality/items.csv') if r['mode']=='v16']
    assert len(panel)==len(fixed)==64
previous={int(r['index']):r for r in read(f'constant-suffix/{kind}.csv') if r['mode']=='virtual'}
methods=['literal','shared','quartet']
orders=[list(itertools.permutations(methods))[k] for k in (0,3,4,5,1,2)]
records=[]
tamper=[]
for i,row in enumerate(panel):
    n=int(row['inputs'])
    b=10+(n-1).bit_length()
    key=pin(i,n)
    assert int(row['index'])==i and previous[i]['stage']==key
    if not probe:
        assert all(row[k]==fixed[i][k] for k in ('index','item')) and n==int(fixed[i]['t'])
        assert all(sha(data/f'{k}-{i}')==fixed[i][k+'_sha256'] for k in ('h','y'))
    seen={}
    for pos,mode in enumerate(orders[i%6]):
        cut=mode=='quartet'
        if cut:os.environ['AKITA_QUARTET']='1'
        else:os.environ.pop('AKITA_QUARTET',None)
        cmd=command('prove',i,n,'virtual',key)
        if mode=='literal':cmd[0]=str(literal)
        pr=run(cmd,'prove')
        cmd[1]='verify'
        vr=run(cmd,'verify')
        wire=Path('packet').read_bytes()
        proof=hashlib.sha256(wire).hexdigest()
        side=sha(Path('side'))
        assert side==previous[i]['side_sha256']
        assert (proof==previous[i]['packet_sha256'])!=cut
        early,late=[int(pr[k+'_bytes']) for k in ('early','late')]
        start=12+early+late
        r=int(pr['ranges'])
        seen[mode]=wire[:start-4],wire[start:start+r],int(pr['red_bytes'])
        rec=dict(index=i,item=row['item'],inputs=n,order=pos,mode=mode,stage=key,
                 packet_sha256=proof,side_sha256=side,verified=1)
        if probe:
            rec.update({k:v for k,v in pr.items() if k.endswith('bytes') or k in ('side','packet','ranges')})
        else:
            rec.update(pr)
            rec.update({'reader_'+k:v for k,v in vr.items()})
        records.append(rec)
        print(i,mode,pr['packet'],flush=True)
        if probe and cut:
            for j in [*range(16),'old','opening','trailing']:
                buf=bytearray(wire)
                if isinstance(j,int):buf[start+r+16*(b*b-6+j)]^=1
                elif j=='opening':buf[-1]^=1
                elif j=='trailing':buf.append(1)
                else:os.environ.pop('AKITA_QUARTET')
                Path('packet').write_bytes(buf)
                try:
                    bad=subprocess.run(cmd,text=True,capture_output=True)
                    assert bad.returncode==1 and 'panicked' not in bad.stderr,(j,bad.stderr[-300:])
                    err=bad.stderr.strip().splitlines()[-1]
                    tamper.append(dict(change=j,accepted=0,reason=err[:150]))
                    print('rejected',j,err[:95],flush=True)
                finally:
                    os.environ['AKITA_QUARTET']='1'
                    Path('packet').write_bytes(wire)
            run(cmd,'verify')
            save('tamper',tamper)
    a,both,c=[seen[m] for m in methods]
    assert a==both and a[:2]==c[:2] and c[2]-a[2]==84*8*16
    save(kind,records)
if probe:sys.exit(0)
import numpy as np

rng=np.random.default_rng(3187)
summary=[]
for left,right in [('shared','literal'),('quartet','literal'),('quartet','shared')]:
    for subset in ['all','first','last']:
        pairs=[{r['mode']:r for r in records if r['index']==i} for i in range(len(panel))]
        if subset!='all':
            pairs=[p for p in pairs if (p[left]['order']<p[right]['order'])==(subset=='first')]
        idx=rng.integers(0,len(pairs),(30000,len(pairs)))
        for col in ['tree','warm','wall','rss','reader_warm','reader_tree','packet','red_bytes']:
            x,y=[np.array([float(p[m][col]) for p in pairs]) for m in (left,right)]
            lo,hi=np.quantile(x[idx].sum(1)/y[idx].sum(1),[.025,.975])
            summary.append(dict(test=left,control=right,subset=subset,n=len(pairs),metric=col,
                         mean=x.mean(),reference=y.mean(),ratio=x.sum()/y.sum(),
                         lo=lo,hi=hi,smaller=int(sum(x<y))))
save('effects',summary)
