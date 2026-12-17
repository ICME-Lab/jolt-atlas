"""Four weighted lookup protocols on the same public FFN."""
import itertools
from pathlib import Path
import sys
src=Path(__file__).resolve().parents[1]
trial=(src/'swiglu-proof/trials.py').read_text()
exec(trial.split('def adversarial(')[0])
old=(src/'quartet-proof/run.py').read_text()
assert size=='21' and not os.getenv('AKITA_QUARTET')
exec(old[old.index('probe=kind'):old.index('methods=')])
methods=['shared','mixed','bias','cubic']
# Every group of four orders balances the four positions.
orders=[[methods[(a+b)%4] for b in (0,*seq)] for seq in itertools.permutations([1,2,3]) for a in range(4)]
records,tamper=[],[]
for i,row in enumerate(panel):
    n=int(row['inputs'])
    b=10+(n-1).bit_length()
    key=pin(i,n)
    assert int(row['index'])==i and previous[i]['stage']==key
    if not probe:
        assert all(row[k]==fixed[i][k] for k in ('index','item')) and n==int(fixed[i]['t'])
        assert all(sha(data/f'{k}-{i}')==fixed[i][k+'_sha256'] for k in ('h','y'))
    seen={}
    for pos,mode in enumerate(orders[i%24]):
        os.environ['PROBE_MODE']=mode
        cmd=command('prove',i,n,'virtual',key)
        pr=run(cmd,'prove')
        cmd[1]='verify'
        vr=run(cmd,'verify')
        wire=Path('packet').read_bytes()
        proof=hashlib.sha256(wire).hexdigest()
        side=sha(Path('side'))
        assert side==previous[i]['side_sha256']
        assert (proof==previous[i]['packet_sha256'])==(mode=='shared')
        start=12+sum(int(pr[k+'_bytes']) for k in ('early','late'))
        r=int(pr['ranges'])
        seen[mode]=wire[:start-4],wire[start:start+r],int(pr['red_bytes'])
        rec=dict(index=i,item=row['item'],inputs=n,order=pos,mode=mode,stage=key,
                 packet_sha256=proof,side_sha256=side,verified=1)
        if not probe:
            rec.update(pr)
            rec.update({'reader_'+k:v for k,v in vr.items()})
        else:
            rec.update({k:v for k,v in pr.items() if k.endswith('bytes') or k in ('side','packet','ranges')})
            if mode!='shared':
                common=(b+1)**2
                last=b*b+(5 if mode=='cubic' else 4)*b+2
                for j in [0,1,2,3,common,common+1,last-2,last-1,'other','opening','trailing']:
                    buf=bytearray(wire)
                    if isinstance(j,int):buf[start+r+16*j]^=1
                    elif j=='opening':buf[-1]^=1
                    elif j=='trailing':buf.append(1)
                    else:os.environ['PROBE_MODE']='bias' if mode=='mixed' else 'mixed'
                    Path('packet').write_bytes(buf)
                    try:
                        bad=subprocess.run(cmd,text=True,capture_output=True)
                        assert bad.returncode==1 and 'panicked' not in bad.stderr,(j,bad.stderr[-300:])
                        err=bad.stderr.strip().splitlines()[-1]
                        tamper.append(dict(mode=mode,change=j,accepted=0,reason=err[:150]))
                    finally:
                        os.environ['PROBE_MODE']=mode
                        Path('packet').write_bytes(wire)
                run(cmd,'verify')
                save('tamper',tamper)
        records.append(rec)
        print(i,mode,pr['packet'],pr['tree'],pr['warm'],flush=True)
    a,q,t,d=[seen[m] for m in methods]
    assert a==q==t and d[:2]==a[:2] and d[2]-a[2]==84*b*16
    save(kind,records)
if probe:sys.exit()
import numpy as np
rng=np.random.default_rng(3649)
paired=[{r['mode']:r for r in records if r['index']==i} for i in range(len(panel))]
summary=[]
for left,right in [('mixed','shared'),('bias','shared'),('cubic','shared'),('cubic','mixed'),('bias','mixed')]:
    for subset in ['all','first','last']:
        pairs=[p for p in paired if subset=='all' or (p[left]['order']<p[right]['order'])==(subset=='first')]
        idx=rng.integers(0,len(pairs),(30000,len(pairs)))
        for col in ['tree','warm','wall','rss','reader_warm','reader_tree','packet','red_bytes','table','reader_rss','reader_wall']:
            x,y=[np.array([float(p[m][col]) for p in pairs]) for m in (left,right)]
            lo,hi=np.quantile(x[idx].sum(1)/y[idx].sum(1),[.025,.975])
            summary.append(dict(test=left,control=right,subset=subset,n=len(pairs),metric=col,
                         mean=x.mean(),reference=y.mean(),ratio=x.sum()/y.sum(),
                         lo=lo,hi=hi,smaller=int(sum(x<y))))
save('effects',summary)
