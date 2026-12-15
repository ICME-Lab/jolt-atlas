"""Check returned release and resource samples. Never add overlapping clocks."""
import csv,json,sys
from pathlib import Path
from statistics import median

def save(name,rows):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def data(name):
    return json.loads((run/(name+'.json')).read_text())
def lines(name,tag):
    return [l.split() for l in (run/(name+'.log')).read_text().splitlines() if l.startswith(tag+' ')]
def rates(m,n):
    return round(m*1e9/n,6)

run,out=map(Path,sys.argv[1:])
out.mkdir(exist_ok=True,parents=True)
n=data('machine')['pairs']
assert n>=2 and 'H100 80GB HBM3' in data('machine')['device']
phases=[]
samples=[]
report=[]
for name in ['native','separate','musl-1x4','gnu-1x4','gnu-1x12','gnu-2x6','gnu-4x4']:
    result=data(name)
    assert result['exit']==0 and result['samples']
    release=data(name+'-releases')
    ends=release['release_ns']
    assert len(ends)==n and result['elapsed_ns']>=ends[-1]
    spans=[y-x for x,y in zip(ends,ends[1:])]
    assert all(v>0 for v in spans) and spans==release['spans_ns']
    for i,t in enumerate(ends):
        samples.append(dict(method=name,pair=i+1,from_launch_ns=t,interval_ns=spans[i-1] if i else ''))
    latency=workers=threads=active=''
    if name=='native':
        views=data('native-checked')
        assert [(v['batch'],v['case'],v['y']) for v in views]==[(i,c,b) for i in range(n) for c,b in [('roomy',284),('new',210)]]
        sizes=[v['bytes'] for v in views]
    elif name=='separate':
        trace=lines(name,'proof')
        assert len(trace)==len(lines(name+'-verify','accepted'))==2*n and data(name+'-verify')['exit']==0
        sizes=[sum(map(int,t[4:8]))+24 for t in trace]
        workers,threads=1,4
        times=lines(name,'ns')
        assert len(times)==len(trace)
        for j in range(0,len(trace),2):
            a,b=[list(map(int,x[1:])) for x in times[j:j+2]]
            phases.append(dict(method=name,pair=j//2+1,worker=0,commit_ns=a[0]+b[0],reduction_ns=a[1]+b[1],opening_ns=a[2]+b[2],
                pair_ns=int(trace[j][13])+int(trace[j+1][13]),order_wait_ns=0))
    else:
        check=data(name+'-checks')
        assert check['identical_views']==2*n and check['standalone_replays']==2 and data(name+'-verify')['exit']==0
        workers,threads=check['workers'],check['rayon']
        sizes=check['delivered_B']*n
        rows=lines(name,'pair')
        records=data(name+'-parts')
        assert len(rows)==len(records)==n
        for j,(t,r) in enumerate(zip(rows,records)):
            assert r['pair']==int(t[1])==j and r['pair_ns']==int(t[13])
            assert sum(map(int,t[7:13]))+int(t[16])==int(t[13])
            assert int(t[17])>int(rows[j-1][17]) if j else True
            phases.append(dict(method=name,**{**r,'pair':j+1}))
        active=int(rows[-1][17])-int(rows[0][17])+int(rows[0][13])
        active=rates(n*128,active)
        latency=median(r['pair_ns'] for r in records)
    assert len(sizes)==2*n
    report.append(dict(method=name,workers=workers,rayon_each=threads,pairs=n,
        first_ns=ends[0],after_first_ns=sum(spans),median_interval_ns=median(spans),to_last_ns=ends[-1],
        process_ns=result['elapsed_ns'],positions_s=rates(128*(n-1),sum(spans)),
        predictions_s=rates(98*(n-1),sum(spans)),whole_process_positions_s=rates(n*128,result['elapsed_ns']),
        paired_active_positions_s=active,median_pair_latency_ns=latency,
        gpu_idle_B=result['gpu_idle_B'],gpu_peak_B=result['gpu_peak_B'],host_peak_rss_B=result['host_peak_rss_B'],
        min_delivered_B=min(sizes),max_delivered_B=max(sizes)))
save('summary',report)
save('releases',samples)
save('phases',phases)
for v in report:
    print(v['method'],v['positions_s'],v['whole_process_positions_s'],v['gpu_peak_B'],v['host_peak_rss_B'])
