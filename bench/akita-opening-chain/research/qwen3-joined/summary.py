"""Report the two ordered sweeps without startup or failure-recovery samples."""
import csv,sys,statistics as st
from pathlib import Path
if not __debug__:raise RuntimeError('enable assertions')
def report(folder):
    def load(name):return list(csv.DictReader((folder/(name+'.csv')).open()))
    author,reader,checks,setup=map(load,['replays','reader-replays','verified','setup'])
    results=[]
    for key,n,rn in [('vfresh',14,10),('basefresh',5,6),('fresh',4,6)]:
        for row in checks:
            if row['case']!=key:continue
            a=row['arm']
            d=[v for v in author if v['arm']==a and v['case']==key and int(v['index'])>=2 and (key!='fresh' or int(v['index'])<6)]
            h=[v for v in reader if v['arm']==a and v['case']==key and int(v['index'])]
            assert len(d)==n and len(h)==rn
            assert {x['packet_B'] for x in d}=={row['bytes']}
            assert {row['targets'],row['matches']}=={'1001'} and row['generated']=='True'
            metrics={k:row[k] for k in ('arm','case','bytes','prefix','first_app','first_native')}
            metrics.update(device_n=n,reader_n=rn)
            for label,rows,field in [('device',d,'wall_ms'),('reader',h,'ms')]:
                t=[float(v[field]) for v in rows]
                for op,fn in [('min',min),('median',st.median),('max',max)]:
                    metrics[label+'_'+op+'_ms']=round(fn(t),6)
                if label=='device':metrics['predictions_s']=round(1001000/st.median(t),3)
                for k in list(rows[0])[list(rows[0]).index('upload' if label=='device' else 'row_advice'):]:
                    if rows[0][k]:metrics[label+'_'+k+'_ms']=round(st.median(float(x[k]) for x in rows),6)
            metrics['peak_B']=max(int(x['reserved_B']) for x in d)
            before=[x for x in setup if x['block'] in {y['block'] for y in d}]
            metrics['prepared_B']=max(int(x['prepared_B']) for x in before)
            metrics['fields']=int(before[0]['fields'])
            results.append(metrics)
            print(a,key,row['bytes'],metrics['device_median_ms'],metrics['predictions_s'],metrics['reader_median_ms'],metrics['peak_B'])
    with (folder/'summary.csv').open('w') as f:
        w=csv.DictWriter(f,dict.fromkeys(k for row in results for k in row),lineterminator='\n')
        w.writeheader()
        w.writerows(results)
for p in sys.argv[1:]:report(Path(p))
