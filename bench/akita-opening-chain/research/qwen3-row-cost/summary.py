"""Aggregate recorded hot blocks. The first two GPU and first CPU samples are cold."""
from pathlib import Path
import csv,sys,statistics as st
if not __debug__:raise RuntimeError('enable assertions')
out=Path(sys.argv[1])
def read(f):return list(csv.DictReader((out/(f+'.csv')).open()))
def write(f,data):
    with (out/(f+'.csv')).open('w') as h:
        w=csv.DictWriter(h,data[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(data)
def stats(group,key):
    a=[float(r[key]) for r in group]
    return [len(a),min(a),st.median(a),max(a)]
cpu=read('reader-replays')
gpu=read('replays')
refs={(r['arm'],r['case']):r for r in read('verified')}
for r in gpu:assert refs[r['arm'],r['case']]['bytes']==r['packet_B']
table=[];cost=[]
for key,label,n in [('vfresh','vector',14),('basefresh','original',5),('fresh','pair',3)]:
    arms=list(dict.fromkeys(k for k,v in refs))
    for arm in arms:
        r=refs[arm,key]
        times=[a for a in gpu if a['block'].startswith(arm+'-'+label) and int(a['index'])>=2]
        host=[a for a in cpu if a['case']==key and a['arm']==arm and int(a['index'])>=1]
        count,lo,m,hi=stats(times,'wall_ms')
        samples,l,v,h=stats(host,'ms')
        assert count==n and samples==(8 if key=='vfresh' else 4)
        assert len(set(t['packet_B'] for t in times))==1 and int(r['matches'])==1001
        rec=dict(arm=arm,mode=label,packet_B=r['bytes'],prefix_B=r['prefix'],
                 fraction_saved=1-int(r['bytes'])/int(refs[arms[0],key]['bytes']),
                 gpu_samples=count,min_ms=lo,median_ms=m,max_ms=hi,predictions_s=1001000/m,
                 reserved_B=max(int(t['reserved_B']) for t in times),
                 reader_samples=samples,reader_min_ms=l,reader_median_ms=v,reader_max_ms=h)
        table.append(rec)
        if label=='vector':
            for side,items,first in [('gpu',times,'upload'),('reader',host,'row_advice')]:
                fields=list(items[0])
                for field in fields[fields.index(first):]:
                    if not items[0][field]:continue
                    _,a,b,c=stats(items,field)
                    cost.append(dict(arm=arm,side=side,phase=field,minimum=a,median=b,maximum=c))
        print(label,arm,r['bytes'],round(m,3),round(1001000/m,1),round(v,1))
write('summary',table)
write('phases',cost)
s=read('setup')
print('weights GB/s',stats(s,'read_GB_s'),'load s',stats(s,'load_s'))
