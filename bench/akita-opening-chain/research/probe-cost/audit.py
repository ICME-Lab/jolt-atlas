"""Independent audit of the measured paired ratios and probe communication."""
from pathlib import Path
import sys, statistics as st, csv, math
from collections import Counter
src=Path(sys.argv[1])
def read(k):return list(csv.DictReader((src/(k+'.csv')).open()))
def save(k,rows):
    with (src/(k+'.csv')).open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
modes='shared mixed bias cubic'.split()
sums=[]
for task,n in [('check',1),('time',64)]:
    refs={int(r['index']):r for r in read('../constant-suffix/'+task) if r['mode']=='virtual'}
    for r in refs.values():r.update({k[6:]:v for k,v in r.items() if k.startswith('short_')})
    rows=read(task)
    assert len(rows)==4*n and len(refs)==n
    blocks=[]
    for i in range(n):
        raw=rows[4*i:4*i+4]
        p={x['mode']:x for x in raw}
        assert set(p)==set(modes) and [int(x['order']) for x in raw]==[0,1,2,3]
        b=10+(int(refs[i]['inputs'])-1).bit_length()
        for mode,x in p.items():
            assert int(x['index'])==i and int(x['verified'])==1
            assert all(x[k]==refs[i][k] for k in ['item','inputs','stage','side_sha256','side','ranges','early_bytes','late_bytes'])
            assert (x['packet_sha256']==refs[i]['packet_sha256'])==(mode=='shared')
            assert int(x['red_bytes'])-int(refs[i]['red_bytes'])==16*84*b*int(mode=='cubic')
            assert int(x['packet'])==16+sum(int(x[k+'_bytes']) for k in ('early','late','red','opening'))
            if task=='time':
                for prefix,ex in [('',('prepare','early','hist','commit')),('reader_',())]:
                    warm=sum(float(x[prefix+k]) for k in ('project','tree','end','table','linear','opening',*ex))
                    x[prefix+'unattributed']=float(x[prefix+'warm'])-warm
                    assert x[prefix+'unattributed']>=-1e-8
        assert len({x['packet_sha256'] for x in raw})==4
        blocks.append(p)
    print(task,len(rows),'verified',sum(int(p['shared']['inputs']) for p in blocks))
for m in modes:
    assert list(sorted(Counter(p[m]['order'] for p in blocks).values()))==[16]*4
for v in read('../answer-proof/fixed'):
    x=blocks[int(v['index'])]['shared']
    assert all(x[k]==v[k] for k in ['item','inputs'])
assert sum(int(v['response']) for v in read('../answer-proof/fixed'))==17375
neg=read('tamper')
assert Counter(r['mode'] for r in neg)==dict.fromkeys(modes[1:],11)
assert all(int(r['accepted'])==0 and r['reason'] for r in neg)
effects=read('effects')
assert len(effects)==165
for r in effects:
    a,b,k=r['test'],r['control'],r['metric']
    pair=[(float(p[a][k]),float(p[b][k])) for p in blocks if r['subset']=='all' or
          (p[a]['order']<p[b]['order'])==(r['subset']=='first')]
    x,y=map(st.mean,zip(*pair))
    assert int(r['n'])==len(pair) and int(r['smaller'])==sum(a<b for a,b in pair)
    assert all(math.isclose(x0,float(r[k0]),rel_tol=1e-12) for x0,k0 in zip([x,y,x/y],['mean','reference','ratio']))
    assert float(r['lo'])<=float(r['hi'])
for m in modes:
    for k in ['tree','table','warm','wall','rss','reader_warm','reader_wall','reader_rss','reader_tree',
              'packet','side','red_bytes','opening_bytes','prepare','project','hist','linear','opening','reader_end','unattributed','reader_unattributed']:
        v=[float(p[m][k]) for p in blocks]
        sums.append(dict(mode=m,metric=k,mean=st.mean(v),median=st.median(v),sd=st.stdev(v),least=min(v),largest=max(v)))
save('distribution',sums)
print('controls and ratios',len(neg),len(effects),len(sums))
