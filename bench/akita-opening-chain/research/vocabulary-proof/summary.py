"""Recheck every local receipt and distinguish rotations from panel totals."""
from pathlib import Path
import csv,sys,statistics as s
from collections import defaultdict
out=Path(sys.argv[1])
def read(name):
    with (out/(name+'.csv')).open() as f:return list(csv.DictReader(f))
src={r['item']:r for r in read('sources')}
ref={r['item']:r for r in read('../connected-claim/items')}
assert len(src)==64 and src.keys()==ref.keys()
assert len(read('controls'))==4 and len(read('checks'))==56
digest={}
summary=[]
for name in ['rotation','panel','controls']:
    allrows=read(name)
    assert len(allrows)=={'panel':256,'rotation':144,'controls':4}[name]
    by=defaultdict(list)
    for r in allrows:
        i,m=r['item'],r['mode']
        assert r['targets']==src[i]['targets']
        assert r['mismatch']==ref[i]['policy_mismatch'] and r['first_or_end']==ref[i]['first_or_end']
        assert sum(int(r[k]) for k in r if k.endswith('_bytes'))+28==int(r['wire'])
        assert digest.setdefault((i,m),r['packet_sha256'])==r['packet_sha256']
        by[m,i if name=='rotation' else 'all'].append(r)
    for (mode,item),v in by.items():
        if name=='controls':continue
        if name=='panel':assert len(v)==64 and {r['item'] for r in v}==set(src)
        else:assert len(v)==6 and {int(r['position']) for r in v}==set(range(6))
        assert all(r['commitment_bytes']=='256' and int(r['opening_bytes'])>0 for r in v)
        rec=dict(source=name,item=item,mode=mode,count=len(v),aggregation='sum' if item=='all' else 'median')
        for k in ['targets','mismatch','live','padded','groups','changes','negative','original','wire','prefix_bytes','mask_bytes','reduction_bytes','exact_tail_bytes','opening_bytes']:
            a=[int(r[k]) for r in v]
            if item!='all':assert min(a)==max(a)
            rec[k]=sum(a) if item=='all' else a[0]
        rec['exact_requests']=sum(int(r['mismatch'])==0 for r in v) if item=='all' else int(rec['mismatch']==0)
        for k in [x for x in v[0] if x.startswith(('reader_','author_')) or x=='policy_s']:
            a=[float(r[k]) for r in v]
            if k.endswith('rss'):rec['peak_'+k]=int(max(a))
            else:rec[k]=round(sum(a) if item=='all' else s.median(a),7)
        summary.append(rec)
        if item=='all' or item=='1245':
            print(name,mode,*(rec[k] for k in ('targets','mismatch','wire','live','padded','author_warm','author_product','author_layout','author_sumcheck','author_opening','reader_warm','policy_s','peak_author_rss')))
print('unique packets',len(digest),'total approvals',256+144+4)
with (out/'summary.csv').open('w') as f:
    w=csv.DictWriter(f,summary[0],lineterminator='\n')
    w.writeheader()
    w.writerows(summary)
