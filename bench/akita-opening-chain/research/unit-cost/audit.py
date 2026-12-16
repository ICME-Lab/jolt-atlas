"""Recompute the archived list and slot accounts from the trace summaries."""
import csv
from collections import defaultdict
from pathlib import Path
from math import ceil,log2
data=Path(__file__).resolve().parents[2]/'results'
def read(f):
    with (data/(f+'.csv')).open() as s:return list(csv.DictReader(s))

U=2**17
P=2**20
cat={(int(x['width']),int(x['polys'])):x for x in read('unit-cost/catalog')}
trace=defaultdict(list)
labels={}
for name in ['unit-calibration','grid-transfer']:
    for r in read(name+'/labels'):
        labels[r['mode'],r.get('n','')]=int(r.get('T',r.get('first_zero')))
    for r in read(name+'/trace'):
        v=labels.get((r['mode'],r.get('n','')))
        if v is not None:trace[r['mode'],r['offset']].append((r,v))
by=defaultdict(list)
typed_ties=0
rows=read('unit-cost/request')
for r in rows:
    key=r['mode'],r['offset']
    by[key].append(r)
    a={k:int(v) for k,v in r.items() if v.isdigit()}
    part=trace[key]
    typed=len(part)==224
    N=a['length']
    assert a['pairs']==sum(448*i for i in range(1,N+1))
    B=a['B']
    g=max(int(x['gap']) for x,t in part)
    high=max(t for x,t in part)
    assert g==a['peak'] and high==a['zero']<B
    k=0 if g<B else sum(int(x['ge'+str(B)]) for x,t in part)
    def jumps(b):
        return max(max(0,1+(int(x['gap'])-b)//(b-t)) for x,t in part)
    def body(b):
        c=ceil(log2(max(1,jumps(b))))
        return ceil((a['position_bits']+c)*k/8)
    assert (a['k'],a['J'],a['position_bits'],a['list_body'])==(k,jumps(B),ceil(log2(a['pairs'])),body(B))
    if k==0:assert a['tight']==max(g,high)+1
    elif typed:
        low=max(int(x['low'+str(B)]) for x,t in part)
        b=a['tight']
        assert max(low,high)<b<=B and body(b)==body(B)
        assert b-1<=max(low,high) or body(b-1)>body(B)
        typed_ties+=1
    else:assert not r['tight']
    public=16+body(B)+(96 if typed else 128)
    prices=[]
    for w in (16,8):
        words=448*N*ceil(a['score_bits']/w)
        ep,hp=ceil(words/P),ceil(B/U)
        prices.append((public+P*(ep*w//8+2*hp),public+16*B+words*w//8,w,ep,hp))
    assert tuple(a[x] for x in ('padded','raw','width','ep','hp'))==min(prices)
    p=[cat[a['width'],a['ep']],cat[16,a['hp']]]
    assert a['public']==public
    assert a['recipient']==public+sum(int(z['commitment_B'])+int(z['payload_B']) for z in p)
    assert a['first_recursive']==sum(int(z['first'])+int(z['recursive']) for z in p)
assert len(by)==360
for v in by.values():
    pick,=[x for x in v if x['choice']=='selected']
    F=int(pick['peak'])
    assert sorted(int(x['B']) for x in v if x['choice']=='bucket')==list(range(U,(F//U+2)*U,U))
    assert int(pick['padded'])==min(int(x['padded']) for x in v)
    assert pick|{'choice':'bucket'} in v
for z in read('unit-cost/summary'):
    def match(r):
        return (r['mode'],r['length'],r['choice'])==(z['mode'],z['length'],z['choice'])
    part=[r for r in rows if match(r) and (r['choice']!='bucket' or int(r['B'])==U)]
    assert len(part)==8
    for k in ('public','padded','raw','recipient','first_recursive'):
        assert 8*float(z[k+'_mean'])==sum(int(x[k]) for x in part)
    for k in ('k','list_body'):assert int(z[k])==sum(int(x[k]) for x in part)
print('requests',len(by),'rows',len(rows),'catalog',len(cat),'positive typed ties',typed_ties)
