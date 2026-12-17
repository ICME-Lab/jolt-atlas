"""Count logical transcript requests for verification, without pricing the hash realization."""
from collections import defaultdict
from fractions import Fraction as F
from math import comb
import json
from ledger import bits, dimension, dst, height, native, q, rows, save, schedule

sub = 'native-channel/'
by_dim = defaultdict(list)
for r in rows(sub+'streams'):
    group = by_dim[int(r['variables'])]
    assert len(group) == int(r['stream'])
    first, second = map(int,r['sizes'].split())
    assert first==8 and second>0
    group.append(first+second)
assert set(native)==set(by_dim)==set(range(23,31))
for d, sizes in by_dim.items():
    assert len(sizes)==len(native[d])
    assert all(g>0 for _,_,g in native[d])

shape = {}
for x in json.loads((dst/'paired/cases.json').read_bytes()):
    for k in x['requests']:
        assert shape.setdefault(k,x['shape'])==x['shape']
test = {x['case']:int(x['bytes']) for x in rows('paired/verified')}
packets = {x['case']:x for x in rows('paired/packets')}
body = {(x['case'],int(x['lane']),int(x['opening'])):int(x['body_B'])
        for x in rows('paired/native-frames')}
lanes = {(x['case'],int(x['lane'])):x for x in rows(sub+'moves')}
frames = defaultdict(list)
for x in rows(sub+'duplex'):
    k,i,j,d = x['case'],int(x['lane']),int(x['group']),int(x['variables'])
    assert j==len(frames[k,i])
    assert len(by_dim[d])==int(x['streams'])
    assert sum(by_dim[d])==int(x['squeeze_B'])
    assert int(x['squeezes'])==2*len(by_dim[d])
    if k in packets:
        assert body.pop((k,i,j))==int(x['frame_B'])
    frames[k,i].append(x)
assert not body and lanes.keys()==frames.keys() and len(lanes)==34
assert set(test)==set(packets)|{'basefresh','vfresh'} and len(test)==18

def summary(t,a,lead,vectors):
    b = max(4,height(t))
    spec = schedule(t,a,lead)
    widths = {'linear.rs:97':1024,'joint.rs:36':1<<b,'joint.rs:39':1024} if vectors else {}
    counts = [widths.get(src,n) for _,(_,_,n,src) in spec]
    return (len(spec),sum((n+7)//8 for n in counts if n>6),sum(counts),spec[-1][1][0])

def price(main,bulk,streams,n):
    # Application start, 1024 leaves and lead hash per lane, even for repeated inputs.
    app = main+bulk+n*1026
    return dict(application=app,intervals=streams,joined=app+streams,separate=app+2*streams)

measurements = []
for k,size in test.items():
    t,a,_ = shape[k]
    n = 2 if k in packets else 1
    lead = int(lanes[k,1]['lead'])
    if n==2:
        assert lead==int(packets[k]['lead_B']) and size==int(packets[k]['packet_B'])
    foot = lead + (16 if n==2 else 0)
    sums = defaultdict(int)
    for i in range(1,n+1):
        x = lanes.pop((k,i))
        assert x['vectors']==str(k!='basefresh').lower() and lead==int(x['lead'])
        main,bulk,fields,end = summary(t,a,lead,k!='basefresh')
        assert (main,bulk,fields)==tuple(int(x[v]) for v in ('main','bulk','fields'))
        assert [int(y['variables']) for y in frames[k,i]]==dimension(max(4,height(t)))
        tail = end-lead
        for y in frames[k,i]:
            tail += int(y['frame_B'])+4
            for key in ('streams','turns','squeezes'):
                sums[key] += int(y[key])
        if n==2:
            assert tail==int(packets[k][['first_B','second_B'][i-1]])
        foot += tail
    assert foot==size
    measurements.append(dict(case=k,lanes=n,sources=t,targets=a,**price(n*main,n*bulk,sums['streams'],n),
                             squeezes=sums['squeezes'],permutations=sums['turns']))
assert not lanes
save(sub+'observed',measurements)
for r in measurements:
    if r['case'] in ['basefresh','vfresh','fresh','shape1024']:print(r)
print('totals', {x:sum(r[x] for r in measurements) for x in ('lanes','intervals','squeezes','permutations')})

bounds = []
for x in rows('owner-prices'):
    t,a = int(x['sources']),int(x['targets'])
    v = x['projection']=='independent'
    main,bulk,_,_ = summary(t,a,1,v)
    assert int(x['shake'])==main+bulk
    streams = sum(len(by_dim[d]) for d in dimension(max(4,height(t))))
    for n in ([1,2] if v else [1]):
        bounds.append(dict(sources=t,targets=a,projection=x['projection'],lanes=n,
                           **price(n*main,n*bulk,n*streams,n)))
assert len(bounds)==168
peak = max(bounds,key=lambda r:r['separate'])
assert peak['separate']==531314 and max(r['joined'] for r in bounds)==528880
print('largest',peak)
save(sub+'logical',bounds)

allowances = []
for extra in (2**20,peak['separate'],peak['joined']):
    n = 2**64+extra
    hits = F(100*comb(n,2),q*q)
    unit = F(n*n,q*q)
    for target in (122,121,120,100):
        budget = F(1,2**target)-hits
        whole = budget//unit
        assert 0<=whole*unit<=budget<(whole+1)*unit
        allowances.append(dict(completion=extra,target=target,hit_bits=bits(hits),
            common_bits_required=bits(budget),whole_units=whole,
            with_one_linear_native_term=bits(hits+F(n,2**128))))
assert [x['whole_units'] for x in allowances[:4]]==[13,77,205,268435405]
save(sub+'headroom',allowances)
