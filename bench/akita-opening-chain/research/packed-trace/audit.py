"""Recompute 24-recipient costs from the recorded geometries."""
from pathlib import Path
import sys,csv,itertools
if not __debug__:raise RuntimeError('assertions required')
p=Path(sys.argv[1])
def read(name):
    return [{k:int(v) if v.isdigit() else v for k,v in item.items()} for item in csv.DictReader((p/(name+'.csv')).open())]
rows=read('catalog')
refused=read('declined')
seen=set()
def key(x):
    return tuple(x[k] for k in ('slots','routed','width','bits'))
for x in rows+refused:
    sz,r,b,k=key(x)
    assert key(x) not in seen
    seen.add(key(x))
    words=[27]*6+[16]+[41]*5+[23]*16+[16]*16+[41]*5+[12]*15+[13]*16+([19]+[12]*5)*r
    planes=sum(1+(t-1)//b for t in words)
    assert planes==x['planes'] and x['queries']==planes+7*r
    assert planes*sz+x['padded']==x['polys']<<k and 0<=x['padded']<1<<k
for x in rows:
    sz,r,b,k=key(x)
    w,d,sub,pos,blocks,digits,basis,rank,c1,c2=map(int,x['geometry'].split('/'))
    assert w==x['polys'] and d*pos*blocks==1<<(20+k)
    assert w*d*pos*blocks*2==x['source_B']
    assert x['digits24']*sz==24*digits*(x['source_B']//2)
    assert x['partials']==w*blocks*sub and x['partial_B']==16*x['partials']
    assert x['image_B']==8*w*blocks*rank*d and x['response_B']==4*pos*d*digits
    assert x['first24']*sz==24*x['first'] and x['recursive24']*sz==24*x['recursive']
    assert x['recipient_B']==x['commitment_B']+x['payload_B']+x['local_B']
expected={(s,r,b,k) for s in [1,24] for r in range(2) for b in range(8,17) for k in range(8 if s==1 else 11)}
assert seen==expected
print('planned',len(rows),'declined',len(refused),'total',len(seen))
for sz,r in itertools.product((1,24),(0,1)):
    group=[x for x in rows if x['slots']==sz and x['routed']==r]
    for metric in ('digits24','first24','recipient_B','source_B','responses'):
        v=min(group,key=lambda x:(x[metric],x['digits24'],x['first24'],x['recipient_B']))
        print('slots',sz,'routed',r,metric,v[metric],'width',v['width'],'bits',v['bits'],'polys',v['polys'])
used=next(x for x in rows if key(x)==(24,1,16,4))
assert used['geometry']=='194/1024/128/4096/4/1/16/2/31/0'
print('live',used['geometry'],'entries',used['digits'],'source_B',used['source_B'],'recipient_B',used['recipient_B'])
