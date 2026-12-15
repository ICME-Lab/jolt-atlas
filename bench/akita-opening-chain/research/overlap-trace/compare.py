"""Compare the statements of two fully checked 48-layer replays."""
import json,math,sys
from pathlib import Path
a,b=map(Path,sys.argv[1:])
def get(p,name):
    return json.loads((p/(name+'.json')).read_text())
def equal(name):
    return (a/name).read_bytes()==(b/name).read_bytes()
for name in ('transcripts.bin','early.bin','prefix.bin','registered.bin','boundaries.bin',
        'counts-0-0.bin','counts-1-23.bin','pin.txt'):
    assert equal(name),name
for k in ('caps','head','rounds','point','anchors'):
    assert get(a,'common')[k]==get(b,'common')[k]
assert get(a,'audit')['statement']==get(b,'audit')['statement']
for k in ('tokens','route_sha256','outputs','compressed_bytes'):
    assert get(a,'trace')[k]==get(b,'trace')[k]
print('identical projections, counts, shared rounds, model statement, routes and outputs')
x,y=get(a,'sealed'),get(b,'sealed')
assert len(x)==len(y)==48
same=0
for l,(m,n) in enumerate(zip(x,y,strict=True)):
    assert l==m['layer']==n['layer']
    assert m['reg']==n['reg'] and m['session']==n['session']
    p,q=[(r/f'trace-{l}.bin').read_bytes() for r in (a,b)]
    assert p[:-m['proof']]==q[:-n['proof']]
    same+=int(p==q)
    assert math.isclose(n['opening_s'],n['request_s']+n['wait_s'],abs_tol=1e-6)
    assert min(n[k] for k in n if k.endswith('_s'))>=0
print('identical trace statements 48, identical complete records',same,'model proof identical',equal('proof.bin'))
for kind,rows in [('next routed',y[:-1:2]),('next dense',y[1:-1:2]),('head',y[-1:]),('all',y)]:
    print(kind,len(rows),{k:round(sum(r[k+'_s'] for r in rows),5) for k in ('request','overlap','wait','opening','extra')})
for p,t in ((a,x),(b,y)):
    done=get(p,'completed')
    trace=get(p,'trace')
    blocks=get(p,'blocks')
    extra=sum(i['extra_s'] for i in t)
    inference=sum(trace[k+'_s'] for k in ('load','attention','feed'))
    print('online',round(done['online_s'],5),'layers',round(inference,5),'lookup and early',
          round(sum(i['total_s'] for i in blocks),5),'extra',round(extra,5),'retries',sum(len(i['responses'])-1 for i in t))
    print('complete replay',round(trace['total_s'],5),'model',round(get(p,'opening')['elapsed_s'],5),
          'scans',len(get(p,'opening')['scans']))
print('online savings',round(get(a,'completed')['online_s']-get(b,'completed')['online_s'],5))
