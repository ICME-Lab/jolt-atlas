"""I0571. Reconstruct the exact graphs on the O0268 data and reuse public rows."""
from pathlib import Path
source=(Path(__file__).resolve().parents[1]/'star-opening/scan.py').read_text()
exec(source[:source.index('def score(')])
cert={(int(r['item']),int(r['scale'])):r for r in records('star-opening/items') if r['arm']=='tied'}
def inspect(item,y,live,scale,G):
    ids=sorted(set(live))
    orig=cert[item,scale]
    t,i,m=cover(G+[ids])
    assert sha(json.dumps([G+[ids],sorted(t),sorted(i),m],separators=(',',':')).encode())==orig['certificate']
    known=set(ids)
    H=[[i for i in g if i not in known] for g in G]
    t,i,m=cover(H)
    x,u,vv=cover(H+[ids])
    assert len(m)+1==len(vv) and x==t|{len(G)} and i==u
    reduced=sum(map(len,H))
    rows=set().union(*map(set,H),known)
    assert len(rows)==int(orig['ids']) and len({i//32 for i in rows})==int(orig['blocks'])
    return dict(item=item,scale=scale,targets=len(G),input_ids=len(ids),exact=sum(map(len,G)),
        local=sum(map(len,G))-reduced,remaining=reduced,covered_targets=sum(not g for g in H),
        original=int(orig['match']),stars=len(vv),before=int(orig['padded_stars']),after=power(len(vv)),
        active_blocks=int(orig['blocks']))
exec(source[source.index('result=[]'):source.index('        bare=score')]+'''
        result.append(inspect(item,y,live,scale,G))
''')
assert len(result)==128
save('known',result)
for s in [786432,524288]:
    a=[r for r in result if r['scale']==s]
    print(s,{k:sum(r[k] for r in a) for k in list(a[0])[2:]},sum(r['after']<r['before'] for r in a))
