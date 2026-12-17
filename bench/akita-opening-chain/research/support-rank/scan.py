"""I0569. Verify two sparse certificates on each O0268 output support."""
from collections import defaultdict
from pathlib import Path
import json,sys,random
here=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError('assertions required')
s=(here.parent/'star-opening/scan.py').read_text()
exec(compile(s[:s.index('def score(')],'stars.py','exec'))
star_records={(int(q['item']),int(q['scale']),q['arm']):q for q in records('star-opening/items')}
def ends(a,b):return (a,b) if a>=0 else (b,a)
def remove(g,x):
    for y in g.pop(x):
        g[y].remove(x)
        if not g[y]:del g[y]
def witness(g,rng):
    # Removing additional competing vertices only weakens the lower bound.
    g={x:set(n) for x,n in g.items()}
    head=[];tail=[]
    while g:
        d=min(map(len,g.values()))
        x=rng.choice(sorted(x for x,n in g.items() if len(n)==d))
        n=sorted(g[x])
        y=min(n,key=lambda a:(len(g[a]),a)) if d==1 else rng.choice(n)
        (tail if x>=0 else head).append(ends(x,y))
        for z in n:remove(g,z)
    return head+tail[::-1]
def size(fs):return sum(len(a)+len(b) for a,b in fs)
def solve(G,item,scale,live):
    # Encode time t by -1-t and use nonnegative IDs unchanged.
    g=defaultdict(set)
    for t,near in enumerate(G):
        for i in near:
            g[i].add(-1-t);g[-1-t].add(i)
    edge={(i,t) for i in g if i>=0 for t in g[i]}
    orig=set(i for i,t in edge)
    time,ids,matching=cover(G)
    base=star_records[item,scale,'output']
    old=[G,sorted(time),sorted(ids),matching]
    assert sha(json.dumps(old,separators=(',',':')).encode())==base['certificate']
    assert len(edge)==int(base['edges']) and len(matching)==int(base['match'])
    # Keep original members of each merged vertex for expanding the factors.
    members={x:[x] for x in g}
    def term(a,b):
        if next(iter(a))<0:a,b=b,a
        return [{i:v for u,v in d.items() for i in members[u]} for d in (a,b)]
    terms=[];front=[];back=[];merged=0
    while g:
        queue=sorted(x for x in g if len(g[x])==1)
        if queue:
            for x in queue:
                if x not in g:continue
                y=next(iter(g[x]))
                terms.append(term({y:1},{z:1 for z in sorted(g[y])}))
                (back if x>=0 else front).append(ends(x,y))
                remove(g,y)
            continue
        # Twin vertices have the same remaining neighbors.
        changed=False
        for sign in [True,False]:
            seen={}
            for x in sorted(i for i in g if (i>=0)==sign):
                key=tuple(sorted(g[x]))
                if key in seen:
                    members[seen[key]].extend(members[x])
                    remove(g,x);merged+=1;changed=True
                else:seen[key]=x
        if not changed:break
    pivots=len(terms);residual=0
    best=[]
    if g:
        assert min(map(len,g.values()))>=2
        times=sorted(x for x in g if x<0)
        rt,ri,rm=cover([sorted(g[x]) for x in times])
        rt={times[j] for j in rt}
        residual=len(rm)
        # A zero-sum vector on every column outside the other centers.
        opts=[]
        for own,other in [(ri,rt),(rt,ri)]:
            if not own:continue
            cols=defaultdict(dict)
            for y in sorted(g):
                if (y>=0)==(next(iter(own))>=0) or y in other:continue
                assert g[y]<=own
                n=sorted(g[y])
                for j,x in enumerate(n):cols[x][y]=1 if j else 1-len(n)
            p=max(sorted(own),key=lambda a:len(cols[a])-len(members[a])*(len(own)-1))
            part=[term({x:1},{y:1 for y in sorted(g[x])}) for x in sorted(other)]
            part+=[term({x:1,p:-1},cols[x]) for x in sorted(own-{p})]
            assert len(part)==residual-1
            opts.append(part)
        terms.extend(min(opts,key=size))
        rng=random.Random(1000*scale+item)
        best=max((witness(g,rng) for _ in range(40)),key=len)
    tri=front+best+back[::-1]
    # Verify both certificates directly against every original nonzero.
    assert len({x for x,y in tri})==len({y for x,y in tri})==len(tri)
    for a,(i,t) in enumerate(tri):
        assert (i,t) in edge and all((i,u) not in edge for _,u in tri[:a])
    C=defaultdict(int)
    for l,r in terms:
        for i,v in l.items():
            for t,w in r.items():C[i,t]+=v*w
    assert {k for k,v in C.items() if v%P}==edge
    assert all(abs(x)<P for x in C.values())
    lo=len(tri);hi=len(terms);k=len(matching)
    assert lo<=hi<=k
    novel=len(set(live)-orig)
    tied=int(star_records[item,scale,'tied']['match'])
    assert tied==k+1
    cert=[tri,[[sorted(l.items()),sorted(r.items())] for l,r in terms]]
    return dict(item=item,scale=scale,targets=len(G),edges=len(edge),stars=k,pivots=pivots,twins=merged,
        core_match=residual,core_tri=len(best),lower=lo,upper=hi,gap=hi-lo,saved=k-hi,
        star_terms=k+len(edge),factor_terms=size(terms),new_inputs=novel,extra_lower=int(novel>0),
        padded_stars=power(k),padded_lower=power(lo),padded_upper=power(hi),
        tied_stars=power(tied),tied_lower=power(lo+int(novel>0)),tied_upper=power(hi+1),
        certificate=sha(json.dumps(cert,separators=(',',':')).encode()))
# Reconstruct all incidences with the identical pinned data and checks.
replay_code=s[s.index('result=[]'):s.index('        bare=score(')]
exec(compile(replay_code+'        result.append(solve(G,item,scale,live))\n    print(j+1,item,flush=True)\n','graphs.py','exec'))
assert len(result)==128
save('items',result)
summary=[]
for scale in (786432,524288):
    a=[x for x in result if x['scale']==scale]
    q=dict(scale=scale,cases=len(a))
    for k in list(a[0])[2:]:
        if k not in ('certificate','new_inputs'):q[k]=sum(x[k] for x in a)
    q.update(core_cases=sum(x['core_match']>0 for x in a),exact=sum(x['gap']==0 for x in a),
        improves=sum(x['saved']>0 for x in a),fewer_padded=sum(x['padded_upper']<x['padded_stars'] for x in a),
        same_padded_bound=sum(x['padded_lower']==x['padded_upper'] for x in a),
        fewer_tied=sum(x['tied_upper']<x['tied_stars'] for x in a),
        same_tied_bound=sum(x['tied_lower']==x['tied_upper'] for x in a))
    print(q,flush=True)
    summary.append(q)
save('summary',summary)
