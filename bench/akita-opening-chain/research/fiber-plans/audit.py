"""Independent backwards breakpoints, strict feasibility and catalog audit."""
from pathlib import Path
from math import isqrt
from csv import DictReader

assert __debug__
root=Path(__file__).resolve().parents[2]/'results'
def rows(file,d='fiber'):
    with (root/(d+'-plans')/(file+'.csv')).open() as f:
        return [{k:int(v) if v.isdigit() and k!='widths' else v for k,v in r.items()}
                for r in DictReader(f)]

def divup(n,b):
    return -(-n//b)

def cheaper(g,k,budget):
    # States keyed by consumed price, including one mark in the address count.
    # Enumerate block intervals from the largest possible width downward.
    states=[{} for _ in g]
    states[0][0]=1
    for i,(length,_) in enumerate(g):
        low=g[i-1][0]+1 if i else 1
        volume=sum(n*f for n,f in g[i:])
        states[i]=sorted(states[i].items())
        best=k+1
        viable=[]
        for spent,used in states[i]:
            if used>=best or spent+low>budget:
                continue
            best=used
            b=min(length,budget-spent)
            if volume>(k-used)*(budget-spent):
                continue
            if used+sum(divup(n,b)*f for n,f in g[i:])<=k:
                return True
            viable.append((spent,used))
        if not viable:
            continue
        for j in range(i+1,len(g)):
            remaining=sum(n*f for n,f in g[j:])
            w=length
            while w>=low:
                cc=[(n,f,divup(n,w)) for n,f in g[i:j]]
                cost=max(low,max(divup(n,a) for n,_,a in cc))
                count=sum(f*a for n,f,a in cc)
                if count+viable[-1][1]>=k:
                    break
                for spent,used in viable:
                    rest=budget-spent-cost
                    if rest<=g[j-1][0]:
                        break
                    new=used+count
                    if remaining<=rest*(k-new):
                        price=spent+cost
                        if new<states[j].get(price,k+1):
                            states[j][price]=new
                w=cost-1
    return False

def idx(r):
    return tuple(r[k] for k in ('case','width','arity'))
def shape(r):
    return idx(r)+(r['T'],r['slots'])

freq=rows('fibers')
opt={idx(r):r for r in rows('optima')}
assert len(opt)==37
for case,cap in [('clipped',1072693504),('Q10-local',8560336706),('Q10-seen',761179291)]:
    g=[(r['length'],r['outputs']) for r in freq if r['case']==case]
    assert sum(n*f for n,f in g)==cap+1
    assert g==sorted(g) and g[-1][1]==1
    for w in range(8,17):
        for a,K in enumerate([1<<w,isqrt(1<<w)],1):
            row=opt.get((case,w,a))
            if K<=sum(f for _,f in g):
                assert row is None
                continue
            assert row['capacity']==K and row['max_gap']==cap
            widths=list(map(int,row['widths'].split('/')))
            assert len(set(widths))==row['types'] and min(widths)>0
            total=1+sum(divup(n,max(t for t in widths if t<=n))*f for n,f in g)
            assert total==row['used']<=K and sum(widths)==row['ordinary_bins']
            assert not cheaper(g,K,sum(widths)-1)
    print(case,'strict improvements ruled out',flush=True)

shapes={shape(r):r for r in rows('shapes')}
assert len(shapes)==74
for key,s in shapes.items():
    case,w,a,T,slots=key
    H=40 if case=='clipped' else 448
    n=1<<(T-1).bit_length()
    assert s['mirror']==sum(range(n+1))*H==s['addresses']*a
    assert s['real']==sum(range(T+1))*H
    o=opt[idx(s)]
    assert s['capacity']==o['capacity']
    assert s['counts']==o['ordinary_bins']*divup(s['real'].bit_length(),w)
    assert s['early']==slots*(s['counts']+s['addresses'])
    assert s['alphabet']==o['used']**a==s['late_B']//16
    assert s['operand_bits']==(s['alphabet']-1).bit_length()<=w

plans=rows('plans')
assert len(plans)==552
fields='digits partials packed images responses first recursive setup commitment_B payload_B catalog_B geometry'.split()
seen={}
def catalog(r):
    k=r['width'],r['vars'],r['polys']
    v=tuple(r[t] for t in fields)
    assert seen.setdefault(k,v)==v
    return k
past=set(map(catalog,rows('plans','plateau')))
now=set()
for r in plans:
    s=shapes[shape(r)]
    w,l,m=k=catalog(r)
    now.add(k)
    count=m<<l
    assert 0<=r['padded']==count-s['early']<1<<l
    assert r['source_B']==count*divup(w,8)
    assert r['first_recursive']==r['first']+r['recursive']
    assert r['recipient_B']==r['commitment_B']+r['payload_B']+s['late_B']
    M,d,S,p,blocks,digits,*_=map(int,r['geometry'].split('/'))
    assert m==M and d*p*blocks==1<<l and count*digits==r['digits']
assert len(now)==452
winners=rows('minima')
assert len(winners)==len(shapes)==len(set(map(shape,winners)))
for r in winners:
    s=shapes[shape(r)]
    group=[q for q in plans if shape(q)==shape(r)]
    last=(s['early']-1).bit_length()
    assert sorted(q['vars'] for q in group)==list(range(min(20,last),last+1))
    for f in ('digits','first_recursive','recipient_B','source_B'):
        assert min((q[f],q['vars']) for q in group)==(r[f],r[f+'_vars'])
print(len(opt),'optima',len(shapes),'shapes',len(plans),'plans',len(now),'distinct',len(now&past),'common catalogs')
