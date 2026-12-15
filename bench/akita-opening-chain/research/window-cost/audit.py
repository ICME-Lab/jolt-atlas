"""Recompute costs against the archive without the catalog executable."""
from pathlib import Path
from csv import DictReader
from collections import defaultdict
from struct import unpack

p=Path(__file__).resolve().parents[2]/'results'
d=p/'window-cost'
def tab(name):
    with (d/(name+'.csv')).open() as f:
        return [{k:int(v) if v.isdecimal() else v for k,v in r.items()} for r in DictReader(f)]
def ceil(a,b):
    return (a+b-1)//b
def width(n):
    return 0 if n<=1 else (n-1).bit_length()

heads=defaultdict(list)
for r in tab('../plateau-plans/heads'):
    heads[r['case']].append(r)
c={}
for s,z in [('A','0-0'),('B','1-23')]:
    raw=(p/f'causal-maverick/all/h100/att-counts-{z}.bin').read_bytes()
    x=unpack('<131072I',raw)[48224:99407]
    c[s]=[(295296+(j-18456)*32768,n) for j,n in enumerate(x) if n and j>=18456]
    assert sum(x)==20971520
lists=defaultdict(list)
for r in tab('lists'):
    s,B=r['slot'],r['B']
    if s in c:
        gap=295296
        v=sum(k for b,k in c[s] if b>=B)
        J=max((b-gap)//(B-gap) for b,_ in c[s])
    else:
        h=heads[s]
        assert len(h)==448
        gap=63*1048576
        v=sum(y['ge'+str(B>>20)] if y['max_gap']>=B else 0 for y in h)
        J=max(0,max((y['max_gap']-gap)//(B-gap) for y in h))
    assert (v,J)==(r['count'],r['J'])
    assert r['slot_B']==8+ceil((width(r['N'])+width(J))*v,8)
    lists[r['group'],B].extend([r]*r['mult'])
rates={}
for r in tab('ideal'):
    k=r['group'],r['B']
    l=lists[k]
    assert r['list_B']==8+sum(y['slot_B'] for y in l)
    assert r['shifts']==sum(y['count'] for y in l)
    assert (r['slots'],r['N'])==(len(l),sum(y['N'] for y in l))
    limit=7 if l[0]['slot'] in c else 20
    scores=[r['N']*i+128*ceil(r['B'],1<<i) for i in range(limit+1)]
    assert r['ideal_bits']==min(scores) and r['b']==scores.index(min(scores))
    rates[k]=r
assert len(rates)==len(lists)==203
bywidth={(r['group'],r['B'],r['b']):r for r in tab('by-width')}
best={}
size=1<<20
for (g,B),r in rates.items():
    clip=lists[g,B][0]['slot'] in c
    S,T,N=r['slots'],r['T'],r['N']
    h=(2*N)//(S*T*(T+1))
    assert h==(40 if clip else 448)
    n=1<<width(T)
    for b in range(8 if clip else 17):
        H=ceil(B,1<<b)
        options=[]
        for k in [1,2]:
            for a in range(17):
                if (not b)!=(not a) or a*b>8*k:
                    continue
                m=ceil(30 if clip else 55,8*k)*S*h*n
                low=S*ceil(h*(n+1)*n//2,a) if a else 0
                q=(1<<(a*b)) if a else 0
                public=r['list_B']+32*(S+3)+16*q+32*a*(1+(b>1))
                data=public+k*(m+low)+16*H
                pad=public+size*(k*ceil(m+low,size)+2*ceil(H,131072))
                z=(pad,data,public,B,8*k,a)
                options.append(z)
                for goal,ok in [('data',True),('padded',True),('direct',not b),('split',b>0),
                              ('no_list',not r['shifts']),('fixed',B==(819584 if clip else 512*size))]:
                    if ok:
                        score=(data,data,public,B) if goal=='data' else z[:4]
                        idx=g,goal
                        best[idx]=min(best.get(idx,score),score)
        u=bywidth[g,B,b]
        assert tuple(u[v] for v in ('padded_B','data_B','public_B','B','w','a'))==min(options)
choices={(r['group'],r['goal']):r for r in tab('choices')}
assert len(choices)==len(best)==90 and len(bywidth)==2326
for idx,y in choices.items():
    metric='data_B' if idx[1]=='data' else 'padded_B'
    assert best[idx]==tuple(y[v] for v in (metric,'data_B','public_B','B'))
    assert y['high']==ceil(y['B'],1<<y['b'])
    assert y['hp']==ceil(y['high'],131072) and y['ep']==ceil(y['m_words']+y['low_words'],size)
cat={(r['width'],r['polys']):r for r in tab('catalog')}
for (_,m),r in cat.items():
    M,D,S,P,t,a,*_=map(int,r['geometry'].split('/'))
    assert r['vars']==20 and m==M and D*P*t==size and m*size*a==r['digits']
plans=tab('plans')
for r in plans:
    y=choices[r['group'],r['goal']]
    assert all(y[k]==v for k,v in r.items() if k in y)
    both=cat[y['w'],y['ep']],cat[16,y['hp']]
    assert r['digits']==sum(t['digits'] for t in both)
    assert r['first_recursive']==sum(t['first']+t['recursive'] for t in both)
    assert r['recipient_B']==y['public_B']+sum(t['commitment_B']+t['payload_B'] for t in both)
assert len(plans)==len(cat)==22
print(len(rates),'windows',len(bywidth),'split choices',len(choices),'objectives',len(plans),'plans passed')
