"""I0633. Reconcile every centered list and compare direction and history selection."""
import csv,lzma
from decoder_data import read,save,out
if not __debug__:raise RuntimeError('enable checks')
rows=[]
for tag in ['4','08']:
    quality={r['arm']:r for r in read('tie'+tag+'-metrics') if r['history']=='all'}
    for b in (10,11,12):
        name='price'+tag+'-q'+str(b)
        info=quality['both'+str(b)]
        panels={}
        with lzma.open(out/(name+'.csv.xz'),'rt') as f:
            for r in csv.DictReader(f):
                key=(r.pop('history'),int(r.pop('t')),int(r.pop('k')))
                arm=r.pop('arm')
                d={k:int(x) for k,x in r.items()}
                m=panels.setdefault(key,{})
                assert arm not in m
                m[arm]=d
                assert d['bytes']==5*(d['high']+key[2])+13*d['outsiders']
        assert len(panels)==2*8184
        check={(r['subset'],int(r['k']),r['arm']):r for r in read(name)}
        names=sorted(set(s for s,t,k in panels))
        assert len(names)==8
        for k in (1,20):
            choices=[];caps=[0,0];maximum=[0,0]
            for s in names:
                group=[panels[s,i,k] for i in range(1023)]
                for arm in ('original','center','absolute','relaxed'):
                    for a,f in [('positive','high'),('outsiders','outsiders'),('list_B','bytes')]:
                        assert int(check[s,k,arm][a])==sum(r[arm][f] for r in group)
                pair=[]
                for pos,arm in enumerate(('original','absolute')):
                    edges=sum(r[arm]['outsiders']+k for r in group)
                    caps[pos]+=edges<=2**18
                    maximum[pos]=max(maximum[pos],edges)
                    pair.append(sum(4+r[arm]['bytes'] for r in group))
                choices.append(pair)
            whole=[m for (s,t,j),m in panels.items() if k==j]
            assert len(whole)==8184
            for m in whole:
                a=m['absolute']
                K,c=a['l1'],a['c']
                assert 0<=c<4 and (K+c)%2==0
                assert all(a[q]==m[v][q] for q in ('step','e','m','l1','c') for v in ('center','relaxed'))
                L=2*a['ceiling']+(K+c)//2
                assert abs(L)<=24000000 and L<=2*a['upper']+(K+c)//2
                assert m['relaxed']['bytes']<=min(m[v]['bytes'] for v in ('center','absolute'))
            total=lambda v:sum(x[v] for x in choices)
            assert total(0)==int(check['all',k,'original']['total_B'])
            assert total(1)==int(check['all',k,'absolute']['list_B'])+4*len(whole)
            selected=sum(min(x) for x in choices)+1
            mixed=sum(min(m['original']['bytes'],m['absolute']['bytes'])+4 for m in whole)+1023
            rows.append(dict(model=info['model'],b=b,k=k,n=len(whole),changed=info['changed'],KL=info['KL'],
                original_B=total(0),center_B=check['all',k,'center']['total_B'],absolute_B=check['all',k,'absolute']['total_B'],
                directed_B=total(1),relaxed_B=check['all',k,'relaxed']['total_B'],history_B=selected,position_B=mixed,
                wins=sum(m['absolute']['bytes']<m['original']['bytes'] for m in whole),
                ties=sum(m['absolute']['bytes']==m['original']['bytes'] for m in whole),
                fit1=caps[0],fit2=caps[1],worst1=maximum[0],worst2=maximum[1]))
save('direction-price',rows)
