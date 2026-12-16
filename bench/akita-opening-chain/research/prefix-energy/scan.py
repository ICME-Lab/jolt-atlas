"""I0515. Locate energy and interval exceptions along the original timelines."""
from pathlib import Path
import numpy as np
import csv, math, struct, sys
base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/'research/attention'))
from measure import tensor
out=base/'results/prefix-energy'
root=Path(sys.argv[1])
def read(name):return list(csv.DictReader((out.parent/name).open()))
def save(name,rows):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
old={(r['case'],int(r['step'])):r for r in read('low-energy/steps.csv')}
guard={r['case']:r for r in read('energy-guard/costs.csv')}
prior={(r['case'],r['mode']):r for r in read('bounded-scale/fixed-summary.csv')}
rows=[]
positions=[]
B=65536
for case,control in guard.items():
    here=root/case if case.startswith('p') else root/'pnext'/case
    p,r=struct.unpack_from('<II',(here/'request').read_bytes())
    t=p+r-1
    ids=np.fromfile(here/'request',dtype='<u4',offset=8,count=t)
    run=int(np.flatnonzero(ids!=ids[0]).min(initial=t))
    assert 0<run<t
    data=np.memmap(here/'hints',mode='r',dtype='<i2')
    x=data[:t*1024].astype(np.int64).reshape(t,1024)
    data=data[t*1024:]
    energy=[]
    maxima=[]
    high=[]
    mass=[]
    for i in range(57):
        assert (x[:run]==x[0]).all()
        e=(x*x).sum(1)
        h=abs((x+B//2)//B)
        assert int(e.max())==int(old[case,i]['energy'])
        assert int(np.count_nonzero(h))==int(old[case,i]['nonzero'])
        energy.append(e)
        maxima.append(abs(x).max(1))
        high.append(h.max(1))
        mass.append((h>0).sum(1))
        if i<56:
            for _ in range(5 if i%2==0 else 1):w,data,_=tensor(data,t*1024)
            x=x+w
    E,M,H,A=map(np.array,(energy,maxima,high,mass))
    G=np.vectorize(math.isqrt,otypes=[np.int64])(E)
    edge=G.copy()
    edge[1:]+=G[:-1]
    edge[0]=0
    def over(q,a,c):return E>((48*q*c)**2//(a*a))
    tests=dict(dense=over(65437,20495,40960),naf=over(65437,5,2),
        B_dense=over(B,20495,40960),B_naf=over(B,5,2),guard=edge>=2**23)
    assert tests['guard'].sum()==int(control['over'])
    for mode in ('dense','naf'):
        assert tests['B_'+mode].sum()==int(prior[case,mode]['high_q'])
    for j in np.flatnonzero(np.logical_or.reduce(list(tests.values())).any(0)):
        positions.append(dict(case=case,token=ids[0],run=run,position=j,energy=E[:,j].max(),
            peak=M[:,j].max(),hx=H[:,j].max(),**{k:v[:,j].sum() for k,v in tests.items()}))
    for part,sl in [('initial_run',slice(run)),('after_run',slice(run,None)),('first',slice(1)),('second_third',slice(1,3)),('rest',slice(3,None)),('suffix',slice(1,None)),('all',slice(None))]:
        rows.append(dict(case=case,part=part,rows=E[:,sl].size,energy=E[:,sl].max(),
             peak=M[:,sl].max(),hx=H[:,sl].max(),high=A[:,sl].sum(),edge=edge[:,sl].max(),
             **{k:v[:,sl].sum() for k,v in tests.items()}))
    print(case,positions[-1]['position'],flush=True)
for part in dict.fromkeys(r['part'] for r in rows):
    group=[r for r in rows if r['part']==part]
    a=dict(case='all',part=part)
    for k in list(group[0])[2:]:
        a[k]=(max if k in ('energy','peak','hx','edge') else sum)(r[k] for r in group)
    rows.append(a)
save('fixed',rows)
save('marked',positions)
