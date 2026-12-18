"""Recheck every common prefix, the reference states, sampled rows and shape arithmetic."""
from pathlib import Path
import csv, hashlib, lzma, math, sys
import numpy as np

src, dest, work = map(Path,sys.argv[1:])
base=dest.parent
dest.mkdir(exist_ok=True)
t=1024
a=36*32
bodies=[]
for case in ('history','space'):
    ids=np.fromfile(work/(case+'.ids'),'<u4')
    assert ids.shape==(1032,) and tuple(ids[:2])==(24,1001)
    bodies.append(ids[6:6+t])
body=np.tile(np.concatenate(bodies),8)
expected={}
for line in (base/'run89/audit.log').read_text().splitlines():
    if line.startswith('state history '):
        _,_,layer,key=line.split()
        expected[int(layer)]=key
assert len(expected)==36
audit={}
stats={}
shape={}
independent={}
for line in (src/'long.log').read_text().splitlines():
    parts=line.split()
    if parts[0] in ('prefix','panel','diagnostic','sample'):
        n,m=map(int,parts[1:3])
        v=parts[3:]
        if parts[0]=='prefix':
            audit.setdefault((n,m),{})[int(v[0])]=v[1]
        elif parts[0]=='sample':
            independent.setdefault((n,m),{})[int(v[0])]=float(v[1])
        elif parts[0]=='diagnostic':
            shape[n,m]=dict(length=n,mass=m,guard=int(v[0]),arena=int(v[1]),diagnostic_ms=float(v[2]),
                            attention_ms=float(v[3]),readout_ms=float(v[4]))
        else:
            b,gap,over,prev,unfit,fill,full,zero,slack=map(int,v[:9])
            sites=a*t*((2*b-1)*t+1)//2
            assert 0<=zero<=sites and 0<=slack<=m*a*t
            mean,p95,max_tv,last=map(float,v[9:])
            assert 0<=mean<=max_tv<=1+1e-8 and 0<=p95<=max_tv and last<=max_tv
            row=dict(length=n,mass=m,panel=b,gap_max=gap,gap_over=over,prev_max=prev,prev_over=unfit,
                     fill_max=fill,full=full,sites=sites,both_zero=zero,zero_share=zero/sites,
                     fill=slack/(a*t),mean_tv=mean,p95_tv=p95,max_tv=max_tv,last_tv=last)
            stats[n,m,b]=row

def write(name,rows):
    with (dest/(name+'.csv')).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

tau=64*math.sqrt(128)*(26/16)**2
checks=[]
changed=[]
for m in (4096,32768):
    table=np.array([math.floor(m*math.exp(-g/tau)+0.5) for g in range(131072)]+[m+1])
    all_ids=np.fromfile(src/f'16384-{m}.ids','<i4')
    assert all_ids.shape==(16384,) and np.all((0<=all_ids)&(all_ids<151936))
    for n in [1024,4096,8192,16384]:
        v=shape[n,m]
        assert audit[n,m]==(expected if m==4096 else audit[1024,m])
        assert v['guard']==0, v
        prefix=src/f'{n}-{m}'
        ids=np.fromfile(prefix.with_suffix('.ids'),'<i4')
        assert np.array_equal(all_ids[:n],ids)
        for b in range(1,1+n//t):
            for k,x in stats[n,m,b].items():
                if k!='length':
                    assert stats[16384,m,b][k]==x,(n,m,b,k)
        rows=[stats[n,m,b] for b in range(1,1+n//t)]
        assert sum(r['sites'] for r in rows)==a*n*(n+1)//2
        for k in ['gap_max','prev_max','fill_max','max_tv']:
            v[k]=max(r[k] for r in rows)
        for k in ['gap_over','prev_over','full']:
            v[k]=sum(r[k] for r in rows)
        v.update(mean_tv=sum(r['mean_tv'] for r in rows)/len(rows),last_tv=rows[-1]['last_tv'],
                 zero_share=sum(r['both_zero'] for r in rows)/sum(r['sites'] for r in rows))
        sample=np.fromfile(prefix.with_suffix('.gaps'),'<i4').reshape(a//8,n)
        if n==1024 and m==4096:
            raw=prefix.with_suffix('.rows').read_bytes()
            assert raw==lzma.decompress((base/'run102/exact-0.bin.rows.xz').read_bytes())
            assert np.array_equal(np.frombuffer(raw,'<i4').reshape(a,t)[::8],sample)
            assert np.array_equal(ids[23:1023],body[24:1024])
        assert sample.min()>=0
        s=sample.min(axis=1)
        z=np.exp(-(sample-s[:,None])/tau)
        z/=z.sum(axis=1,keepdims=True)
        w=table[np.minimum(131071,sample)]
        before=table[np.minimum(131071,sample-1)]
        assert (w.sum(axis=1)<=m).all() and (before.sum(axis=1)>m).all()
        w[:,-1]+=m-w.sum(axis=1)
        err=np.abs(w/m-z).sum(axis=1)/2
        ref=np.array([independent[n,m][i] for i in range(0,a,8)])
        assert np.max(np.abs(err-ref))<1e-11
        checks.append(dict(length=n,mass=m,states=len(audit[n,m]),rows=len(ref),max_error=max(abs(err-ref)),
                           ids_sha=hashlib.sha256(ids.tobytes()).hexdigest(),
                           gaps_sha=hashlib.sha256(sample.tobytes()).hexdigest()))
        print(n,m,v['diagnostic_ms'],v['attention_ms'],v['arena'],v['gap_max'],v['prev_max'],v['fill_max'],
              'zero %.4f tv %.6f last %.6f max %.6f'%(v['zero_share'],v['mean_tv'],v['last_tv'],v['max_tv']))
    if m==4096:baseline=all_ids
    else:
        for start in range(0,16384,1024):
            # Compare only next-token sites inside the original response of the supplied body.
            region=slice(start+23,start+1023)
            gold=body[start+24:start+1024]
            old,new=baseline[region],all_ids[region]
            changed.append(dict(panel=start//1024+1,original=['history','space'][start//1024%2],
                                rows=len(gold),different=int((old!=new).sum()),match4096=int((old==gold).sum()),
                                match32768=int((new==gold).sum())))
write('panels',list(stats.values()))
write('summary',list(shape.values()))
write('checks',checks)
write('agreements',changed)
