"""I0430. Endpoint energy and omitted history at a fixed divisor budget."""
from math import log, expm1, sqrt, ceil
from pathlib import Path
import csv
import numpy as np

data=Path(__file__).resolve().parents[2]/'results'
out=data/'retention-energy'
def read(f):
    with (data/(f+'.csv')).open() as s:return list(csv.DictReader(s))
def write(f,rows):
    with (out/(f+'.csv')).open('w',newline='') as s:
        w=csv.DictWriter(s,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

F=2**32
Ws=range(5,13)
phase=(np.arange(65536)+.5)/65536
tables={w:np.floor(2**(17-w)*np.exp2(phase)+.5).astype(np.int64) for w in Ws}
def energy(d,count):
    # Sum from age zero to count-1 in squared units.
    a=-2*log(2)*d
    return expm1(a*count)/expm1(a)

def trial(inc,d,N):
    u=inc/F
    n,r=divmod(N*inc,F)
    m0=inc//F
    ref,tick=energy(d,N),energy(u,N)
    limit=min(N,ceil(38/min(u,d)))
    rt=ref if limit==N else energy(d,limit)
    theta=energy(d,N-limit)*2**(-2*d*limit)
    phi=energy(u,N-limit)*2**(-2*u*limit)
    assert abs(ref-rt-theta)<ref*1e-12
    endpoint={w:int(table[r>>16]) for w,table in tables.items()}
    dif=np.zeros(8)
    truncated=np.zeros(8)
    norm=np.zeros(8)
    direct=np.zeros(8)
    check=0.
    for start in range(0,limit,65536):
        age=np.arange(start,min(limit,start+65536),dtype=np.int64)
        jump,rem=np.divmod(r-age*inc,F)
        target=np.exp2(-d*age)
        check+=float(np.sum(target**2))
        for j,w in enumerate(Ws):
            z=np.ldexp(tables[w][rem>>16]/endpoint[w],jump)
            assert np.all((z>=0)&(z<=1))
            live=(-jump<=w)
            e=(z-target)**2
            dif[j]+=np.sum(e)
            truncated[j]+=np.sum(np.where(live,e,target**2))
            norm[j]+=np.sum(z**2)
            direct[j]+=np.sum(target**2,where=~live)
    assert abs(check-rt)<rt*1e-12
    for j,w in enumerate(Ws):
        H=2**(17-w)
        p=2**w
        assert p*H==2**17 and H<=endpoint[w]<=2*H
        ratio=(2*H+1)/(2*H-1)*2**(1/65536)
        omitted=n-m0>w
        G=ratio*sqrt(tick/ref)
        charge=(3*G*H/(endpoint[w]*(p-4))) if omitted else 0.
        # Beyond limit every write is expired. Bound the full squared
        # difference tail by twice the sum of the two squared tails.
        tail=2*(theta+ratio**2*phi)
        assert limit==N or (limit*inc-r)>w*F
        assert tail/ref<1e-21 and norm[j]<=ratio**2*tick*(1+1.e-12)
        full=sqrt((dif[j]+tail)/ref)
        clipped=sqrt((truncated[j]+theta)/ref)
        yield dict(N=N,W=w,H=H,inc=inc,true=d,first=m0,end=n,s=endpoint[w],
                   expired=int(omitted),baseline=sqrt(ref/3),tail=tail/ref,
                   G=G,full=full,expiration=charge,total=full+charge,
                   lost=sqrt((direct[j]+theta)/ref),truncated=clipped)

def main():
    heads=read('compact-clock/bias')
    ref=[r for r in read('fine-clock/bias') if r['p']=='59']
    rows=[]
    for i,(r,v) in enumerate(zip(heads,ref,strict=True)):
        key={k:r[k] for k in ('model','layer','head')}
        assert all(v[k]==z for k,z in key.items())
        for N in (4096,1048576):
            rows.extend(key|z for z in trial(int(r['inc']),float(v['true']),N))
        if i%256==255:print(i+1)
    assert len(rows)==1728*16
    write('heads',rows)
    summary=[]
    for model in sorted(set(x['model'] for x in rows)):
        for N in (4096,1048576):
            group=[x for x in rows if x['model']==model and x['N']==N]
            a=np.array([x['total'] for x in group]).reshape(-1,len(Ws))
            b=np.array([x['truncated'] for x in group]).reshape(-1,len(Ws))
            for j,w in enumerate(Ws):
                v=[x for x in group if x['W']==w]
                assert [x['total'] for x in v]==list(a[:,j])
                z=dict(model=model,N=N,W=w,H=v[0]['H'],heads=len(v),
                       expired=sum(x['expired'] for x in v),
                       min_total=sum(map(int,a[:,j]==a.min(1))),
                       min_truncated=sum(map(int,b[:,j]==b.min(1))))
                for name in ('full','expiration','total','truncated','lost'):
                    u=np.array([x[name] for x in v])
                    z[name+'_mean']=u.mean()
                    z[name+'_q95']=np.percentile(u,95)
                    z[name+'_max']=u.max()
                summary.append(z)
            print(model,N,*[min((z[k],z['W']) for z in summary[-8:])
                    for k in ['full_mean','total_mean','total_max','truncated_mean']])
    write('summary',summary)

if __name__=='__main__':main()
