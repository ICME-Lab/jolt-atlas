"""I0557. Plan the same layer with a nine-bit upper and narrower code groups."""
import math
from pathlib import Path
parent=Path(__file__).resolve().parents[1]/'prime-clock/plan.py'
src=parent.read_text().replace('results/prime-clock','results/raised-clock')
exec(src[:src.index("p=p[:p.index")])
p=p[:p.index('    for n in [16,')]+'''    for n in [17,19] {
        if plan {
            let u=measure::<Signed<9>>(n,"extra",64,vec![])?;
            measure::<Signed<12>>(n+1,"half",64,vec![u.clone()])?;
            measure::<Signed<13>>(n+1,"tight",64,vec![u.clone()])?;
            measure::<Signed<16>>(n+1,"wide",64,vec![u])?;
        } else {
            run::<9>(n,"extra",64,false)?;
            run::<12>(n+1,"half",64,false)?;
            run::<13>(n+1,"tight",64,false)?;
            run::<16>(n+1,"wide",64,false)?;
        }
'''+p[p.index('    }\n    Ok(())\n}\nRS'):]
p=p.replace('{byte,pair,full,six,triple,four,quad}-{16,18,20}.akita',
       'extra-{17,19}.akita {half,tight,wide}-{18,20}.akita')
p=p.replace('audit.rs"', 'audit.rs" | sed "s/=> d,/=> 0,/"')
exec(src[src.index('def read(f)'):src.index('P=2**64')].replace('len(files)==14','len(files)==8'))
P=2**64-59
def check(rec,role,m,D,U,z,gain):
    K=rec['mass']
    c=K*(m+D)+D*(z+1)*rec['cap']
    reach=(z+1)*((1<<(rec['bits']-1))-1)
    return dict(**rec,role=role,radix=z,gain=gain,limit=U,reach=reach,charge=c,
            ok=int(rec['orbit'] and c<P and U<=reach and K**2<8380861))
rows=[]
tags={r['case']+'-'+r['n']:r for r in read('prices')}
for r in read('profiles'):
    tag=r['case']
    name,k=tag.split('-')
    h=int(k)-int(name!='extra')
    u={key:int(x) for key,x in r.items() if key!='case'}
    K,Z,b=u['alpha_l1'],u['z_bound'],u['carrier']
    slots=u['positions']*(u['ambient']//max(1,b))
    assert u['chunks']==1 and u['ambient']*u['positions']*u['blocks']==1<<u['n']
    B=1<<u['source_log']
    D=sum(B**i for i in range(u['digits']))
    assert D==u['recompose'] and Z==D*((1<<(u['fold_log']*u['fold_digits']))-1)
    assert K==2*(u['pm1']+2*u['pm2'])
    top=u['n']==h
    bits=9 if top else dict(half=12,tight=13,wide=16)[name]
    assert D*(B//2)>=2**(bits-1) and D*(B//2-1)>=2**(bits-1)-1
    rec=dict(plan=tag,T=1<<(h-7),group=u['group'],bits=bits,carrier=b,stationary=slots,
        mass=K,cap=Z,orbit=int(b in (64,128) and u['ambient']%b==0 and slots%2==0))
    if top:
        d=(Z+256*K)*K
        c=d*(1+(1<<32))
        rows.append(dict(**rec,role='upper',radix=1<<32,gain='',limit='',reach='',charge=c,
            ok=int(rec['orbit'] and d<(1<<32) and c<P)))
        continue
    gain=8 if bits==12 else 16
    M=65536*511
    A=64*(4096*gain+0.5)
    y=math.ceil(A*M)
    U=math.ceil((A+4096*gain)*M)
    # All wide_joint entries have a=1, r>=1/2, rD>=14800000.
    assert (1<<23)*26213917>14800000**2
    for radix in ([4096] if bits==12 else [3072,4096]):
        rows.append(check(rec,'U',2*U,1<<25,(U+7400000)//14800000,radix,gain))
    rows.append(check(rec,'Y',y,8380861,(y+4190430)//8380861,4096,gain))
assert all(len({r['group'] for r in rows if r['plan']==x})==int(t['groups']) for x,t in tags.items())
write('room',rows)
for x in rows:print(x)
