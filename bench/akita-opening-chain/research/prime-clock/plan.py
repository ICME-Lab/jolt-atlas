"""I0554. Recurrent layer shapes with direct coefficient roots."""
import csv,hashlib,itertools,math,subprocess,sys
from collections import Counter
from pathlib import Path
here=Path(__file__).resolve().parent
out=here.parents[1]/'results/prime-clock'
work=Path(sys.argv[2]).resolve()
work.mkdir(exist_ok=True,parents=True)
out.mkdir(exist_ok=True,parents=True)
p=(here/'../weak-pairs/plan.sh').read_text().replace('here=$(cd "$(dirname "$0")" && pwd)',f'here="{here}"')
p=p.replace('results/weak-pairs','results/prime-clock').replace('pair-layout','clock-layout')
p=p[:p.index('    for n in [16,')]+'''    for n in [17,19] {
        if plan {
            let up=measure::<Signed<8>>(n,"upper",64,vec![])?;
            measure::<Signed<16>>(n,"plain",64,vec![])?;
            measure::<Signed<16>>(n,"flat",128,vec![])?;
            measure::<Signed<16>>(n+1,"tall",64,vec![])?;
            measure::<Signed<16>>(n,"one",192,vec![])?;
            measure::<Signed<16>>(n,"joined",128,vec![up])?;
            measure::<Signed<16>>(n+1,"raised",64,vec![up])?;
        } else {
            run::<8>(n,"upper",64,false)?;
            for label in ["plain","flat","one","joined"] {
                run::<16>(n,label,64,false)?;
            }
            for label in ["tall","raised"] {
                run::<16>(n+1,label,64,false)?;
            }
        }
'''+p[p.index('    }\n    Ok(())\n}\nRS'):]
p=p.replace('{byte,pair,full,six,triple,four,quad}-{16,18,20}', '{upper,plain,flat,one,joined}-{17,19}.akita {tall,raised}-{18,20}')
# An EvaluationTrace profile would have carrier zero in this audit.
p=p.replace('audit.rs"', 'audit.rs" | sed "s/=> d,/=> 0,/"')
def read(f):
    return list(csv.DictReader((out/(f+'.csv')).open()))
def write(f,data):
    with (out/(f+'.csv')).open('w') as stream:
        w=csv.DictWriter(stream,data[0],lineterminator='\n')
        w.writeheader()
        w.writerows(data)
if not (work/'finished').exists():
    # A rerun of the planner always starts in an empty catalog directory.
    assert not list(work.glob('*.akita'))
    (work/'layout.sh').write_text(p)
    subprocess.run(['bash',work/'layout.sh',sys.argv[1],work],check=True)
    (work/'finished').write_text(hashlib.sha256(p.encode()).hexdigest())
assert (work/'finished').read_text()==hashlib.sha256(p.encode()).hexdigest()
files={f:h for h,f in (r.split() for r in (out/'roots.sha256').read_text().splitlines())}
assert len(files)==14
for f,h in files.items():assert hashlib.sha256((work/f).read_bytes()).hexdigest()==h
P=2**64-59
T=128*6400000*2**25+2**24
tags={r['case']+'-'+r['n']:r for r in read('prices')}
assert set(tags)=={Path(f).stem for f in files}
checks=[]
for r in read('profiles'):
    tag=r['case']
    name,h=tag.split('-')
    h=int(h)
    t=h-int(name in ['raised','tall'])
    u={k:int(v) for k,v in r.items() if k!='case'}
    a,b,w=u['n'],u['carrier'],u['width']
    H=u['ambient']//max(b,1)
    K=u['alpha_l1']
    G=u['z_bound']
    slots=u['positions']*H
    roles=['upper'] if name=='upper' or (name in ['joined','raised'] and w==64 and a==t) else ['code']
    if name=='one':roles+=['upper']
    if name=='plain':roles=['plain']
    assert u['chunks']==1 and u['ambient']*u['positions']*u['blocks']==1<<a
    B=1<<u['source_log']
    D=sum(B**i for i in range(u['digits']))
    assert D==u['recompose'] and G==D*((1<<(u['fold_log']*u['fold_digits']))-1)
    assert K==2*(u['pm1']+2*u['pm2'])
    short=name=='upper' or (name in ['joined','raised'] and roles==['upper'])
    full=128 if short else 32768
    assert D*(B//2)>=full and D*(B//2-1)>=full-1
    for role in roles:
        rec=dict(plan=tag,T=1<<(t-7),group=u['group'],role=role,height=a,width=w,
                 carrier=b,stationary=slots,mass=K,cap=G)
        ok=bool(b and H*b==u['ambient'] and b in (64,128) and slots%2==0)
        if role=='code':
            limit=K*T+(1<<24)*G*6401
            rec.update(used=limit,guard=int(ok and K<=102 and G<=137000000),numeric=int(ok and K<=102 and limit<P))
        elif role=='upper':
            # Complete words for both coordinates. Independent source products.
            M=(G+128*K)*K
            limit=M*(1+(1<<32))
            rec.update(used=limit,guard=int(ok and M<(1<<32) and limit<P),numeric=int(ok and M*(M+2)<P))
        else:
            rec.update(used='',guard='',numeric='')
        checks.append(rec)
for tag,r in tags.items():
    g=[x for x in checks if x['plan']==tag]
    assert len({x['group'] for x in g})==int(r['groups'])
    if tag.startswith(('joined','raised','one')):
        assert sorted(x['role'] for x in g)==['code','upper']
write('room',checks)
for x in checks:print(x)
