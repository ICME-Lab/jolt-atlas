"""I0551. Plan and audit the upper group under the frozen single-root policy."""
import csv,hashlib,itertools,math,subprocess,sys
from collections import Counter
from pathlib import Path
here=Path(__file__).resolve().parent
out=here.parents[1]/'results/triple-layout'
work=Path(sys.argv[2]).resolve()
work.mkdir(exist_ok=True,parents=True)
out.mkdir(exist_ok=True,parents=True)
p=(here/'../weak-pairs/plan.sh').read_text().replace('here=$(cd "$(dirname "$0")" && pwd)',f'here="{here}"')
p=p.replace('results/weak-pairs','results/triple-layout').replace('pair-layout','triple-layout')
p=p[:p.index('    for n in [16,')]+'''    for n in [18,19,20] {
        run::<6>(n,"six",84,plan)?;
        run::<6>(n,"four",112,plan)?;
        run::<8>(n,"byte",84,plan)?;
        run::<16>(n,"triple",28,plan)?;
'''+p[p.index('    }\n    Ok(())\n}\nRS'):]
p=p.replace('{byte,pair,full,six,triple,four,quad}-{16,18,20}', '{six,four,byte,triple}-{18,19,20}')
p=p.replace('=> d,','=> panic!("require direct coefficient encoding"),')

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
assert len(files)==12
for f,h in files.items():assert hashlib.sha256((work/f).read_bytes()).hexdigest()==h
P=2**64-59
q=306877
assert pow(128564,2,q)==q-1 and q%8==5 and all(q%i for i in range(2,math.isqrt(q)+1))
count=Counter(10+(int(x['inputs'])-1).bit_length() for x in read('../answer-proof/fixed'))
assert count=={18:14,19:44,20:6}
plans={r['case']+'-'+r['n']:r for r in read('prices')}
profiles={r['case']:r for r in read('profiles')}
assert set(plans)==set(profiles)=={Path(x).stem for x in files}
common=0
for key,r in profiles.items():
    if key.startswith('four-'):continue
    if int(r['n'])==19:continue
    assert plans[key] in read('../weak-pairs/prices') and r in read('../weak-pairs/profiles')
    common+=1
assert common==6
table=[]
for tag,row in profiles.items():
    a={k:int(v) for k,v in row.items() if k!='case'}
    h=a['n']
    name=tag.split('-')[0]
    bits,m={'six':(6,3),'byte':(8,3),'four':(6,4),'triple':(16,1)}[name]
    assert a['width']==m*28 and a['chunks']==1 and a['group']==0
    n=a['carrier']
    H=a['ambient']//n
    x=a['positions']*H
    assert n>=4 and not n&(n-1) and H*n==a['ambient']
    assert a['blocks']*n*x==1<<h and not x&(x-1)
    b=2**a['source_log']
    span=sum(b**i for i in range(a['digits']))
    R=1<<(bits-1)
    assert span==a['recompose'] and span*(b//2)>=R and span*(b//2-1)>=R-1
    L=a['alpha_l1']
    Z=a['z_bound']
    assert L==2*(a['pm1']+2*a['pm2']) and L*L<q and Z==span*(2**(a['fold_log']*a['fold_digits'])-1)
    D=Z+L*R
    rec=dict(case=tag,n=h,items=count[h],planes=m,bits=bits,carrier=n,residues=H,stationary=x,Z=Z,mass=L,original=D)
    if m==3:
        for groups,kind in [(3,'independent'),(2,'transpose')]:
            E=D*L**(groups-1)
            budget=E*(1+q+q*q)
            rec[kind+'_sum']=budget
            rec[kind+'_prime']=int(x>=4-groups and D<q and budget<P)
            rec[kind+'_old']=int(x>=4-groups and E*(1+(E+1)+(E+1)**2)<P)
        # Full permutation on this group. All three logical sources and both bit values.
        dest={(j,t):(t,j) if j<2 else (2,t) for j in range(3) for t in range(2)}
        assert set(dest)==set(dest.values()) and all(dest[dest[x]]==x for x in dest)
        for t in range(2):
            assert dest[0,t][0]==dest[1,t][0] and set((dest[0,t][1],dest[1,t][1]))=={0,1}
            assert x>=2
    else:
        for kind in ('independent','transpose'):
            for metric in ('sum','prime','old'):rec[kind+'_'+metric]=''
    rec['four_common']=int(x>=4 and D*sum((D+1)**i for i in range(4))<P) if m==4 else ''
    table.append(rec)
write('room',table)
avg=[]
for k in ['six','four','byte','triple']:
    r=dict(case=k)
    for a in ['root','total','setup','payload']:
        r[a]=sum(count[h]*int(plans[f'{k}-{h}'][a]) for h in count)/64
    avg.append(r)
write('averages',avg)
for x in table:print(x)
print(avg)
