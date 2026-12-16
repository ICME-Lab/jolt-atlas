"""I0357. Exact layouts and a specified arithmetic count, no prover timing."""
import csv
import hashlib
import struct
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

assert __debug__
base = Path(__file__).resolve().parents[2]/'results'
out = base/'round-frontier'
out.mkdir(exist_ok=True)
exe = Path(sys.argv[1]).resolve()
unit = 1 << 20
q = ((1 << 64) - 59)**2
C = 128
sources = {}

def track(p):
    path = base/p
    sources[p] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path

def read(p):
    with track(p).open() as f:
        return list(csv.DictReader(f))

def save(name, rs):
    with (out/(name+'.csv')).open('w',newline='') as f:
        writer = csv.DictWriter(f, list(rs[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rs)

def ceil(n, d):
    return (n+d-1)//d

def size(n):
    return 1 << (n-1).bit_length()

def root(n):
    return max(n-1,0)

def loss(d):
    return (q*q//(d*d)).bit_length()-1

heads = defaultdict(list)
for a in read('attention/quotient.csv'):
    heads[a['case']].append(a)
ref = {a['case']:a for a in read('plateau-plans/summary.csv')}
assert len(ref)==len(heads)==9
cases, probes = [], []

def case(name, proof, rows, M, Z):
    assert 2 <= M <= Z <= 1<<22 and size(Z)==Z and size(M)==M
    cases.append(dict(case=name,coverage=proof,rows=rows,channels=rows*C,slack=M,den=Z))

for n,rs in sorted(heads.items()):
    T = int(ref[n]['T'])
    assert {(int(v['T']),int(v['layer']),int(v['head'])) for v in rs} == {
        (T,l,h) for l in range(28) for h in range(16)}
    assert len(rs)==448
    z = max(int(v['den_max']) for v in rs)
    h = max(int(v['round_max']) for v in rs)
    assert z==int(ref[n]['den_max']) and z<=h+1<=2*z<=254*T
    probes.append(dict(case=n,T=T,rows=448*T,max_byte='',top_sum='',den_lo=z,den_hi=z,
                       half_size=h//2+1,den_size=z))
    case(n,'trace',448*T,size(h//2+1),size(z))
for T in (54,216,1024):
    case('Q'+str(T),'full',448*T,size(127*T),size(127*T))

for n,ix in [('A','0-0'),('B','1-23')]:
    bins = struct.unpack('<131072I',track('causal-maverick/all/h100/att-counts-'+ix+'.bin').read_bytes())
    counts = bins[99407:99663]
    rows = 40*1024
    assert sum(counts)==2*rows*C and sum(bins)==60*unit and not any(bins[99663:])
    mx = max(i for i,c in enumerate(counts) if c)
    top = sorted((i for i,c in enumerate(counts) for _ in range(min(c,2*C))),reverse=True)[:2*C]
    assert len(top)==2*C
    lo = (mx<<14)+1
    hi = min(4096*1024,((sum(top)<<15)+C*65535)//(2*C))
    half = (mx+1)<<14
    assert lo<=half<=hi
    probes.append(dict(case=n,T=1024,rows=rows,max_byte=mx,top_sum=sum(top),den_lo=lo,den_hi=hi,
                       half_size=half,den_size=hi))
    case(n,'trace-bound',rows,size(half),size(hi))
for S in range(1,25):
    case('C'+str(S),'full',S*40*1024,1<<22,1<<22)

save('caps',probes)
save('cases',cases)
choices,screen = [], []

def add(z,kind,scheme,M,n,early,late,scalar,frac,up,deg,**kw):
    R = z['rows']
    b = dict(case=z['case'],kind=kind,scheme=scheme,M=M,real=n,rows=R,
             scalar=scalar,fraction=frac,up=up,early=early,late1=late[0],late2=late[1],
             data_B=2*(early+sum(late)),padded_B=2*unit*sum(ceil(x,unit) for x in (early,*late)),
             max_product_degree=deg,product_bits=loss(deg) if deg else '')
    extra = dict(r=0,g=0,B=0,L=0,anchor=0,guard=0,guard_keys=0,count_cells=0)
    extra.update(kw)
    b.update(extra)
    screen.append(b)
    return b

def candidates(z):
    R,N = z['rows'],z['channels']
    for label,mult,calls,tag in [('control',2,4*N,0),('stride',1,2*N+8*R,9*R)]:
        # No allocation for the existing shared histogram or its reductions.
        choices.append(add(z,'lower',label,0,N,mult*N+tag,(0,0),calls,0,root(calls),0))
    M = z['den']
    W = 1 << ((M.bit_length())//2)
    assert W*W>=M and N<1<<32
    up = (2*C-2)*R+3*root(R)+3*root(2*R)
    choices.append(add(z,'half','power',M,N,R+2*M,(8*M,8*W),0,N+2*R,up,0))
    for kind,M,flags in [('half',z['slack'],R),('double',2*z['slack'],0)]:
        n = 2*(N+flags)
        assert n<1<<32
        choices.append(add(z,kind,'unit-frac',M,n,flags+2*M,(0,0),0,n,2*n-3,0))
        h = M.bit_length()-1
        W,H = 1 << ((h+1)//2),1 << (h//2)
        assert M==W*H and W<=65536
        for r in (1,2,3,4):
            layers = ceil(n.bit_length(),r)
            pool = []
            for g in range(1,layers+1):
                B = 1 << (g*r)
                L = n//B
                a = min(M-1,L).bit_length()
                U,V = n+B*((1<<a)-1),L*B+M*(B-1)
                d = max(U,V)
                # Number of early digits and root multiplications for range-checking list addresses.
                small = [] if not L else ([(W,2*L)] if W==H else [(W,L),(H,L)])
                w = u = sg = 0
                for m,l in small:
                    k = l.bit_length()
                    w += m*k
                    u += root(l)+k*root(m)
                    sg += m
                    d = max(d,m*((1<<k)-1))
                up = root(n)+g*root(M)+root(L)+u
                words = flags+g*M+2*L+a+w
                t = add(z,kind,'sparse' if L else 'dense',M,n,words,(0,0),n+3*L,0,up,d,
                        r=r,g=g,B=B,L=L,anchor=a,guard=w,guard_keys=sg,count_cells=g*M+w+a)
                assert t['product_bits']>=128
                pool.append(t)
            assert pool[-1]['L']==0
            choices.append(pool[-1])
            choices.append(min(pool[:-1],key=lambda k:(k['data_B'],k['up'],k['g'])))

for z in cases:
    candidates(z)
save('layouts',screen)
save('selected',choices)
print('caps',len(probes),'cases',len(cases),'layouts',len(screen),'selected',len(choices),flush=True)
for t in choices:
    if t['case'] in ('C1','C24','A','B','p1024','Q1024') and t['kind']=='half' and t['r']<=1:
        print(*(t[k] for k in ('case','scheme','M','g','L','data_B','padded_B','up')),flush=True)

fields = 'digits partials packed images responses first recursive setup commitment_B payload_B catalog_B geometry'.split()
known = {}
for f in ('plateau-plans/plans.csv','fiber-plans/plans.csv','window-cost/catalog.csv'):
    for a in read(f):
        if a['width']=='16' and a['vars']=='20':
            n = int(a['polys'])
            val = tuple(a[k] for k in fields)
            assert known.setdefault(n,val)==val

jobs = {}
def plan(p):
    if p not in jobs:
        if p not in known:
            print('plan',p,flush=True)
            line = subprocess.run([exe,'16','20',str(p)],text=True,capture_output=True,check=True)
            rec, = csv.reader(line.stdout.splitlines())
            assert rec[:4]==['trace','1','20',str(p)]
            known[p] = tuple(rec[4:])
        jobs[p] = dict(zip(fields,known[p],strict=True))
        assert int(jobs[p]['digits'])>0 and int(jobs[p]['digits'])%(unit*p)==0
    return jobs[p]

plans = []
for z in choices:
    if (z['case'] not in ('C1','C4','C24','A','B','Q1024','p1024','p54') or z['kind']!='half' or
        z['r'] not in (0,1,2,4) or (z['scheme']=='dense' and z['r']!=1)):
        continue
    ps = [ceil(z[t],unit) for t in ('early','late1','late2') if z[t]]
    ks = [plan(p) for p in ps]
    def total(*names):
        return sum(int(row[k]) for row in ks for k in names)
    plans.append(dict(case=z['case'],scheme=z['scheme'],r=z['r'],g=z['g'],polys='/'.join(map(str,ps)),
                 data_B=z['data_B'],padded_B=z['padded_B'],digits=total('digits'),
                 first_recursive=total('first','recursive'),recipient_B=total('commitment_B','payload_B')))
save('catalog',[dict(width=16,vars=20,polys=p,**v) for p,v in sorted(jobs.items())])
save('plans',plans)
(out/'inputs.sha256').write_text(''.join(f'{h}  {k}\n' for k,h in sorted(sources.items())))
print('plans',len(plans),'catalog',len(jobs),flush=True)
