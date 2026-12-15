"""I0340. Exact window counts and word sizes. No GPU work or timing."""
from csv import DictReader,DictWriter,reader
from pathlib import Path
from struct import unpack
from collections import Counter
from hashlib import sha256
import sys,subprocess

assert __debug__
exe=Path(sys.argv[1]).resolve()
base=Path(__file__).resolve().parents[2]/'results'
dest=base/'window-cost'
dest.mkdir(exist_ok=True)
def div(n,d):
    return -(-n//d)
def bits(n):
    return (max(1,n)-1).bit_length()
def read(p):
    with (base/p).open() as f:
        return list(DictReader(f))
def write(name,rs):
    with (dest/(name+'.csv')).open('w',newline='') as f:
        w=DictWriter(f,list(rs[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rs)

CA=295296
CQ=63<<20
unit=1<<20
p=(1<<64)-59
A={}
Q={}
sources=[]
for name,path in [('A','0-0'),('B','1-23')]:
    raw=(base/f'causal-maverick/all/h100/att-counts-{path}.bin').read_bytes()
    x=unpack('<131072I',raw)
    prefix=x[48224:48224+18456]
    tail=x[48224+18456:48224+51183]
    assert sum(prefix)+sum(tail)==20971520 and not tail[-1]
    last=max(i for i,v in enumerate(tail) if v)
    g=CA+(last+1)*32768-1
    assert g<=256*2047**2 and last<24
    A[name]=(g,tail[:last+1])
    sources.append(dict(slot=name,sha256=sha256(raw).hexdigest(),positive=sum(prefix),
                        zero=sum(tail),last=last,gap_upper=g))
write('clipped',sources)
for row in read('plateau-plans/summary.csv'):
    case=row.pop('case')
    r={k:int(v) for k,v in row.items()}
    assert r['pairs']==448*r['T']*(r['T']+1)//2
    Q[case]=r
assert len(Q)==9
local=max(int(r['total']) for r in read('score-bounds/bounds.csv') if r['T']=='1024')
long=[x for x,v in Q.items() if v['T']==1024]
assert len(long)==7 and local==8560336706
slots={'A':['A'],'B':['B'],'AB':['A','B'],'A*24':['A']*24,'B*24':['B']*24}
slots.update({k:[k] for k in Q})
slots['Q7']=long
rawlists=[]
prices=[]
ideal=[]
chosen=[]
catalogs={}
fields='digits partials packed images responses first recursive setup commitment_B payload_B catalog_B geometry'.split()
for f in ['plateau-plans/plans.csv','fiber-plans/plans.csv']:
    for row in read(f):
        k=tuple(int(row[t]) for t in ('width','vars','polys'))
        v=tuple(row[t] for t in fields)
        assert catalogs.setdefault(k,v)==v
def measure(w,m):
    k=w,20,m
    if k not in catalogs:
        print('new catalog',*k,flush=True)
        out=subprocess.run([exe,*map(str,k)],check=True,capture_output=True,text=True)
        r,=reader(out.stdout.splitlines())
        assert r[:4]==['trace','1','20',str(m)]
        catalogs[k]=tuple(r[4:])
    return {k:(v if k=='geometry' else int(v)) for k,v in zip(fields,catalogs[k],strict=True)}
def price(group,ss):
    S=len(ss)
    clip=ss[0] in A
    assert all((r in A)==clip for r in ss)
    h,T,stop,cap,gmax,mb=(40,1024,CA,7,256*2047**2,30) if clip else (448,Q[ss[0]]['T'],CQ,20,1<<54,55)
    n=1<<bits(T)
    N=h*T*(T+1)//2
    mirror=h*n*(n+1)//2
    assert all(clip or Q[r]['T']==T for r in ss)
    if clip:
        windows=[CA+32768*i for i in range(1,25)]+[gmax+1]
    else:
        windows=[i*unit for i in (255,256,447,511,512,639)]
        windows.append(max(Q[r]['max_gap'] for r in ss)+1)
        if T==1024:
            windows.append(local+1)
    search=[]
    for B in sorted(set(windows)):
        L=B-stop
        listBytes=8
        shifts=0
        for slot,mult in Counter(ss).items():
            if clip:
                G,tail=A[slot]
                count=sum(tail[L//32768:]) if B<=G else 0
                assert B>G or L%32768==0
            else:
                G=Q[slot]['max_gap']
                count=0 if B>G else Q[slot]['ge'+str(B//unit)]
                assert B>G or B%unit==0
            J=max(0,(G-stop)//L)
            assert (G<B)==(count==0)==(J==0) and J<2**32 and count<2**32
            assert gmax+L*J+B+(1<<cap)<p and 4096*N*S<p
            cost=8+div(count*(bits(N)+bits(J)),8)
            rawlists.append(dict(group=group,B=B,slot=slot,mult=mult,N=N,upper=G,
                             count=count,J=J,pos_bits=bits(N),class_bits=bits(J),slot_B=cost))
            listBytes+=mult*cost
            shifts+=mult*count
        cross=16*2*(S+3)
        head=dict(group=group,slots=S,T=T,N=N*S,B=B,shifts=shifts,list_B=listBytes,cross_B=cross)
        total,best=min((N*S*b+128*div(B,1<<b),b) for b in range(cap+1))
        assert best==next((b for b in range(cap) if N*S>=128*(div(B,1<<b)//2)),cap)
        ideal.append(dict(**head,b=best,ideal_bits=total))
        for b in range(min(16,cap)+1):
            H=div(B,1<<b)
            candidates=[]
            for w in (8,16):
                for a in (range(1,1+w//b) if b else [0]):
                    d=a if b==1 else 2*a
                    low=0 if not b else (1<<(a*b))
                    public=listBytes+cross+16*(low+2*d)
                    u=0 if not b else div(mirror,a)*S
                    mx=n*h*div(mb,w)*S
                    e=(u+mx)*(w//8)
                    pe,pl=div(u+mx,unit),div(H*8,unit)
                    material=public+e+16*H
                    padded=public+unit*(pe*(w//8)+2*pl)
                    candidates.append(dict(**head,b=b,w=w,a=a,low_entries=low,columns=d,high=H,
                        low_words=u,m_words=mx,m_slots=n*h*S,early_B=e,high_B=16*H,public_B=public,
                        data_B=material,ep=pe,hp=pl,padded_B=padded))
            best=min(candidates,key=lambda z:(z['padded_B'],z['data_B'],z['public_B']))
            prices.append(best)
            search.extend(candidates)
    def pick(pool,key):
        return min(pool,key=lambda z:(z[key],z['data_B'],z['public_B'],z['B']))
    for goal,pool,key in [('data',search,'data_B'),('padded',search,'padded_B'),
        ('direct',[s for s in search if not s['b']],'padded_B'),
        ('split',[s for s in search if s['b']],'padded_B'),
        ('no_list',[s for s in search if not s['shifts']],'padded_B'),
        ('fixed',[s for s in search if s['B']==(819584 if clip else 512*unit)],'padded_B')]:
        chosen.append(dict(goal=goal,**pick(pool,key)))
    z=chosen[-5]
    print(group,'padded',z['B'],z['b'],z['w'],z['a'],z['padded_B'],z['shifts'],z['public_B'],flush=True)

for name,ss in slots.items():
    price(name,ss)
for f,rs in [('lists',rawlists),('ideal',ideal),('by-width',prices),('choices',chosen)]:
    write(f,rs)
print('counts',len(rawlists),len(ideal),len(prices),len(chosen),flush=True)
jobs={}
plans=[]
for z in chosen:
    if z['goal'] not in ('padded','fixed','no_list') or z['group'] not in ['A','B','AB','A*24','B*24','p54','p216','p1024','Q7']:
        continue
    if z['goal']=='fixed' and z['group'] not in ('A','AB','A*24','p1024'):
        continue
    e=(z['w'],z['ep'])
    t=(16,z['hp'])
    for k in (e,t):
        if k not in jobs:
            jobs[k]=measure(*k)
    x,y=jobs[e],jobs[t]
    plans.append(dict(group=z['group'],goal=z['goal'],B=z['B'],b=z['b'],w=z['w'],a=z['a'],
                 ep=e[1],hp=t[1],padded_B=z['padded_B'],public_B=z['public_B'],
                 digits=x['digits']+y['digits'],first_recursive=sum(k['first']+k['recursive'] for k in (x,y)),
                 recipient_B=z['public_B']+sum(k['commitment_B']+k['payload_B'] for k in (x,y))))
write('catalog',[dict(width=w,vars=20,polys=m,**v) for (w,m),v in sorted(jobs.items())])
write('plans',plans)
print('plans',len(plans),'distinct geometries',len(jobs))
