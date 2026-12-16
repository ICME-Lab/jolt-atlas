"""I0510. Replay the four clock panels from I0482 under alternative gate factorizations."""
import csv,ctypes as ct,math,sys
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[2]
out=base/'results/split-gate'
lib=ct.CDLL(str(Path(sys.argv[1]).resolve())).run
lib.argtypes=[ct.c_int64]*4+[np.ctypeslib.ndpointer(dtype=np.int64,flags='C')]*7
lib.restype=None
f=base/'research/prime-innovation/scan.py'
env={'__file__':str(f)}
exec(compile(f.read_text().split('def run(label')[0],str(f),'exec'),env)
Q,clock=env['Q'],env['clock']
A,B,T,L=1<<24,65536,4096,128
def read(name):
    return list(csv.DictReader((out.parent/f'{name}.csv').open()))
def save(name,rows):
    with (out/f'{name}.csv').open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
old={(r['clock'],r['pattern'],int(r['g'])):r for r in read('prime-innovation/integer')
     if r['arm']=='prime' and r['role']=='query'}
panel=sorted([r for r in read('retention-energy/heads') if r['W']=='9' and r['N']=='4096'],
             key=lambda r:float(r['true']))
gates=[]
for b in range(257):
    h=math.isqrt(64*b)
    roundH=(math.isqrt(256*b)+1)//2
    c=(math.isqrt((B//8)**2*b)+1)//2
    adj=(A*h*h+64*b-1)//(64*b) if b else A
    rat=(256*A+b-1)//b if b else A
    assert 0<=h<=roundH<=L and 0<=c<=B and A//2<=adj<=A
    assert abs(A*h*h/(L*L*adj)-b/256)<1e-7
    gates.append(dict(b=b,h=h,near=roundH,c=c,adjusted=adj,rational=rat,
        basic=roundH**2/L**2,drive=c*roundH/(B*L),gate=A*h*h/(L*L*adj)))
save('gates',gates)
tab={k:np.array([r[k] for r in gates],np.int64) for k in ('near','h','c','adjusted','rational')}
def plan(b,s):
    ones=np.ones(T,np.int64)
    m=s*B
    a=tab['near'][b]
    h=tab['h'][b]
    yield 'prime',9,Q,0,ones*L,s*(A//2),b,ones*Q
    yield 'nearest',10,A,0,a,a*512*s,ones,ones*A
    yield 'paired',10,A,3,a,a*512*s,ones,ones*A
    yield 'drive',10,A,3,a,tab['c'][b]*s,ones,ones*A
    yield 'adjusted',10,A,6,h,h*512*s,ones,tab['adjusted'][b]
    yield 'rational',10,A,2,ones*L,m,ones*(b!=0),tab['rational'][b]
def rms(x):return float(np.sqrt((x*x).mean()))
def run(label,entry,seed,pattern):
    rng=np.random.default_rng(seed)
    e,s=clock(int(entry['inc']))
    value=rng.integers(-4096,4097,(T,L))
    key=rng.integers(L,size=T)
    b=rng.integers(257,size=T)
    if pattern=='weak':
        b[:]=1
        key[:]=0
        value[:]=np.where(np.arange(L)%2,1,-1)
    if pattern=='half':b[:]=128
    if pattern=='hard':
        b[:]=256
        key[:]=0
        value[:]=4096*(1-2*(np.arange(T)%2))[:,None]
    bank=np.zeros((10,L,L))
    ref=np.zeros((T,L))
    change=np.zeros_like(ref)
    factors=2.**np.arange(0,-10,-1)
    for t in range(T):
        jump=min(10,e[t]-e[t-1]) if t else 0
        if jump:
            bank[jump:]=bank[:-jump]
            bank[:jump]=0
        p=key[t]
        prior=factors@bank[:,p]/s[t]
        change[t]=(b[t]/256)*(value[t]-prior)
        bank[0,p]+=s[t]*change[t]
        ref[t]=prior+change[t]
    for name,W,den,flags,h,drive,mult,d in plan(b,s):
        cfg=np.stack([h,drive,mult,d],1)
        M=s*((A//2) if name=='prime' else B)
        for g in (1,4,16):
            u,y=np.empty_like(value),np.empty_like(value)
            cost=np.zeros(5,np.int64)
            lib(W,den,g,flags,e,key,value,cfg,u,y,cost)
            put=u*((2**W*L*h*mult)/(M*g))[:,None]
            err=y*(den/(M*g))[:,None]-ref
            if name=='prime':
                check=old[label,pattern,g]
                assert int(abs(y).max())==int(check['code'])
                assert abs(rms(err)-float(check['rms']))<1e-9,(label,pattern,g,rms(err),check)
            else:
                assert cost[4]<=6400000*2**25 and max(abs(u).max(),abs(y).max())<=12800001
            rows.append(dict(clock=label,model=entry['model'],layer=entry['layer'],head=entry['head'],
                inc=entry['inc'],pattern=pattern,arm=name,g=g,sites=value.size,
                ref=rms(ref),change=rms(change),write_rms=rms(put-change),query_rms=rms(err),
                peak=float(abs(err).max()),last=rms(err[-1]),u=int(abs(u).max()),y=int(abs(y).max()),
                upper=sum(int(np.count_nonzero((x+32768)>>16)) for x in (u,y)),
                bank=int(cost[3]),num=int(cost[4]),paired_u=int(cost[1]),paired_y=int(cost[2]),
                marked=int(cost[0]) if flags&4 else ''))
rows=[]
for j,(label,p) in enumerate([('slow',0),('mid',864),('unit',min(range(len(panel)),
        key=lambda i:abs(float(panel[i]['true'])-1))),('jump',-1)]):
    for pattern in ('half','varied','weak','hard'):
        run(label,panel[p],406270+j,pattern)
        print(label,pattern,len(rows),flush=True)
save('integer',rows)
totals=[]
for arm in dict.fromkeys(r['arm'] for r in rows):
    for g in (1,4,16):
        for group in ('pool','half','varied','weak','hard'):
            sub=[r for r in rows if r['arm']==arm and r['g']==g and
                 (r['pattern'] in ('half','varied') if group=='pool' else r['pattern']==group)]
            assert len(sub)==(8 if group=='pool' else 4)
            info=dict(arm=arm,g=g,group=group,records=len(sub))
            for k in ('sites','upper','paired_u','paired_y','marked'):
                info[k]=sum(r[k] for r in sub) if sub[0][k]!='' else ''
            for k in ('ref','change','write_rms','query_rms','last'):
                info[k]=rms(np.array([r[k] for r in sub]))
            for k in ('peak','u','y','bank','num'):info[k]=max(r[k] for r in sub)
            totals.append(info)
save('summary',totals)
