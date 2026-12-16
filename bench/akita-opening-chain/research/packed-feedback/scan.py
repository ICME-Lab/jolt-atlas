"""I0514. Exact rounding and shifted feedback on the four coordinate clocks."""
import csv,ctypes as ct,math,sys
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[2]
out=base/'results/packed-feedback'
lib=ct.CDLL(str(Path(sys.argv[1]).resolve())).evaluate
lib.argtypes=[ct.c_int64]*2+[np.ctypeslib.ndpointer(dtype=np.int64,flags='C')]*7
lib.restype=None
f=base/'research/prime-innovation/scan.py'
env={'__file__':str(f)}
exec(compile(f.read_text().split('def run(label')[0],str(f),'exec'),env)
clock=env['clock']
T,V=4096,128
def save(name,rows):
    with (out/f'{name}.csv').open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
old={(r['clock'],r['pattern'],int(r['g'])):r for r in csv.DictReader((out.parent/'split-gate/integer.csv').open())
     if r['arm']=='prime'}
def rms(x):return float(np.sqrt((x*x).mean()))
def reference(e,s,key,b,value,W):
    bank=np.zeros((W+1,V,V))
    ref=np.zeros((T,V))
    put=np.zeros_like(ref)
    factors=2.**np.arange(0,-W-1,-1)
    for t in range(T):
        jump=min(W+1,e[t]-e[t-1]) if t else 0
        if jump:
            bank[jump:]=bank[:-jump]
            bank[:jump]=0
        p=key[t]
        prior=factors@bank[:,p]/s[t]
        put[t]=(b[t]/256)*(value[t]-prior)
        bank[0,p]+=s[t]*put[t]
        ref[t]=prior+put[t]
    return ref,put
def run(label,seed,pattern):
    rng=np.random.default_rng(seed)
    e,s=clock(int(old[label,pattern,1]['inc']))
    value=rng.integers(-4096,4097,(T,V))
    key=rng.integers(V,size=T)
    b=rng.integers(257,size=T)
    if pattern=='weak':
        b[:]=1
        key[:]=0
        value[:]=np.where(np.arange(V)%2,1,-1)
    if pattern=='half':b[:]=128
    if pattern=='hard':
        b[:]=256
        key[:]=0
        value[:]=4096*(1-2*(np.arange(T)%2))[:,None]
    ref,put=reference(e,s,key,b,value,9)
    for gain in (1,4,16):
        for m,arm in enumerate(arms):
            if m==4:continue
            codes=np.empty((2,T,V),np.int64)
            cost=np.zeros(9,np.int64)
            lib(m,gain,e,s,b,key,value,codes,cost)
            u,y=codes
            if not m:dyad=u.copy()
            write=u*(b/(gain*s))[:,None]
            q=256 if m==0 else 1/64 if m<5 else 128
            result=y*(q/(gain*s))[:,None]
            diff=result-ref
            if m in (0,1,5):
                base0=controls[label,pattern,gain,arm]
                for name,v in [('query_rms',rms(diff)),('write_rms',rms(write-put)),('nearest_u',cost[0]),('nearest_y',cost[1])]:
                    assert abs(v-float(base0[name]))<1e-9
            if m in (3,7,8):
                assert np.all((u==dyad)|(b[:,None]==0))
            paired=m in (1,2,5,6,7)
            rows.append(dict(clock=label,pattern=pattern,arm=arm,g=gain,sites=u.size,
                nearest_u=int(cost[0]),nearest_y=int(cost[1]),missed_ties=int(cost[6]) if paired else 0,
                residue_change=int(cost[7]) if paired else 0,t_nonzero=0 if paired else int(cost[6]),
                overlap=0 if paired else int(cost[7]),u=int(abs(u).max()),y=int(abs(y).max()),
                m=int(cost[3]),l=int(cost[4]),dyadic=int(((u!=dyad)&(b[:,None]!=0)).sum()),
                query_rms=rms(diff),write_rms=rms(write-put),peak=float(abs(diff).max()),
                energy_bits=max(sum(int(a)**2 for a in row) for row in y).bit_length()))
arms=('dyadic','31+17','31tie','31exact',None,'25+23','25tie','25align','25exact','25stride')
controls={(r['clock'],r['pattern'],int(r['g']),r['arm']):r for r in
          csv.DictReader((out.parent/'pair-clock/integer.csv').open())}
B=65536
grid=[]
for gate in range(1,257):
    k=2*gate
    C=(B*(k-1)+510)//511
    D=B+511*C
    assert k*B<=D<=min(k*B+510,2**25)
    choices=[]
    for scale in range(1,512//k+1):
        c=(B*(scale*k-1)+255)//511
        gap=B+511*c-scale*B*k
        if 1<=c<=B and abs(gap)<scale:choices.append((scale,c,max(0,gap)))
    scale,c,bias=choices[0] if choices else (0,0,0)
    grid.append(dict(gate=gate,k=k,stride=C,D=D,extra=D-B*k,relative=1-B*k/D,
                     solutions=len(choices),scale=scale,c=c,bias=bias))
assert sum(r['solutions']>0 for r in grid)==36
save('grid',grid)
rows=[]
for j,lab in enumerate(('slow','mid','unit','jump')):
    for pattern in ('half','varied','weak','hard'):
        run(lab,406270+j,pattern)
        print(lab,pattern,len(rows),flush=True)
save('integer',rows)
totals=[]
for arm in dict.fromkeys(r['arm'] for r in rows):
    for g in (1,4,16):
        for group in ('pool','half','varied','weak','hard'):
            sub=[r for r in rows if r['arm']==arm and r['g']==g and
                 (r['pattern'] in ('half','varied') if group=='pool' else r['pattern']==group)]
            assert len(sub)==(8 if group=='pool' else 4)
            info=dict(arm=arm,g=g,group=group,records=len(sub))
            for k in ('sites','nearest_u','nearest_y','missed_ties','residue_change','t_nonzero','overlap','dyadic'):
                info[k]=sum(r[k] for r in sub)
            for k in ('write_rms','query_rms'):
                info[k]=rms(np.array([r[k] for r in sub]))
            for k in ('peak','u','y','m','l','energy_bits'):info[k]=max(r[k] for r in sub)
            totals.append(info)
save('summary',totals)
