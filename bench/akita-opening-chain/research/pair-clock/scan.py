"""I0512. A same-step read/write pair under the four original clocks."""
import csv,ctypes as ct,math,sys
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[2]
out=base/'results/pair-clock'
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
    refs={w:reference(e,s,key,b,value,w) for w in (8,9)}
    for gain in (1,4,16):
        for m,arm in enumerate(('prime','dyadic','31+17','25+23','24+24')):
            W=8 if m==4 else 9
            ref,put=refs[W]
            codes=np.empty((2,T,V),np.int64)
            cost=np.zeros(6,np.int64)
            lib(m,gain,e,s,b,key,value,codes,cost)
            u,y=codes
            if m==0:orig=u.copy()
            if m==1:dyad=u.copy()
            # All five use the same integer U units for the coordinate write.
            write=u*(b/(gain*s))[:,None]
            q=(2147483893/(1<<23),256,1/64,128,256)[m]
            result=y*(q/(gain*s))[:,None]
            diff=result-ref
            if m==0:
                control=old[label,pattern,gain]
                assert abs(rms(diff)-float(control['query_rms']))<1e-9
                assert abs(rms(write-put)-float(control['write_rms']))<1e-9
            if m>=2:assert cost[3]<=6400000*(2**32 if m==2 else 2**25)
            rows.append(dict(clock=label,pattern=pattern,arm=arm,g=gain,W=W,sites=u.size,
                nearest_u=int(cost[0]),nearest_y=int(cost[1]),middle=int(cost[2]),
                u=int(abs(u).max()),y=int(abs(y).max()),
                high_u=int(np.count_nonzero((u+32768)>>16)),high_y=int(np.count_nonzero((y+32768)>>16)),
                m=int(cost[3]),l=int(cost[4]),bank=int(cost[5]),dyadic=int((u!=dyad).sum()) if m>0 else 0,
                prime=int((u!=orig).sum()),query_rms=rms(diff),write_rms=rms(write-put),
                same_cut9=rms(result-refs[9][0]),last=rms(diff[-1]),peak=float(abs(diff).max()),
                energy_bits=max(sum(int(a)**2 for a in row) for row in y).bit_length()))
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
            for k in ('sites','nearest_u','nearest_y','high_u','high_y','dyadic','prime'):
                info[k]=sum(r[k] for r in sub)
            for k in ('write_rms','query_rms','same_cut9','last'):
                info[k]=rms(np.array([r[k] for r in sub]))
            for k in ('peak','u','y','m','l','energy_bits'):info[k]=max(r[k] for r in sub)
            totals.append(info)
save('summary',totals)
