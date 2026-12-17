"""I0562. Registration-only Q/K directory check on restored signed weights."""
import csv, hashlib, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'folded-prefix'))
import registered as reg

root,out=map(Path,sys.argv[1:])
raw=reg.read(root)
def read(name):return list(csv.DictReader((out.parent/name).open()))
old={(int(d['layer']),d['op'],int(d['h'])):d for d in read('folded-prefix/weights.csv') if d['v']=='26'}
short={(int(d['layer']),d['key']):d for d in read('grid-prefix/registration.csv')}
block={(int(d['layer']),int(d['h'])):d for d in read('folded-prefix/heads.csv')}
B=65536
top=1+(B-1)*32768
def rt(n):return math.isqrt(n-1)+1 if n else 0
def z(s):return 128*math.isqrt(32*s+4295)
def bound(c,L):return (rt(L*L*c)+B-1)//B+6

rng=np.random.default_rng(3945)
q=rng.choice([-1,1],size=(128,3)).astype('<i8')
rows=[]
for layer in range(28):
    def get(name):return raw(f'model.layers.{layer}.'+name)
    for side,op in enumerate(reg.names[:2]):
        src=get(op)*get('input_layernorm')
        for b,e,L in [(1024,16,32786),(256,18,8209),(243,18,7793)]:
            a,_,_,h=reg.pack(src if b==1024 else src.astype(float)*256/b,e)
            if b in (256,1024):assert h==old[layer,op,26-e]['sha256']
            if b!=1024:assert hashlib.sha256(a).hexdigest()==short[layer,f'{b}_{side}']['sha256']
            for j,t in enumerate(a.reshape(-1,128,1024)):
                w=t.astype('<i8')
                square=(w*w).sum(1)
                assert int(abs(w).max())<1<<25 and 0<int(square.max())<1<<53
                # Each binary64 dot has integer absolute sum <= max row energy.
                v=w.astype(np.float64)
                G=(v@v.T).astype('<i8')
                assert (G==G.T).all() and (np.diag(G)==square).all()
                assert np.array_equal(G@q,w@(w.T@q))
                raw_bound=max(math.isqrt(L*L*int(x)) for x in square)
                S=sum(((math.isqrt(L*L*int(x))+B//2)//B)**2 for x in square)
                A=int(abs(G).sum(1).max())
                F=rt(sum(int(x)**2 for x in G.flat))
                caps=[bound(t,L) for t in (A,F)]
                U=min(*caps,rt(S))
                rows.append(dict(grid=b,layer=layer,role='qk'[side],head=j,limit=L,
                    gram_sha256=hashlib.sha256(G).hexdigest(),raw_max=raw_bound,
                    coordinate=(raw_bound+B//2)//B,independent=S,row_cap=A,frob_cap=F,
                    z_old=z(S),z_row=z(caps[0]**2),z_frob=z(caps[1]**2),U=U,
                    energy_cap=min(S,U**2),z=z(min(S,U**2))))
    for h,b in [(8,256),(10,1024)]:
        assert max(x['independent'] for x in rows if x['grid']==b and x['layer']==layer)==int(block[layer,h]['head'])
    if layer%7==6:print('registered',layer+1)
assert len(rows)==2016
reg.save(out,'heads',rows)
summary=[]
for b in (1024,256,243):
    part=[r for r in rows if r['grid']==b]
    d=dict(grid=b,heads=len(part))
    for k in ('raw_max','coordinate','energy_cap','z_old','z_row','z_frob','z'):
        d[k]=max(r[k] for r in part)
        if k.startswith('z'):d[k+'_over']=sum(r[k]>top for r in part)
    worst=max(part,key=lambda x:x['z'])
    d.update(layer=worst['layer'],role=worst['role'],head=worst['head'])
    print(d)
    summary.append(d)
reg.save(out,'summary',summary)
