"""I0526. Fixed Q/K head cells, one variable-width energy interval."""
import csv,hashlib,sys
from collections import Counter
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(base/'research'/d) for d in ('raw-head','head-cells')]
import cells,bounds
trace,model=map(Path,sys.argv[1:])
out=base/'results/head-tiles'
P,B=cells.P,cells.B
def load(k):
    return list(csv.DictReader((cells.data/'head-cells'/(k+'.csv')).open()))
def by_head(k):return {(int(z['layer']),z['role'],int(z['head'])):z for z in load(k)}
plan=by_head('schedule')
use=by_head('use')
grid=list(cells.good())
assert grid==[tuple(map(int,row.values())) for row in load('primes')]
rows=list(cells.cells(grid))
ends=np.array([row['hi'] for row in rows],np.uint64)
caps=np.maximum.accumulate([(row['width'].bit_length()+14)//16 for row in rows])
def make(z,b):
    k=z['width'].bit_length()-1
    start=z['hi']+1-(1<<k) if b else z['lo']
    bits=[min(16,max(0,k-16*i)) for i in range(4)]
    t=[0 if a==16 else 16 if a==0 else a for a in bits]
    bias=[(1<<a)//2 for a in bits]
    offset=start+sum(x<<(16*i) for i,x in enumerate(bias))
    return k,start,tuple(t),tuple(bias),offset
tiles=[(make(z,0),make(z,1)) for z in rows]
assert len(rows)==14297 and len(rows)*2<1<<15
def decode(t,y):
    k,start,tags,bias,o=t
    r=y-start
    assert 0<=r<1<<k
    w=tuple(((r>>(16*i))&65535)-bias[i] for i in range(4))
    for v,g in zip(w,tags):
        assert (v==0 if g==16 else -(1<<((g or 16)-1))<=v<1<<((g or 16)-1))
    assert o+sum(v<<(16*i) for i,v in enumerate(w))==y
    return w
edges=0
for z,(left,right) in zip(rows,tiles):
    k,x=left[:2]
    y=right[1]
    N=1<<k
    assert 16<=k<=56 and 0<=x<=y<=x+N and y+N<=P and y+N-1==z['hi']
    for v in set((x-1,x,x+N-1,x+N,y-1,y,y+N-1,y+N)):
        v%=P
        hit=0
        for t in left,right:
            yes=((v-t[1])%P)<N
            if yes:decode(t,v)
            hit+=yes
        assert (hit>0)==(z['lo']<=v<=z['hi'])
        edges+=1
get=bounds.model(model)
heads=[]
hist=Counter()
sites=Counter()
for l,x in enumerate(bounds.states(trace/'p1001','p1001')):
    g=np.floor(get(l,'input_layernorm')*1024+.5).astype(np.int64)
    a=bounds.normalize(x,g).astype(float)
    for role in ('q','k'):
        for j,w in enumerate(get(l,f'self_attn.{role}_proj').reshape(-1,128,1024)):
            p=plan[l,role,j]
            h=use[l,role,j]
            b=int(p['bits'])
            v=np.floor(w*(1<<b)+.5)
            assert abs(a).max()*abs(v).max()*1024<2**53
            raw=(a@v.T).astype(np.int64)
            # The independently checked head bound covers this sum of squares.
            if int(abs(raw).max())**2*128+4295*4**b//32>=P:
                assert all(sum(int(z)**2 for z in row)+4295*4**b//32<P for row in raw)
            raw=raw.astype(np.uint64)
            R=(raw*raw).sum(axis=1)+np.uint64(4295*4**b//32)
            assert cells.start<=int(R.min())<=int(R.max())<=int(p['r_cap'])<P
            idx=np.searchsorted(ends,R)
            seen=Counter(rows[int(z)]['k'] for z in idx)
            assert all(seen[e]==int(h[f'exp_{e}']) for e in range(-8,11))
            assert (min(seen),max(seen),len(set(idx)))==tuple(int(h[s]) for s in ['emin','emax','used'])
            last=int(np.searchsorted(ends,np.uint64(int(p['r_cap']))))
            height=int(caps[last])
            sig=hashlib.sha256()
            right=all_bits=leaves=typed=0
            for e,i in zip(map(int,R),map(int,idx)):
                left,second=tiles[i]
                k,start=left[:2]
                flag=int(e>=start+(1<<k))
                t=second if flag else left
                w=decode(t,e)
                label=2*i+flag
                sig.update(label.to_bytes(2,'little'))
                for digit in w:sig.update(digit.to_bytes(2,'little',signed=True))
                assert k<=height*16
                typed+=sum(u!=0 for u in t[2])
                leaves+=(k+15)//16
                all_bits+=k-16
                right+=flag
                sites[k]+=1
                hist[label]+=1
            heads.append(dict(layer=l,role=role,head=j,bits=b,rows=len(R),max_leaves=height,
                       cap_leaves=height*len(R),live_leaves=leaves,upper_bits=all_bits,
                       positive_types=typed,right=right,sha256=sig.hexdigest()))
    if l%7==6:print(l+1,len(heads),flush=True)
assert len(heads)==672 and sum(sites.values())==688128 and len({k//2 for k in hist})==5736
def save(name,items):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,items[0],lineterminator='\n')
        w.writeheader()
        w.writerows(items)
save('heads',heads)
save('widths',[dict(bits=k,cells=sum(t[0][0]==k for t in tiles),rows=sites[k]) for k in range(16,57)])
print('cells',len(rows),'edges',edges,'distinct labels',len(hist),'head rows',sum(sites.values()))
for k in ['cap_leaves','live_leaves','upper_bits','positive_types','right']:
    print(k,sum(h[k] for h in heads))
print('height',sorted(Counter(h['max_leaves'] for h in heads).items()))
