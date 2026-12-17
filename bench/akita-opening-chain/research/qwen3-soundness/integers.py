"""Independent integer envelopes for the signed once24 device registration."""
import csv
import hashlib
import json
from math import isqrt
from pathlib import Path
import sys
import numpy as np

if not __debug__:
    raise RuntimeError('enable assertions')
model, registration, report = map(Path,sys.argv[1:])
wt = model/'tiles.bin'
constants = (model/'constants.bin').read_bytes()
reg = registration.read_bytes()
B = 65536
K = 1024
V = 151936
L = 28
M = 737
EMB = 149
P = 2**64-59
with wt.open('rb') as f:
    digest = hashlib.file_digest(f,'sha256').hexdigest()
assert digest == '1abed92325f49c66acfde605328f5688033afe4f70b7a2b3bf543a16d41c93ca'
assert wt.stat().st_size == M*K*K*2
assert hashlib.sha256(constants).hexdigest() == 'dac4a386ac50a606e3bdb29f15ffa4f24faa26759645df708d3ff42e1d083ee0'
pin = hashlib.sha256(reg).hexdigest()
assert pin=='230f4dcab02aade2c47d3e1c1ee207a33b20beba2b9504293439e0b59998109c'
lead = b'Q3once24-reg-G\0'+digest.encode()+constants
assert reg.startswith(lead)
radii = np.frombuffer(reg[len(lead):-256],'<u2').astype(np.int64)
assert len(radii)==EMB*K and np.max(radii) <= 2048 and not radii[V:].any()
raw = np.memmap(wt,'<i2','r',shape=(M,K,K))
offset = 0
def take(size,typ='<i2'):
    global offset
    view = np.frombuffer(constants,typ,size,offset)
    offset += view.nbytes
    return view.astype(np.int64)
gains = take(K)
shifts = take(L*4*K,'u1').reshape(L,4,K)
heads = take(L*2*128)
phases = take(K*128)
mass = take(131072)
edits = take(6,'<i4').reshape(3,2).tolist()
runs = take(3*int(take(1,'<u4')[0]),'<i4').reshape(-1,3)
assert offset==len(constants)
assert shifts.max()<=15 and len({i for i,_ in edits})==3
for i,delta in edits:
    tile = i//(K*K)
    op = (tile-EMB)%21
    assert EMB <= tile < M and op not in (0,1,2,3,6,7,8) and delta!=0
assert np.all((0<=mass)&(mass<=4096)) and np.all(np.diff(mass)<=0) and mass[32768]==0
# Every integer in a SiLU run is covered by its nearest-to-zero argument.
T = 16 << 18
lo = runs[:,0]
assert lo[0]==-T and lo[-1]<=T and (np.diff(lo)>0).all()
hi = np.r_[lo[1:]-1,T]
closest = np.maximum(0,np.maximum(lo,-hi))
assert (abs(runs[:,1])<=(closest+4096)//8192).all()
assert (abs(runs[:,2])<=(closest+512)//1024).all()
# Outside these runs, labels are either zero or the two exact rounded tails.
def norm2(x):
    h = int(np.max(abs(x)))
    assert h*h*x.shape[-1] < 2**63
    return np.einsum('ij,ij->i',x,x,dtype=np.int64)
def env(x,r):
    return np.fromiter((isqrt(int(v)*r*r) for v in norm2(x)),np.int64)
def maximum(x):
    return int(np.max(abs(x)))
def on_rows(x,v):
    # Sum upper envelopes for absolute products, including all partial sums.
    w = abs(x)
    assert np.min(v)>=0
    per = max(1,maximum(w)*maximum(v))
    chunk = (2**62-1)//per
    assert chunk>0
    pieces = [w[j:j+chunk].T@v[j:j+chunk] for j in range(0,len(v),chunk)]
    assert sum(maximum(piece) for piece in pieces) < 2**63
    return sum(pieces)
def tile(layer,start,num=1,op=None):
    first = EMB+layer*21+start
    w = raw[first:first+num].reshape(-1,K).astype(np.int64)
    if op is not None:
        w <<= shifts[layer,op]
    for i,delta in edits:
        j = i-first*K*K
        if 0<=j<w.size:
            w.flat[j] += delta
    return w

max_w = 0
max_rad = 0
for i in range(EMB):
    w = raw[i].astype(np.int64)
    rr = radii[i*K:(i+1)*K]
    sq = norm2(w)
    assert np.all(sq<=rr**2) and np.all((rr==0)|((rr-1)**2<sq))
    max_w = max(max_w,maximum(w))
    max_rad = max(max_rad,maximum(rr))
assert not raw[EMB-1,V%K:].any()
layers = []
for l in range(L):
    a = [env(tile(l,start,tiles,j),32786) for j,(start,tiles) in enumerate(((0,2),(2,1),(3,1)))]
    q,k,v = [(z+B//2)//B for z in a]
    o = tile(l,4,2)
    vo = on_rows(o,np.repeat(v.reshape(8,128),2,axis=0).ravel())*4096
    gate = env(tile(l,6,3,3),8209)
    u,x = env(tile(l,9,3),8209),tile(l,12,3)
    d,y = tile(l,15,3),tile(l,18,3)
    assert -4 <= min(x.min(),y.min()) and max(x.max(),y.max()) <= 3
    u1 = env(x,8209)
    assert 2*max(maximum(u),maximum(u1))*(maximum(gate)+4096)<2**63
    f5,f8 = (gate+4096)//8192,(gate+512)//1024
    h = u*f8+u1*f5
    lo = u*f5
    first = on_rows(d,h)
    second = on_rows(y,lo)
    assert maximum(first)+maximum(second)<2**61
    ycap = max(maximum(z) for z in (q,k,v))
    assert ycap < 2**21 and maximum(gate)<2**30 and maximum(vo)<2**61
    row = dict(layer=l,q=maximum(q),k=maximum(k),v=maximum(v),attention=maximum(vo),
               gate=maximum(gate),u0=maximum(u),u1=maximum(u1),high=maximum(h),low=maximum(lo),
               ffn=maximum(first)+maximum(second),same_row_ffn=maximum(first+second),
               qkv_raw=max(map(maximum,a)),o=maximum(o),d=maximum(d))
    layers.append(row)

# Cross-check separately after deriving the bounds, if the converter report is present.
if (model/'bounds.csv').is_file():
    for row,old in zip(layers,csv.DictReader((model/'bounds.csv').open()),strict=True):
        assert all(int(x)==row[name] for name,x in old.items())
last = 2**40 - 2**24 + 1
mx = 32768*last + last//2
assert mx < 2**55 and (last-65536)==(2**24-1)*65535
assert max_rad*maximum(gains)*32786 + 2**40 < P
assert maximum(gains)*32768 < 2**31
assert max(2**61+2*mx,2**61+2**60,2**56+128*(33*B)**2) < P
assert 2*maximum(heads)*maximum(phases)*(33*B)<2**55
summary = dict(pin=pin,weight_digest=digest,positions_checked=raw.size,
    labels=len(runs),mass_count=len(mass),first_zero_mass=int(np.where(mass==0)[0][0]),
    gain=maximum(gains),heads=maximum(heads),phases=maximum(phases),max_shift=maximum(shifts),
    corrections=edits,embedding=max_w,radius=max_rad,raw_score_cap=max_rad*maximum(gains)*32786,
    largest_divisor=last,largest_magnitude=mx,state_margin=2**55-mx,
    layer_caps={name:max(x[name] for x in layers) for name in layers[0] if name!='layer'})
report.mkdir(exist_ok=True,parents=True)
with (report/'integer-layers.csv').open('w') as f:
    w = csv.DictWriter(f,layers[0],lineterminator='\n')
    w.writeheader()
    w.writerows(layers)
(report/'integer-model.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary))
