"""Check the pinned record, all restored tiles and the integer envelopes used in I0782."""
import hashlib
import json
import math
import struct
import sys
from pathlib import Path
import numpy as np

if not __debug__:
    raise RuntimeError("checks disabled")
path = Path(sys.argv[1])
reg = Path("qwen3-4b-proof/demo/device.reg").read_bytes()
sha = lambda b: hashlib.sha256(b).hexdigest()
assert len(reg) == 911660 and reg[:16] == b"AkitaQ4B-root32\0"
assert sha(reg) == "7d186eb754fc37d88da405c70c0f9340747ab92f0e16c21c861bc5348563b153"
assert path.stat().st_size == 2**33
with path.open("rb") as f:
    assert hashlib.file_digest(f,"sha256").digest() == reg[16:48]
K,H,V = 512,2560,151936
big,small = 2686977279,168428799
offset = 48

def read(t, *shape):
    global offset
    a = np.frombuffer(reg,t,math.prod(shape),offset)
    offset += a.nbytes
    return a.reshape(shape).astype(np.int64)

gain = read("<i2", H)
exp = read("u1",36,48)
head = read("<i2",36,2,128)
phase = read("<i2",2,1024,64)
mass = read("<i2",131072)
radius = read("<i2",297*K)
edits = [struct.unpack_from("<Ii",reg,offset+i*8) for i in range(54)]
offset += 54*8
run = read("<i4",4769,3)
assert offset == len(reg)-256
assert np.all(exp <= 15) and np.all(np.abs(gain)<=9984)
assert np.all(np.abs(head)<=3585) and np.all((phase**2).sum(0)<=65889)
assert mass[0]==4096 and mass[-1]==0 and np.all(np.diff(mass)<=0)
assert mass[17230]*1024<=4096 and mass[32768]==0
assert run[0,0]==-(1<<22) and run[-1,0]<=(1<<22) and np.all(np.diff(run[:,0])>0)
below = 2224128 + 98*16384
for (l,_,v),r in zip(run, list(run[1:,0])+[2**22+1]):
    # Check the closest integer to zero in every interval.
    floor = max(0, int(l), 1-int(r))
    assert abs(int(v)) <= (floor+512)//1024
    if l < -below:
        assert v == 0
assert np.all((radius[:V]>=0)&(radius[:V]<=6575)) and not np.any(radius[V:])
assert len(dict(edits)) == 54
for idx,delta in edits:
    layer, tile = divmod(idx//(K*K)-1485,385)
    assert 0<=layer<36 and 195<=tile<290 and abs(delta)==65536

def integer_dot_cap(matrix, bound):
    squares = np.einsum("ij,ij->i", matrix,matrix,dtype=np.int64)
    return np.fromiter((math.isqrt(int(r)*bound) for r in squares),np.int64)

def product_cap(matrix, v):
    # The largest partial sum is below 9728*32768*2^24, even with all signs equal.
    assert len(v)<=9728 and v.min()>=0 and np.abs(matrix).max()<=32768
    assert 9728*32768*2**24 < 2**63
    z = [0 for _ in range(len(matrix))]
    w = np.abs(matrix)
    for shift in range(0, int(v.max()).bit_length(),24):
        a = (v>>shift) & ((1<<24)-1)
        partial = np.einsum("ij,j->i",w,a,dtype=np.int64)
        z = [i+(int(j)<<shift) for i,j in zip(z,partial)]
    return max(z)

raw = np.memmap(path,dtype="<i2",mode="r",shape=(16384,K,K))

def unpack(first,rows,cols):
    a = raw[first:first+rows*cols].astype(np.int32)
    for idx,delta in edits:
        i = idx-first*K*K
        if 0<=i<a.size:
            a.flat[i] += delta
    return a.reshape(rows,cols,K,K).transpose(0,2,1,3).reshape(rows*K,cols*K)

for row in range(0,297,9):
    table = unpack(5*row,9,5)
    sq = np.einsum("ij,ij->i",table,table,dtype=np.int64)
    r = radius[row*K:(row+9)*K]
    assert np.all(sq<=r*r) and np.all((r==0)|(sq>(r-1)**2))
assert not np.any(raw[15345:])
control = json.loads(Path("bench/akita-opening-chain/results/qwen3-4b/run122/registration.json").read_bytes())
assert control["registration"] == sha(reg) and control["weights"]==reg[16:48].hex()
assert control["constants"]==sha(reg[48:-256]) and control["corrections"]==[list(p) for p in edits]
rows = []
for i in range(36):
    start = 1485+385*i
    a = integer_dot_cap(unpack(start,12,5),big)
    assert a.max() < 2147450880
    restored = ((a+32768)//65536) << np.repeat(exp[i],128)
    q,k,v = np.split(restored,[4096,5120])
    vb = 4096*np.repeat(v.reshape(8,128),4,axis=0).ravel()
    o = 64*product_cap(unpack(start+60,8,5).T,vb)
    g = integer_dot_cap(unpack(start+100,19,5),small)
    u = integer_dot_cap(unpack(start+195,19,5),small)
    assert g.max() < 2**30 and u.max() < 2**30
    act = (g+512)//1024
    prod = u*act
    assert prod.max() < 2**53
    down = product_cap(unpack(start+290,19,5).T,prod)
    assert max(o,down)+2**58 < 2**64-59
    caps = dict(layer=i,q_cap=int(q.max()),k_cap=int(k.max()),v_cap=int(v.max()),
                gate_cap=int(g.max()),up_cap=int(u.max()),multiply_cap=int(prod.max()),
                down_cap=down,o_cap=o)
    assert all(control["bounds"][i][name]==x for name,x in caps.items())
    caps.update(qkv_dot=int(a.max()),qk_square=int((restored[:5120].reshape(40,128)**2).sum(1).max()),
                power=int(exp[i].max()),gain=int(np.abs(head[i]).max()))
    rows.append(caps)
    print(i,down,o,file=sys.stderr,flush=True)

maxima = {k:max(r[k] for r in rows) for k in rows[0] if k!="layer"}
summary = dict(registration=sha(reg),source=reg[16:48].hex(),constants=sha(reg[48:-256]),
               root=sha(reg[-256:]),corrections=len(edits),tied_rows=V,padding=297*K-V,
               final_gain=int(np.abs(gain).max()),radius=int(radius.max()),
               phase_norm=int((phase**2).sum(0).max()),mass_last=int(np.flatnonzero(mass)[-1]),
               runs=len(run),below=below,above=4198400,maxima=maxima,
               update_margin=2**64-59-2**58-max(maxima["o_cap"],maxima["down_cap"]),
               layers=rows)
print(json.dumps(summary,indent=2))
