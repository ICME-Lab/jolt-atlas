"""An independent complete 194-polynomial sparse example for the S16 callbacks."""
from pathlib import Path
import os,sys,subprocess,struct
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'single-root'))
import check as r
if not __debug__:raise RuntimeError('assertions required')
M,B,S,D=194,4,4096,1024
primes=(1073692673,1073668097)
exe=str(Path(sys.argv[1]).resolve())
os.chdir(sys.argv[2])
def tx(*values):
    for b in values:assert p.stdin.write(b)==len(b)
    p.stdin.flush()
def rx(n):
    b=p.stdout.read(n)
    assert len(b)==n,(n,len(b),p.poll())
    return b
with subprocess.Popen([exe,'prove'],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
    tx(b'C')
    assert rx(1)==b'K'
    key=np.frombuffer(rx(2*S*D*8),dtype='<u8').reshape(2,S,D)
    k=np.arange(M*B)
    row=(k*227)%S
    f=(k*47)%D
    val=np.array([-32768,32767,0,-1,1,311,-227,27243])[k%8]
    # One spike per block. Compute both CRT images by a signed permutation.
    a=(np.arange(D)-f[:,None])
    v=key[:,row[:,None],a%D].transpose(1,0,2)
    y=((v>>21)&1)+(v>>22)
    limbs=[((v&0x3fffff).astype('i8')+0x200000)%0x400000-0x200000,(y&0x1fffff).astype('i8'),(y>>21).astype('i8')]
    signed=val[:,None,None]*np.where(a<0,-1,1)[:,None,:]
    data=signed[:,:,None,:]*np.stack(limbs,axis=2)
    assert np.max(np.abs(data))<=1<<58
    for m in primes:tx((data%m).astype('<u4').tobytes())
    assert rx(1)==b'R'
    reg=rx(256)
    seed=r.hash256(b'I0254/sparse/live-test'+reg)
    point=r.elements(seed,24)
    lo,tail,pos,blocks=map(r.eq,[point[:3],point[3:10],point[10:22],point[22:]])
    parts=np.zeros((M,B,2,128),dtype='<u8')
    values=[r.ZERO]*M
    for i in k:
        m,b=divmod(i,4)
        x=r.mul((int(val[i])%r.P,0),r.mul(pos[row[i]],lo[f[i]%8]))
        parts[m,b,:,f[i]//8]=x
        values[m]=r.add(values[m],r.mul(x,r.mul(tail[f[i]//8],blocks[b])))
    stmt=seed+r.little(point+values)
    tx(b'O',stmt,parts.tobytes())
    calls=0
    while True:
        t=rx(1)
        if t==b'P':break
        assert t==b'Z'
        off=np.frombuffer(rx(M*B*31),dtype='u1').astype('i8').reshape(-1,31)
        target=f[:,None]+8*(off&127)
        z=np.zeros((S,D),dtype='<i4')
        np.add.at(z,(row[:,None],target%D),val[:,None]*np.where(target<D,1,-1)*np.where(off<128,1,-1))
        tx(z.tobytes())
        calls+=1
    length=rx(8)
    proof=rx(struct.unpack('<Q',length)[0])
    tx(b'Q')
    assert p.wait(timeout=60)==0 and calls>=1
subprocess.run([exe,'check'],input=b'O'+reg+stmt+length+proof+b'Q',check=True)
print('W16 with 194 polynomials, 4 blocks each, n=24, signed endpoints',int(val.min()),int(val.max()))
print('CRT image, partials, sparse responses',calls,'commitment',len(reg),'proof',len(proof),'verified')
