"""I0561. Check the constants in the conditional head and mass transfer."""
import csv,hashlib,math,sys
import numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'folded-prefix'))
import registered as reg
root,out=map(Path,sys.argv[1:])
raw=reg.read(root)
def sha(x):return hashlib.sha256(x).hexdigest()
t=np.array([[raw(f'model.layers.{i}.self_attn.{side}_norm') for side in 'qk'] for i in range(28)],float).reshape(28,2,2,64)
a,b=np.linalg.norm(t[:,0],axis=1),np.linalg.norm(t[:,1],axis=1)
ratio=np.sqrt(b/a)
gain=np.floor(t*416*np.stack([ratio,1/ratio],axis=1)[:,:,None,:]+.5).astype('<i2')
target=next(x for x in csv.DictReader((out.parent/'grid-transfer/labels.csv').open()) if x['mode']=='g26')
assert sha(gain)==target['gain_digest'] and np.max(abs(gain))==4668
omega=1000000**(-np.arange(0,128,2)/128)
theta=np.arange(4096)[:,None]*omega
phase=np.floor(np.array([np.cos(theta),np.sin(theta)])*256+.5).astype('<i4')
peak=int((phase.astype(np.int64)**2).sum(0).max())
assert peak<=257**2 and 4295*(257*4668)**2<=4294*32*(128*1660)**2
g=2*1666**2+32768
arr=np.arange(g+1)
T,L=32768,98304
d=np.maximum(0,arr-T)//L*L
x=arr-d
assert x.min()==0 and x.max()==131071 and np.array_equal(d!=0,arr>=131072)
fields=[]
for p in range(10,13):
    A=1<<p
    e=np.floor(A*np.exp(-np.arange(131072)/(64*math.sqrt(128)*(26/16)**2))+.5).astype('<i4')
    assert e[0]==A and e[32767]==0 and np.all(np.diff(e)<=0)
    f=np.r_[np.int32(A+1),e[:-1]]
    i=np.minimum(arr,131071)
    assert np.array_equal(e[i],e[x]) and np.array_equal(f[i],f[x]) and not f[x[d!=0]].any()
    fields.append(dict(p=p,G=int(np.max(abs(gain))),phase_norm_squared=peak,max_gap=g,classes=int(d.max()//L),
        first_zero=int(np.count_nonzero(e)),gain_sha256=sha(gain),phase_sha256=sha(phase),e_sha256=sha(e),f_sha256=sha(f)))
    print(p,peak,g,d.max()//L,np.count_nonzero(e))
reg.save(out,'constants',fields)
