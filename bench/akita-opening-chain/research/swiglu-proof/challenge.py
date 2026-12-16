"""One 137-position adversarial replay. Use five known integer rows and all BF16 weights."""
from pathlib import Path
import sys,hashlib,json,csv
import numpy as np

root,out=map(Path,sys.argv[1:])
here=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(here/'virtual-mlp'))
from diagonal import scale
exec((here/'virtual-mlp'/'certify.py').read_text().split('\nrows=[]')[0])
pins=[r for r in csv.DictReader((here.parent/'results/virtual-mlp/diagonal.csv').open())
      if (r['h'],r['gate'],r['up'],r['down'])==('6','16','20','12')]
assert len(pins)==28
ax=np.arange(-16384,16385)
silu=np.floor(ax/(1+np.exp(-ax/1024))+.5).astype('<i4')
silu[0],silu[-1]=0,16384
silu.tofile(out/'lookup')
rng=np.random.default_rng(3108)
active=set()
peak=0
out_peak=0
cap=0
for layer in range(28):
    gain=read('post_attention_layernorm')
    G=read('mlp.gate_proj')*gain
    U=read('mlp.up_proj')*gain
    D=code(read('mlp.down_proj'),12).astype('<i2')
    pre,g,u,W,V=scale(G,U,6,16,20)
    digest=hashlib.sha256()
    for name,w in zip(('pre','pg','pu','g','u','d'),(pre,g-pre,u-pre,W,V,D),strict=True):
        digest.update(w)
        with (out/name).open('wb' if layer==0 else 'ab') as f:f.write(w)
    assert digest.hexdigest()==pins[layer]['sha256']
    z=np.zeros((5,1024),np.int64)
    j=int(np.argmax(np.abs(G).max(axis=0)))
    z[1,j]=2048
    z[2,j]=-2048
    z[3]=rng.integers(-70,71,1024)
    z[4]=np.where(np.arange(1024)%2,64,-64)
    x=z<<pre
    address=z@(W.astype(np.int64)<<g).T
    assert np.array_equal(address,x@(W.astype(np.int64)<<(g-pre)).T)
    up=z@(V.astype(np.int64)<<u).T
    active.update(np.unique(address[(address< -(7<<16))|(address>=7<<16)]).tolist())
    peak=max(peak,int(abs(address).max()))
    a=(address+32)>>6
    act=np.where(a>=16384,np.minimum(a,32768),silu[np.clip(a+16384,0,32768)])
    cap+=int((act==32768).sum())
    prod=up*act
    numer=prod@D.T.astype(np.int64)
    assert np.all(abs(numer)<=2**62)
    y=(numer+2**31)>>32
    out_peak=max(out_peak,int(abs(y).max()))
    assert abs(y).max()<=2**30
    take=(np.arange(137)+layer)%5
    for name,w in [('h-0',x[take].astype('<i2')),('y-0',y[take].astype('<i4'))]:
        with (out/name).open('wb' if layer==0 else 'ab') as f:f.write(w)
print('output max',out_peak,'explicit',len(active),'largest signed magnitude',peak,'positive cap on five rows',cap,flush=True)
assert cap and 0<len(active)<=1<<17
