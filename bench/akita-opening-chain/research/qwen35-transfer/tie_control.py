"""I0629. One full FP64 and integer cross-check per history, with unsliced softmax."""
import numpy as np
from decoder_data import read,sha,save
from pathlib import Path
import sys
if not __debug__:raise RuntimeError('enable checks')
work=Path(sys.argv[1]);rows=[]
for tag,m,n,v in [('08','Qwen3.5-0.8B',1024,248320),('4','Qwen3-4B-Instruct-2507',2560,151936)]:
    home=work/('inputs'+tag)
    names=['wiki'+str(i) for i in range(6)]+['math0','math1']
    sample=np.array([0,127,234,411,702,1022,36,862])
    X=np.stack([np.load(home/(k+'.npz'))['raw'][:,t] for k,t in zip(names,sample,strict=True)]).astype(float)
    U=X/np.sqrt((X**2).sum(axis=-1,keepdims=True)/n+1e-6)
    g=np.load(work/'ffn'/(m+'-tied.npz'))['gain'].reshape(n)
    H=np.floor(1024*U+.5).astype('i8')
    Y=H*np.floor(1024*g+.5).astype('i8')
    L=np.empty((8,11,v))
    for r in read('cover-ranges'):
        if r['model']!=m:continue
        a=int(r['first']);b=a+int(r['rows'])
        buf=(work/'ffn/embedding'/f"{m}-{r['offset']}-{r['stop']}.bf16").read_bytes()
        assert sha(buf)==r['sha256']
        w=(np.frombuffer(buf,'<u2').astype('<u4')<<16).view('<f4').astype(float).reshape(b-a,n)
        for i in range(4):L[:,max(0,3*i-1),a:b]=(U[:,i]*g)@w.T
        L[:,1,a:b]=(Y[:,0]@w.T)/(1<<20)
        for j,t in enumerate((10,11,12),1):
            W=np.floor(w*2**t+.5).astype('<i8')
            for i,idx in [(0,3*j),(j,3*j+1)]:
                L[:,idx,a:b]=((Y[:,i]@W.T+2**(t+9))//2**(t+10))/1024
    for k,t,z in zip(names,sample,L,strict=True):
        cache=np.load(home/(k+'.quality.npz'))
        x=z-z.max(axis=1,keepdims=True)
        lp=x-np.log(np.exp(x).sum(axis=1,keepdims=True))
        kl=((lp[0]-lp)*np.exp(lp[0])).sum(axis=1)
        assert np.array_equal(lp.argmax(axis=1),cache['choice'][:,t])
        err=np.max(abs(kl-cache['KL'][:,t]))
        loss=np.max(abs(-lp[:,cache['target'][t]]-cache['nll'][:,t]))
        assert max(err,loss)<1e-10
        rows.append(dict(model=m,history=k,t=t,agreements=11,KL_error=err,nll_error=loss))
    print(m,max(r['KL_error'] for r in rows),max(r['nll_error'] for r in rows),flush=True)
save('tie-check',rows)
