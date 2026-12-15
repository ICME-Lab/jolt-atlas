"""I0265. Histogram signed widths in the order the polynomials are stored."""
import numpy as np,torch
import dense as d
from worker import sync
meta=[]
def measure(layer,kinds):
    start=sync()
    masses=None
    with (d.result/'width.bin').open('ab') as fd:
        for name,x in kinds.items():
            trace=int(name=='trace')
            n=282 if trace else 1
            assert x.dtype==torch.int16 and x.is_contiguous() and x.numel()%(1024*n)==0
            rings=x.numel()//(1024*n)
            if trace:
                assert rings==24*1024
                masses=torch.zeros(846,dtype=torch.int64,device='cuda')
            totals=torch.zeros((n,87),dtype=torch.int64,device='cuda')
            d.launch('widthA',(rings+15)//16,n,x,rings,trace,totals,masses)
            a=totals.cpu().numpy()
            assert all((a[:,i*17:(i+1)*17].sum(1)==k*rings).all() for i,k in enumerate((1024,1024,8,1,8)))
            assert np.array_equal(a[:,0],a[:,33])
            fd.write(a.astype('<u8').tobytes())
            if trace:
                y=masses.cpu().numpy()
                assert y.sum()==a[:,85].sum()
                with (d.result/'masses.bin').open('ab') as f:f.write(y.astype('<u8').tobytes())
            end=sync()
            meta.append(dict(layer=layer,name=name,shape=list(x.shape),rows=n,seconds=end-start))
            start=end
    d.save('width.json',meta)
