"""Compare the host compilation of the CUDA decoder with the pinned reference."""
import ctypes as c,sys
import numpy as np
import torch
from integer_model import block_weights as bw
torch.set_num_threads(2)
f=c.CDLL(sys.argv[1]).host_quant
f.argtypes=[c.c_void_p,c.c_int,c.c_void_p,c.c_void_p,c.c_void_p,c.c_int,c.c_int]
f.restype=None
gen=np.random.default_rng(234)
for code in (0,12,13,14):
    b=bw.BLOCK_BYTES[code]
    n=1<<20
    raw=gen.integers(0,256,(n//256,b),dtype=np.uint8)
    if code==0:
        raw.view('<f4')[:]=gen.uniform(-1,1,(n//256,256))
        raw.view('<f4')[0,:8]=np.array([.5,1.5,2.5,3.5,-.5,-1.5,-2.5,-3.5])/1024
    else:
        ix=[104] if code==14 else [0,1]
        raw.view('<f2')[:,ix]=gen.uniform(-0.0003,0.0003,(n//256,len(ix)))
        raw.view('<f2')[0,ix]=np.float16(2**-24)
    gain=gen.uniform(-1,1,1024).astype('<f4')
    gain[:8]=1
    x=bw.decoded_values(torch.from_numpy(raw),code).reshape(-1,1024)
    y=bw.committed_integers(x,torch.from_numpy(gain),10,4095)
    v=np.empty(n,'<f4')
    w=np.empty(n,'<i4')
    f(raw.ctypes.data,b,gain.ctypes.data,v.ctypes.data,w.ctypes.data,n,10)
    assert np.array_equal(v.view('<u4'),(x*torch.from_numpy(gain)).numpy().ravel().view('<u4'))
    assert np.array_equal(w,y.numpy().ravel())
    print(code,n,"matching binary32 products and nearest-even integers",int(w.min()),int(w.max()))
