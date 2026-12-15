import csv,ctypes as ct,math,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'attention'))
from measure import public

root,lib,dst=map(Path,sys.argv[1:])
dp=ct.CDLL(str(lib.resolve())).dp
buf=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
dp.argtypes=[ct.c_int,buf,ct.c_int64,buf]
dp.restype=None
oracle={(r['case'],int(r['layer']),int(r['head'])):int(r['free_gain'])
        for r in csv.DictReader((dst/'bounds.csv').open())}
cap=(math.isqrt(1+8*(1<<48))-3)//2
with (dst/'dp.csv').open('w') as log:
    w=csv.writer(log,lineterminator='\n').writerow
    w('case heads cap total three two limited_two three_minus_2e27'.split())
    for name in ('p54','p216','p1024','pmax','wiki23'):
        costs=np.zeros(3,dtype='i8')
        count=0
        for l,n,q,k,_,_,_ in public(root,name):
            for h in range(16):
                u,v=q[:,h],k[:,h//2]
                assert int(abs(u).max())*int(abs(v).max())*128 < 2**53
                # Reorder channels for this independent integer score check.
                score=(u[:,::-1].astype('f8')@v[:,::-1].T.astype('f8')).astype('i8',order='C')
                result=np.zeros(3,dtype='i8')
                dp(n,score,cap,result)
                assert result[1]<=result[2]<=result[0]
                assert result[0]==n*(n+1)//2-oracle[name,l,h]
                count+=1
                costs+=result
        assert count==448
        row=[name,count,cap,count*n*(n+1)//2,*map(int,costs),int(costs[0])-2**27]
        print(*row,flush=True)
        w(row)
        log.flush()
