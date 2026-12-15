"""Upper bound, fixed-centered tests, public bitmap and interval accounting."""
import ctypes as ct,csv,sys,os
from pathlib import Path
import numpy as np
here=Path(__file__).resolve()
sys.path.insert(0,str(here.parents[1]/'attention'))
from measure import public,clipped_dot
root,lib,dst=map(Path,sys.argv[1:])
assert __debug__ and os.environ.get("VECLIB_MAXIMUM_THREADS")=="1"
f=ct.CDLL(str(lib.resolve())).assess
v=np.ctypeslib.ndpointer(dtype=np.int64, flags='C_CONTIGUOUS')
f.argtypes=[ct.c_int,v,v,ct.c_int64,ct.c_int64,ct.c_int64,v]
f.restype=None
def width(x):return max(1,(x.bit_length()+15)//16)
config="case family shape mode"
fields="capacity raw valid rows pairs freed norm_words row_words source_gain fewer_reads public_bits"
with (dst/'triangles.csv').open('w') as a,(dst/'bounds.csv').open('w') as b:
    total=csv.writer(a,lineterminator='\n').writerow
    cap=csv.writer(b,lineterminator='\n').writerow
    total((config+' '+fields).split())
    cap('case layer head Q2 K2 centered_K2 center_abs plain_gain mean_gain free_gain'.split())
    for name in ('p54','p216','p1024','pmax','wiki23'):
        summary={}
        print(name,flush=True)
        for l,n,q,k,_,_,_ in public(root,name):
            center=(k.sum(axis=0)+n//2)//n
            assert center.min()>=-(1<<23) and center.max()<1<<23 and abs(k).max()<=1<<23 and abs(q).max()<=1<<23
            for h in range(16):
                x,y,t=q[:,h],k[:,h//2],center[h//2]
                norms=[int((z*z).sum(axis=1).max()) for z in [x,y,y-t]]
                data=np.zeros((3,12,3,5),dtype='i8')
                f(n,np.ascontiguousarray(clipped_dot(x,y.T)),np.ascontiguousarray(x@t),*norms,data)
                for m,fam in enumerate(('plain','mean','free')):
                    for j in range(2,12):
                        opts=['bitmap','prefix','thirds'] if j<11 else ['tree']
                        for r,mode in enumerate(opts):
                            count,raw,ok,rows,pairs=map(int,data[m,j,r])
                            if j<11 and r==0:assert raw<=data[2,j,0,1]
                            if j==11:count=int(data[m,2:11,0,0].sum())
                            assert ok<=count and rows<=n and pairs>=4*ok
                            saved=pairs-3*ok
                            assert saved<=data[m,11,0,4]-3*data[m,11,0,2]
                            if j<11 and r:assert ok<=data[m,j,r-1,2]
                            # Full masks, no compression or deduction for empty heads.
                            bits=count if r==0 else n*(max(0,n//(1<<j)-1).bit_length() if r==1 else 2)
                            active=int(ok>0 and m<2)
                            words=n*(width(norms[0])+width(norms[1+m])-2) if active else 0
                            guards=active*rows
                            # Charge Q and K separately per query head even across shared KV groups.
                            bits=0 if m==2 else bits+1+active*(128+int(m==1)*24*128)
                            reads=2*pairs-4*ok-active*(2*n+2*rows)-words
                            key=(name,fam,1<<j if j<11 else 0,mode)
                            summary.setdefault(key,np.zeros(11,dtype='i8'))
                            summary[key]+=[count,raw,ok,rows,pairs,saved,words,guards,saved-words-guards,reads,bits]
                cap([name,l,h,*norms,int(abs(t).max()),*(data[:,11,0,4]-3*data[:,11,0,2])])
        for key,row in summary.items():total([*key,*row])
        a.flush();b.flush()
print('all covers sound at every visited key, all comparisons to the free bound passed')
