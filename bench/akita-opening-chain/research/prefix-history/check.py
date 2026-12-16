"""I0525. Check the p=20 row implementation against O0234."""
import csv,ctypes as ct,hashlib,struct,sys
from pathlib import Path
import numpy as np
folder=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(folder/'attention'))
from measure import tensor
trace,work,out=map(Path,sys.argv[1:])
prior=list(csv.DictReader((out.parent/'discrete-radius/cases.csv').open()))
call=ct.CDLL(str((work/'stage.dylib').resolve())).apply
call.argtypes=[ct.c_int64]*3+[ct.c_void_p]*3
call.restype=None
D=1<<32
E=4295<<62
records=[]
for name in dict.fromkeys(row['case'] for row in prior):
    src=trace/name if name.startswith('p') else trace/'pnext'/name
    p,r=struct.unpack_from('<II',(src/'request').read_bytes())
    t=p+r-1
    data=np.memmap(src/'hints',mode='r',dtype='<i2')
    x=data[:t*1024].astype(np.int64).reshape(t,1024)
    data=data[t*1024:]
    carry={}
    sig={}
    meta={}
    y=np.empty(x.shape,np.int32)
    log=np.empty((t,22),np.int64)
    for i in range(57):
        for h in (8,10):
            for mode in ('prefix','decoded'):
                a=x*D if mode=='prefix' or i==0 else carry[h]+inc
                call(20,h,t,a.ctypes.data,y.ctypes.data,log.ctypes.data)
                if mode=='decoded':carry[h]=log[:,0:1]*y
                s=sig.setdefault((h,mode),hashlib.sha256())
                s.update(y)
                s.update(log[:,:12].copy())
                for j in np.flatnonzero(log[:,8]):
                    d,b=map(int,log[j,:2])
                    def score(g):return sum(2*int(w)*int(v)-b*int(v)**2 for w,v in zip(a[j],g))
                    z=(a[j]+b//2)//b
                    assert score(z)-score(y[j])==log[j,13]>0
                meta.setdefault((h,mode),[]).append(log.copy())
        if i<56:
            for _ in range(5 if i%2==0 else 1):w,data,_=tensor(data,t*1024)
            x+=w
            inc=w*D
    for (h,mode),s in sig.items():
        R=32<<h
        prev=next(z for z in prior if (name,R,mode)==(z['case'],int(z['R']),z['carry']))
        assert s.hexdigest()==prev['sha256']
        a=np.concatenate(meta[h,mode])
        W=1<<(h+12)
        L=R+16+(R+16383)//16384
        twice=two_bits=0
        for row in a.tolist():
            d,b,k,c,top,S,M,r,j,l1,high,peak,h0,J,fail,dist,q,bits,pick,v,leaves,width=row
            assert h0==h
            T=d*S+M
            e=d*(R**2+S)-2*T+(-E//d)
            g=2*T-b*(R**2+S)-(-E//b)-1+J
            U=max(W-1,min(L**2,R**2+(-E//(d*d))+W//2))
            V=U-W+1
            A=(d-b)*(R**2+V)+(-E//d)-(-E//b)+J
            B=A+(d-b)*(W-1)
            assert e>=0 and g>=0 and A<=e+g+1<=B and 0<=V<=S<=U
            assert max(abs(d*(R**2-x)+(-E//d)) for x in (U,V))<=1<<63
            assert 0<A and B<=1<<60 and U*d*d<=1<<114
            N=1<<(A.bit_length()-1)
            assert B<=A+N and not fail and bits==1+(B>2*N) and v<N==1<<q
            assert dist==U-S and v==[e,g,e-(A-N)][pick] and v>=0
            assert leaves==(q+15)//16+2 and width==q+h+12-32
            z=(B-1).bit_length()
            twice+=2*((z+15)//16)
            two_bits+=2*(z-16)
        record=dict(case=name,h=h,carry=mode,rows=len(a),digest=s.hexdigest(),
                    fallback=a[:,14].sum(),corrections=(a[:,8]>0).sum(),q_min=a[:,16].min(),q_max=a[:,16].max(),
                    three=(a[:,17]==2).sum(),middle=(a[:,18]==2).sum(),selector_bits=a[:,17].sum(),
                    energy_bits=(h-4)*len(a),score_bits=a[:,16].sum()-16*len(a),score_leaves=a[:,20].sum()-2*len(a),
                    pair_bits=two_bits,pair_leaves=twice)
        records.append(record)
    print(name,t,flush=True)
with (out/'frozen.csv').open('w') as f:
    w=csv.DictWriter(f,records[0],lineterminator='\n')
    w.writeheader()
    w.writerows(records)
print('checked',len(records),sum(s['rows'] for s in records),flush=True)
