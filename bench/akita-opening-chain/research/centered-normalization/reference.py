"""Independent chronological reference and packed signed group for I0517."""
from pathlib import Path
import csv, sys, ctypes as ct, struct, math, hashlib
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/'attention'))
from measure import tensor

root, lib, work = map(Path, sys.argv[1:4])
cases = sys.argv[4:]
norm = ct.CDLL(str(lib.resolve())).forward
norm.restype = None
norm.argtypes = [ct.c_int]*3 + [ct.c_void_p]*5
out = here.parents[1]/'results/centered-normalization'
fixed = {(r['case'], int(r['step'])): r for r in csv.DictReader(
         (out.parent/'bounded-scale/fixed.csv').open()) if r['mode']=='rank_switch'}
rows = []
for case in cases:
    home = root/case if case.startswith('p') else root/'pnext'/case
    source = home/'model' if case.startswith('p') else home.parent/'model'
    p, r = struct.unpack_from('<II', (home/'request').read_bytes())
    t = p+r-1
    T = max(64, 1<<(t-1).bit_length())
    W = 1024
    dest = work/case
    dest.mkdir(parents=True, exist_ok=True)
    gain = np.fromfile(source, '<i4', 28*2304+1024)
    g = np.stack([gain[s:s+W] for i in range(57) for s in (i//2*2304+i%2*1280,)])
    g.tofile(dest/'gain')
    data = np.memmap(home/'hints', mode='r', dtype='<i2')
    x = data[:t*W].astype('<i4').reshape(t,W)
    data = data[t*W:]
    prev = np.zeros_like(x)
    with (dest/'x').open('wb') as f:
        for i in range(57):
            x.tofile(f)
            if i<56:
                for _ in range(5 if i%2==0 else 1):
                    w,data,_ = tensor(data,t*W)
                x += w.astype(np.int32)
    assert len(data)==r*(1 if case=='pmax' else 2)
    X = np.memmap(dest/'x', mode='r', dtype='<i4', shape=(57,t,W))
    for rule in ('old','switch'):
        old = rule=='old'
        cols = 3 if old else 2
        directory = np.zeros((57,2,W), np.uint8)
        high = []
        Y = hashlib.sha256()
        V = np.zeros(min(T,256), np.int64)
        with (dest/(rule+'.ref')).open('wb') as f:
            for i,x in enumerate(X):
                s = (x.astype(np.int64)**2).sum(1)
                if old:
                    h = np.fromiter(map(math.isqrt,4*s+4295),np.int64)[:,None]
                    M = x*(((1<<31)+h)//(2*h))*g[i]
                    y = ((M+(1<<23))>>24).astype('<i4')
                    A = ((M - (y.astype(np.int64)<<24))>>8)
                    assert A.min()>=-32768 and A.max()<=32767
                else:
                    y = np.empty_like(x)
                    info = np.zeros(22,'<i8')
                    norm(6,16,t,g[i].ctypes.data,x.ctypes.data,y.ctypes.data,prev.ctypes.data,info.ctypes.data)
                    assert info[0]==int(fixed[case,i]['energy'])
                    assert int(info[15])==int(fixed[case,i]['index_bits'])
                Y.update(y)
                phy = np.arange(t)^i
                def packed(z):
                    w = np.zeros((z.shape[1],T),'<i2')
                    w[:,phy] = z.T
                    return w
                for j,a in enumerate([x,y]):
                    b = (a+32768)//65536
                    assert abs(b).max()<=127
                    lo = a-b*65536
                    packed(lo).tofile(f)
                    occ = np.any(b!=0,axis=0)
                    directory[i,j] = occ
                    high.append(packed(b[:,occ]))
                    np.add.at(V,phy%len(V),(a.astype(np.int64)**2).sum(1))
                if old:
                    packed(A).tofile(f)
            v = np.concatenate(high)
            hcount = max(1,(len(v)+W-1)//W)
            hp = 1<<(hcount-1).bit_length()
            np.pad(v,((0,W*hp-len(v)),(0,0))).tofile(f)
        bits = np.packbits(directory,bitorder='little')
        bits.tofile(dest/(rule+'.dir'))
        def sha(path):
            with (dest/path).open('rb') as f:
                return hashlib.file_digest(f,'sha256').hexdigest()
        e = -(2**27-1)**2/(2*np.maximum(1,V.astype(float)))
        log2 = min(0.,(math.log(256)+e.max()+math.log(np.exp(e-e.max()).sum()))/math.log(2))
        rows.append(dict(case=case,rule=rule,t=t,T=T,hp=hp,occupied=len(v),cols=57*cols+hp,
                          peak_energy=V.max(),log2=log2,x=sha('x'),y=Y.hexdigest(),gain=sha('gain'),
                          directory=sha(rule+'.dir'),packed=sha(rule+'.ref')))
        print(case,rule,t,T,len(v),hp,log2,flush=True)
with (out/'reference.csv').open('w') as f:
    w=csv.DictWriter(f,rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
