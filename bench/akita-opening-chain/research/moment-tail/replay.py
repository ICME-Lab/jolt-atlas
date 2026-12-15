"""Q10 replay for I0277 and I0278. Compare against the original per-head counts."""
import csv, ctypes as ct, hashlib, os, sys
from pathlib import Path
import numpy as np

here = Path(__file__).resolve()
sys.path.insert(0, str(here.parents[1]/'attention'))
from measure import public, clipped_dot

root, lib, dst = map(Path, sys.argv[1:])
assert __debug__ and os.environ.get("VECLIB_MAXIMUM_THREADS") == "1"
ref = {(r["case"],int(r["layer"]),int(r["head"])):r
       for r in csv.DictReader((here.parents[2]/'results/attention/quotient.csv').open())}
screen = ct.CDLL(str(lib.resolve())).screen
buf = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
screen.argtypes = [ct.c_int,buf,ct.c_int64,ct.c_int64,buf,buf]
screen.restype = None
files = []
def table(name, fields):
    f = (dst/(name+'.csv')).open('w')
    files.append(f)
    w = csv.writer(f, lineterminator='\n')
    w.writerow(fields.split())
    return w.writerow
detail = table("heads", "case layer head Q2 K2 A offset_max diag_wins offset_ge2e29 extra_ties zero_weight max_gap")
counts = "blocks all_zero optimum grid uniform row_cap uniform_words best_head"
blocks = table("blocks", "case layer head B "+counts+" best_center")
summary = table("summary", "case T pairs zero_weight marks extra_ties max_gap offset_max diag_wins B "+counts)
for name in ("p54","p216","p1024","pmax","wiki23"):
    print(name, flush=True)
    totals = np.zeros((5,8),np.int64)
    raw = np.zeros(7,np.int64)
    seen = 0
    for l,n,q,k,_,lookup,_ in public(root,name):
        assert np.all(lookup[:63]>0) and np.all(lookup[63:]==0)
        for h in range(16):
            query, key = q[:,h],k[:,h//2]
            a,b = int((query**2).sum(1).max()),int((key**2).sum(1).max())
            z = np.ascontiguousarray(clipped_dot(query,key.T))
            stats = np.zeros((5,16),np.int64)
            meta = np.zeros(7,np.int64)
            screen(n,z,a,b,stats,meta)
            r = ref[name,l,h]
            assert meta[6]==int(r["max_gap"]) and n+meta[4]==int(r["zero_gap"])
            assert meta[5]==int(r["pairs"])-int(r["nonzero"])
            seen += 1
            raw[[2,3,4,5]] += meta[[2,3,4,5]]
            raw[[0,1,6]] = np.maximum(raw[[0,1,6]], meta[[0,1,6]])
            detail([name,l,h,a,b,*meta])
            for i,v in enumerate(stats):
                B=4<<i
                assert v[0]==sum(t//B for t in range(1,n+1))
                j=int(v[7:].argmax())
                c=(2+(j&1)) << (24+j//2)
                row = np.array([*v[:7],v[7+j]],dtype='i8')
                assert row[7]<=row[4]<=row[5]<=row[3]<=row[2]<=row[1]<=row[0]
                assert 3*row[4]<=row[6]<=4*row[4]
                totals[i]+=row
                blocks([name,l,h,B,*row,c])
    assert seen==448
    for i,v in enumerate(totals):
        summary([name,n,seen*n*(n+1)//2,raw[5],seen*n,raw[4],raw[6],raw[1],raw[2],4<<i,*v])
    for f in files: f.flush()
for f in files: f.close()
with (dst/"sources.sha256").open('w') as log:
    for name in ("p54","p216","p1024","pmax","pnext/wiki23"):
        for k in ['request','hints','model']:
            path = root/name/k
            if k=='model' and name.startswith('pnext/'): path = root/'pnext/model'
            with path.open('rb') as f:
                digest=hashlib.sha256()
                for chunk in iter(lambda:f.read(1<<20),b''): digest.update(chunk)
                print(digest.hexdigest(),path.relative_to(root),file=log)
print('matched previous exact maxima, zero counts, weight counts and all requested marks', flush=True)
