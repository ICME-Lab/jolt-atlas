"""I0293. Arithmetic replay and independent catalog counts. This does not time a prover."""
import csv, ctypes as ct, hashlib, os, subprocess, sys
from pathlib import Path
import numpy as np

here = Path(__file__).resolve()
sys.path.insert(0, str(here.parents[1]/'attention'))
from measure import public, clipped_dot

root, exe, dll, dst = map(Path,sys.argv[1:])
assert __debug__ and os.environ["VECLIB_MAXIMUM_THREADS"]=="1"
dst.mkdir(exist_ok=True,parents=True)
lib = ct.CDLL(str(dll.resolve()))
arr = lambda t: np.ctypeslib.ndpointer(dtype=t,flags='C_CONTIGUOUS')
i32,i64=arr(np.int32),arr(np.int64)
lib.head.argtypes = [ct.c_int]*3+[i64,i64,i32,i32,i64]
lib.clipped.argtypes = [ct.c_int,i64]
lib.head.restype = lib.clipped.restype = None
files=[]
def tab(name,names):
    f=(dst/(name+'.csv')).open('w',newline='')
    files.append(f)
    out=csv.writer(f,lineterminator='\n')
    out.writerow(names.split())
    return out.writerow
ref = {(r['case'],int(r['layer']),int(r['head'])):r
       for r in csv.DictReader((here.parents[2]/'results/attention/quotient.csv').open())}
sub = tab('heads','case layer head pairs nonzero zeros max_gap ge256 ge512 ge255 ge511 ge447 ge639 den_max')
sumrow = tab('summary','case T pairs nonzero zeros max_gap ge256 ge512 ge255 ge511 ge447 ge639 den_max marks tiles max_G max_high empty_tiles')
hist = tab('windows','case source_bits window mass nonempty max bits positive256 negative256 neg_binary positive512 negative512 cutoff8b_bins high8b_bins')
clip = tab('clipped','width tested_endpoints max_a max_q K residual union')
L=1<<20
names=sorted({name for name,l,h in ref})
assert len(names)==9
for name in names:
    print(name,flush=True)
    H=np.zeros(7*L,np.int32)
    tot=np.zeros(11,np.int64)
    seen=0
    for l,n,q,k,_,lookup,_ in public(root,name):
        T=1<<(n-1).bit_length()
        if l==0: tiles=np.zeros(448*T*(T+1)//2//128,np.int32)
        assert len(tiles)*128==448*T*(T+1)//2 and 448*T*T//2%128==0
        for h in range(16):
            z=np.ascontiguousarray(clipped_dot(q[:,h],k[:,h//2].T))
            out=np.zeros(11,np.int64)
            lib.head(n,T,16*l+h,z,lookup,H,tiles,out)
            v=ref[name,l,h]
            for i,j in enumerate('pairs nonzero zero_gap max_gap ge256 ge512'.split()):
                assert out[i]==int(v[j]),(name,l,h,i)
            assert out[10]==int(v['den_max'])
            sub([name,l,h,*out])
            old=tot[[3,10]]
            tot+=out
            tot[[3,10]]=np.maximum(old,out[[3,10]])
            seen+=1
    assert seen==448 and tot[0]==448*n*(n+1)//2
    assert tiles.min()>=0 and tiles.max()<(2049<<16)
    high=tiles>>16
    assert ((tiles&65535)+65536*high==tiles).all()
    sumrow([name,n,*tot,448*n,len(tiles),tiles.max(),high.max(),len(tiles)-np.count_nonzero(tiles)])
    offset=0
    for w in (8,9,10):
        K=1<<(10-w)
        counts=H[offset:offset+K*L].reshape(K,L)
        assert counts.sum()==tot[0]-448*n
        if w==8: assert counts[1:].sum()==tot[6] and counts[2:].sum()==tot[8] and counts[3].sum()==tot[9]
        if w==9: assert counts[1].sum()==tot[7]
        for t,m in enumerate(counts):
            limit=int(m.max())
            neg=(limit-m)//256
            digit=m+neg*256
            assert digit.min()>limit-256 and digit.max()<=limit
            binary=np.fromiter((i.bit_count() for i in range(int(neg.max())+1)),np.int64)
            hist([name,w,t,m.sum(),np.count_nonzero(m),limit,limit.bit_length(),
                  (m//256).sum(),neg.sum(),binary[neg].sum(),(m//512).sum(),((limit-m)//512).sum(),
                  np.count_nonzero(neg),np.count_nonzero(m>=256)])
        offset+=K*L
    for f in files:f.flush()

for w in range(12,17):
    out=np.zeros(4,np.int64)
    lib.clipped(w,out)
    K=int(out[3])
    assert K==((1072693504//128-2307)//((1<<w)-1-2307))+1
    assert out[0]==2*(1072693504//128)+1
    clip([w,*out,K*128+1,K*128+(1<<w)])
with (dst/'sources.sha256').open('w') as f:
    paths=set()
    for name in names:
        base=root/name if name.startswith('p') else root/'pnext'/name
        paths.update((base/'hints',base/'request',(base if name.startswith('p') else base.parent)/'model'))
    for p in sorted(paths):
        with p.open('rb') as src:
            dig=hashlib.sha256()
            for block in iter(lambda:src.read(1<<20),b''):dig.update(block)
        print(dig.hexdigest(),p.relative_to(root),file=f)
print('matched',len(ref),'heads and clipped bin endpoints',flush=True)

prefix='case T slots width L K N body tail tiles tile_words count_words table_b bytes_b pairs_only total'
metric='digits partials packed images responses first recursive setup commitment_B payload_B catalog_B geometry'
shape=tab('shapes',prefix)
plans=tab('plans','case T slots width vars polys padded source_B '+metric)
fail=tab('declined','case T slots width vars polys reason')
def ceil(x,y):return (x+y-1)//y
def emit(name,T,H,w,L,K,slots,R,cap):
    n=H*T*(T+1)//2
    pad=1<<(T-1).bit_length()
    body,tail=H*pad*pad//2,H*pad//2
    tiles=0 if K==1 else ceil(body,R)+ceil(tail,R)
    tile_words=tiles*ceil((cap-1).bit_length(),w)
    count_words=L*K*ceil(n.bit_length(),w)
    size=slots*(body+tail+tile_words+count_words)
    shape([name,T,slots,w,L,K,n,body,tail,tiles,tile_words,count_words,1<<w,16<<w,slots*(body+tail),size])
    top=(size-1).bit_length()
    for bits in range(min(top,20),top+1):
        m=ceil(size,1<<bits)
        key=[name,T,slots,w,bits,m]
        res=subprocess.run([exe,str(w),str(bits),str(m)],text=True,capture_output=True,timeout=1200)
        if res.returncode:
            fail(key+[res.stderr.strip().splitlines()[-1]])
            continue
        row,=csv.reader(res.stdout.splitlines())
        assert row[:4]==['trace','1',str(bits),str(m)]
        assert int(row[4])==(m<<bits)*int(row[-1].split('/')[5])
        plans(key+[(m<<bits)-size,(m<<bits)*(1 if w<=8 else 2),*row[4:]])
    for f in files:f.flush()

for T in (54,216,1024):
    print('catalog Q10',T,flush=True)
    for w in range(8,17):
        a=20 if w<10 else 30-w if w<16 else 16
        K=1<<max(0,10-w)
        assert (63+K*((1<<w)-1-63))*L>761179291 if K>1 else ((1<<w)-1)*(1<<a)>761179291
        emit('Q10',T,448,w,1<<a,K,1,128,2049)
for slots in (1,24):
    print('catalog clipped',slots,flush=True)
    for w in range(12,17):
        K=1+(1072693504//128-2307)//((1<<w)-1-2307)
        emit('clipped',1024,40,w,128,K,slots,256,1)
for f in files:f.close()
print('finished',flush=True)
