"""I0375. Two retained layer histograms and all nine Q10 residual populations."""
from pathlib import Path
from typing import NamedTuple
import csv, ctypes as ct, hashlib, math, os, subprocess, sys
import numpy as np

here = Path(__file__).resolve()
base = here.parents[2]/'results'
sys.path.insert(0,str(here.parents[1]/'attention'))
from measure import public, clipped_dot

assert __debug__ and os.environ["VECLIB_MAXIMUM_THREADS"]=="1"
root, exe, dll, dst = map(Path,sys.argv[1:])
dst.mkdir(exist_ok=True,parents=True)
L = 1<<20
U = 1<<17
SPARE = 384*1024
files = []
def table(name,columns):
    f=(dst/(name+'.csv')).open('w',newline='')
    files.append(f)
    writer=csv.writer(f,lineterminator='\n')
    writer.writerow(columns.split())
    return writer.writerow
def read(path):
    with path.open() as f: return list(csv.DictReader(f))
def gamma(n):
    assert n>0
    return 2*int(n).bit_length()-1
def ceil(n,d): return (n+d-1)//d

class Cost(NamedTuple):
    words:int
    bits:int
    terms:int
    chunks:int
    classes:int
    charts:int
    def __add__(self,b):
        return Cost(*(x+y for x,y in zip(self,b,strict=True)))
zero=Cost(0,0,0,0,0,0)
def spectrum(a,width):
    # One row per group. The low interleaved bit belongs to the first arm.
    n,r=a.shape
    assert n>0 and r>0 and a.min()>=0
    if r==1:
        ranks,m=np.unique(a,return_counts=True)
    else:
        b=int(a.max()).bit_length() or 1
        parts=np.stack([((a>>i)&1)[:,::-1] for i in reversed(range(b))],axis=1)
        bits=np.pad(parts.reshape(n,-1),((0,0),((-r*b)%8,0)))
        z=np.ascontiguousarray(np.packbits(bits,axis=1))
        rows=z.view(np.dtype(f'V{z.shape[1]}')).ravel()
        u,m=np.unique(rows,return_counts=True)
        ranks=[int.from_bytes(x.tobytes(),'big') for x in u]
        assert all(x<y for x,y in zip(ranks,ranks[1:]))
        # Recompute the mass directly from the transmitted integers.
        cube=np.unpackbits(u.view(np.uint8).reshape(len(u),-1),axis=1)[:,-r*b:]
        total=(cube.reshape(-1,b,r).sum(axis=2)@(1<<np.arange(b-1,-1,-1))).astype(np.int64)
        assert int(total@m)==int(a.sum())
    k=int(ranks[0]==0)
    sizes=list(map(int,m))
    last=payload=0
    for j,v in zip(ranks[k:],sizes[k:],strict=True):
        payload+=gamma(int(j)-last)+gamma(v)
        last=int(j)
    chunks=sum(t.bit_count() for t in sizes)
    assert sum(sizes)==n
    return Cost(n*width,payload+gamma(1+len(m)-k),r*chunks,chunks,len(m)-k,1)

def linecost(a,bits,r,order):
    # Split into charts fitting a signed code. Handle a partial last group separately.
    lim=1<<bits
    z=zero
    for off in range(0,len(a),lim*r):
        v=a[off:off+lim*r]
        q=len(v)//r
        if q:
            w=v[:q*r]
            z+=spectrum(w.reshape(q,r) if order=='near' else w.reshape(r,q).T,int(q>1))
        if q*r<len(v): z+=spectrum(v[q*r:,None],int(len(v)-q*r>1))
    return z

# In canonical row order. Linear spans are verified as arithmetic progressions.
data={}
charts=[]
def branch(role,name,rows,kind='line'):
    a=np.asarray(list(rows),dtype='<i4').reshape(-1,4)
    seq=data.setdefault(role,[])
    start=sum(map(len,seq))
    seq.append(a)
    if kind=='line': assert not np.diff(a.astype(np.int64),n=2,axis=0).any()
    charts.append((role,name,start,start+len(a),kind))
def silu(i):
    x=min(16383,max(-16384,i))/256
    v=64*x/(1+math.exp(-x))
    return min(4095,max(-4095,(1 if v>=0 else -1)*math.floor(abs(v)+.5)))
def clamp(i): return max(-2047,min(2047,i))
branch('low','low',((0,i,0,0) for i in range(U)))
branch('gate','up',((0,i,0,0) for i in range(-32768,32640)))
vals=[(1,i,0,silu(i-128)) for i in range(-16640,16640)]
lo=next(i for i,row in enumerate(vals) if row[3])
hi=next(i for i,row in enumerate(vals) if row[3]==4095)
branch('gate','silu0',vals[:lo])
branch('gate','silu',vals[lo:hi],'pair')
branch('gate','silu4095',vals[hi:])
for b in (1,2,4,8,16,32,43):
    x=-16128 if b==1 else -256 if b<43 else -27264
    branch('gate',f'plus{b}',((1,a,b,4095) for a in range(x,x+b)))
    branch('gate',f'minus{b}',((1,-1-a,-b,0) for a in range(x,x+b)))
for j,ids in enumerate((range(-32768,-2048,4),[-2048],range(-2047,2048),range(2048,32640,4))):
    branch('gate',f'clip{j}',((2,i,int(not -2048<=i<2048),clamp(i)) for i in ids))
for k,m in ((3,2048),(4,1)):
    for j in range(2):
        branch('gate',f'k{k}c{j}',((k,x,j,0) for x in range(m*(1+3*j))))
for k,ids in enumerate((range(-32768,32768),range(-16255,16256),range(1236))):
    branch('norm',f'n{k}',((k,i,0,0) for i in ids))
for j,ids in enumerate((range(-4160,-2047),range(-2047,2048),range(2048,4161))):
    branch('norm',f'nclip{j}',((3,i,clamp(i),0) for i in ids))
ex=[round(4096*math.exp(-i/256)) for i in range(2308)]
branch('att','wide',((0,i,0,0) for i in range(32768)))
branch('att','res',((0,i,e,0) for e in sorted(set(ex)-{0}) for i in range(16)),'res')
branch('att','fine',((1,16*i,ex[i//8],0) for i in range(18456)),'fine')
branch('att','coarse',((1,295296+32768*i,0,0) for i in range(32726)))
branch('att','last',[(1,1072660737,0,0)])
branch('att','byte',((2,i,0,0) for i in range(256)))
digest={'gate':'7e554a7d4916418f03e41085dd2ddd8d7b30f514c4b9c4d46ac8fcce36984b43',
        'norm':'cab62d52a8ad75e35a9a7514fd600858ba5dccfef7eab45234cec8b4c32009f6',
        'att':'a1539f55e8ea2b7a47a53120fa167a8fe8a3e20b715f2757033d9b4bc18cdea0'}
M=0
for role,parts in data.items():
    v=np.concatenate(parts)
    assert len(v)==len(set(map(bytes,v)))
    M+=len(v)
    pad=np.concatenate([v,np.repeat(v[:1],U-len(v),axis=0)])
    if role!='low': assert hashlib.sha256(pad.tobytes()).hexdigest()==digest[role]
    data[role]=v
assert M==466908
seen=table('sources','case role M N active max sha256')
choices=table('arms','case role branch start end kind layout '+ ' '.join(Cost._fields))
sched=table('policy','policy branch layout')
mav=table('joint','case policy M N depth product_B metadata_B subtotal_B spare_words '+ ' '.join(Cost._fields))
def variants(a,kind):
    if kind=='line':
        for r in (1,2,4,8,16):
            if r>1 and len(a)<r: break
            for d in (['near'] if r==1 else ['near','far']):
                yield d+str(r),linecost(a,16,r,d)
    elif kind=='pair': yield 'near1',spectrum(a[:,None],2)
    else:
        for r in (1,2,4,8,16):
            if r==16 and kind=='fine': break
            yield 'near'+str(r),spectrum(a.reshape(-1,r),1 if r==16 else 2)

def select(opts,idx):
    # Non-dominated states for a fixed public word cap.
    best={0:((0,0),[])}
    for vs in opts.values():
        temp={}
        for layout,t in vs.items():
            for w,(score,seq) in best.items():
                j=w+t.words
                if j>SPARE: continue
                v=(score[0]+t[idx],score[1]+t[3-idx])
                if j not in temp or v<temp[j][0]: temp[j]=(v,seq+[layout])
        best={}
        prev=None
        for j,key in sorted(temp.items()):
            if prev is None or key[0]<prev:
                best[j]=key
                prev=key[0]
    return dict(zip(opts,min(best.values())[1],strict=True))

for layer,slot in ((0,0),(1,23)):
    label=f'{layer}-{slot}'
    h={}
    for role,w in zip(data,(49+11*layer,63,64,60),strict=True):
        source=base/'causal-maverick/all/h100'/(('' if role=='low' else role+'-')+f'counts-{label}.bin')
        raw=source.read_bytes()
        a=np.frombuffer(raw,dtype='<u4').astype(np.int64)
        assert len(a)==U and a.sum()==w*L+(U*layer if role=='low' else 0)
        b=a[:len(data[role])].copy()
        b[0]+=a[len(b):].sum()
        h[role]=b
        seen([label,role,len(b),b.sum(),np.count_nonzero(b),b.max(),hashlib.sha256(raw).hexdigest()])
    N=sum(int(x.sum()) for x in h.values())
    assert (M+N-1).bit_length()==28 and M<L
    opts={}
    for role,branchname,l,u,kind in charts:
        assert branchname not in opts
        opts[branchname]=dict(variants(h[role][l:u],kind))
        for mode,t in opts[branchname].items(): choices([label,role,branchname,l,u,kind,mode,*t])
    if layer==0:
        policies={k:select(opts,idx) for k,idx in [('metadata',1),('terms',2)]}
        for r in (1,2,4,8,16):
            policies[f'near{r}']={n:(f'near{r}' if f'near{r}' in vs else 'near1') for n,vs in opts.items()}
        for k,plan in policies.items():
            for n,layout in plan.items(): sched([k,n,layout])
    for k,plan in policies.items():
        z=sum((opts[n][layout] for n,layout in plan.items()),zero)
        if k in ('metadata','terms'): assert z.words<=SPARE
        pp=16*28*32
        mav([label,k,M,N,28,pp,ceil(z.bits,8),pp+ceil(z.bits,8),SPARE-z.words,*z])
    print('typed',label,N,M,flush=True)

fields='digits partials packed images responses first recursive setup commitment_B payload_B catalog_B geometry'
catalog=table('catalog','case width vars polys source_B '+fields)
old={(int(z['width']),int(z['vars']),int(z['polys'])):[z[k] for k in fields.split()]
    for z in read(base/'plateau-plans/plans.csv')}
def plan(name,w,b,p):
    key=w,b,p
    if key not in old:
        out=subprocess.run([exe,*map(str,key)],text=True,capture_output=True,check=True,timeout=900)
        v,=csv.reader(out.stdout.splitlines())
        assert v[:4]==['trace','1',str(b),str(p)]
        old[key]=v[4:]
    v=old[key]
    assert len(v)==len(fields.split()) and int(v[0])==(p<<b)*int(v[-1].split('/')[5])
    catalog([name,w,b,p,2*(p<<b),*v])
    print('plan',name,w,b,p,flush=True)
for planes in (282,267,266): plan('plane'+str(planes),16,24,ceil(24*planes,16))
for f in files: f.flush()

for line in (base/'plateau-plans/sources.sha256').read_text().splitlines():
    sha,p=line.split()
    with (root/p).open('rb') as g: assert hashlib.file_digest(g,'sha256').hexdigest()==sha
ref={(z['case'],int(z['layer']),int(z['head'])):z for z in read(base/'attention/quotient.csv')}
windows={z['case']:z for z in read(base/'plateau-plans/windows.csv') if z['source_bits']=='10'}
lib=ct.CDLL(str(dll.resolve()))
arr=lambda t: np.ctypeslib.ndpointer(dtype=t,flags='C_CONTIGUOUS')
i32,i64=arr(np.int32),arr(np.int64)
lib.head.argtypes=[ct.c_int]*3+[i64,i64,i32,i32,i64]
lib.head.restype=None
qwen=table('qwen','case T width layout M N max depth product_B metadata_B subtotal_B all_words padded_planes full_planes one_plane_control '+ ' '.join(Cost._fields))
plans=set()
for name in sorted(windows):
    H=np.zeros(7*L,np.int32)
    for l,n,q,k,_,e,_ in public(root,name):
        T=1<<(n-1).bit_length()
        if not l: scratch=np.zeros(448*T*(T+1)//2//128,np.int32)
        for j in range(16):
            z=np.ascontiguousarray(clipped_dot(q[:,j],k[:,j//2].T))
            out=np.zeros(11,np.int64)
            lib.head(n,T,16*l+j,z,e,H,scratch,out)
            v=ref.pop((name,l,j))
            for i,key in enumerate('pairs nonzero zero_gap max_gap ge256 ge512'.split()):
                assert out[i]==int(v[key])
            assert out[10]==int(v['den_max'])
    counts=H[-L:]
    N=448*n*(n-1)//2
    assert counts.sum()==N==int(windows[name]['mass'])
    assert counts.max()==int(windows[name]['max'])
    assert np.count_nonzero(counts)==int(windows[name]['nonempty'])
    seen([name,'residual',L,N,np.count_nonzero(counts),counts.max(),hashlib.sha256(counts.tobytes()).hexdigest()])
    d=(N+L-1).bit_length()
    pp=16*d*(d+4)
    body=448*T*(T+1)//2
    for w in (10,16):
        full=ceil(body,L)+ceil((N+448*n).bit_length(),w)
        one=ceil(body,L)+1 if counts.max()<1<<w else 0
        for r in (1,2,4,8,16):
            for order in (['near'] if r==1 else ['near','far']):
                cost=linecost(counts,w,r,order)
                assert cost.words==L//r and cost.charts==L//((1<<w)*r)
                size=body+cost.words
                p=ceil(size,L)
                qwen([name,n,w,order+str(r),L,N,counts.max(),d,pp,ceil(cost.bits,8),
                    pp+ceil(cost.bits,8),size,p,full,one,*cost])
                if w==10: plans.update((p,full,one))
    print('Q10',name,N,int(counts.max()),flush=True)
    for f in files: f.flush()
assert not ref
for p in sorted(plans-{0}): plan('q10',10,20,p)
for f in files: f.close()
print('matched 4032 heads, 9 input sets and 3 public tuple digests',flush=True)
