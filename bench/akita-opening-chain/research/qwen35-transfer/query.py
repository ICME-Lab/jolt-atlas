"""I0609. Compare two reads of each identical approximate state at Q10 V scale."""
from pathlib import Path
src = Path(__file__).resolve().parents[1] / 'prime-clock/screen.py'
previous = src.read_text()
exec(previous[:previous.index('mapping={}')].replace('results/prime-clock','results/qwen35-transfer'))
def read(path):
    with (out.parent/path).open() as f:
        return list(csv.DictReader(f))
def line(r):return tuple(int(r[k]) for k in ('h','a','p'))
policy=[line(r) for r in read('prime-clock/policy.csv') if r['arm']=='wide_joint']
for r in read('raised-clock/retuned.csv'):policy[int(r['j'])]=line(r)
ref={(r['clock'],r['pattern'],int(r['gain'])):r['digest']
     for r in read('raised-clock/cases.csv') if r['arm']=='tight'}
assert len(ref)==64 and len(policy)==257
A=128*2048**2
def query(t,gain,s,raw):
    physical=128*1024*gain*B*int(s)
    E=(physical**2+500000)//1000000
    x=t.tolist()
    Z=sum(z*z for z in x)+E
    if raw:assert Z-E <= V*(B*int(s)*4194336)**2
    threshold=math.isqrt((Z-1)//(A+32))+1
    m=1<<((threshold-1)//B).bit_length()
    assert 2<=m<=2**20
    c=max((threshold-B+m-2)//(m-1),(32768*m-B+m-2)//(m-1)+1)
    def score(d):
        h=[(z+d//2)//d for z in x]
        return Z-d*d*A-sum((v-d*w)**2 for v,w in zip(x,h)), h
    for attempt in range(2):
        d=B+c*(m-1)
        a=32768*m if c==(32768*m-B+m-2)//(m-1)+1 else d-m+1
        u,h=score(d)
        if u<=0:break
        if c==B:
            m*=2
            c=(32768*m-B+m-2)//(m-1)+1
        else:c+=1
    p,w=score(a)
    assert p>0>=u and d<=2**36 and max(map(abs,h))<32768
    jumps=[abs(i-j) for i,j in zip(w,h)]
    assert max(jumps)<=4
    return h,d,m.bit_length()-1,attempt,sum(i>0 for i in jumps),sum(z*z for z in x)==0

def norm(x):
    return x*np.sqrt(V/(np.sum(x*x,axis=1)+(128*1024/1000)**2))[:,None]

def measure(label,pattern,coord,e,s,j,ix,v,k,q,Q,Y):
    h,a,D=np.ascontiguousarray(np.array(policy,'<i8')[j].T)
    K=direction(k,h)
    assert np.all((K*K).sum(1)<=h*h) and np.all((Q*Q).sum(1)<=128**2)
    for gain in (8,16):
        buf=np.empty((4,T,V),'<i8')
        lib.pairs(qp,coord,gain,e,s,j,ix,v,K,Q,h,D,a,buf)
        u,y,m,l=buf
        assert np.array_equal((l+qp//2)//qp,y)
        assert np.array_equal((m+D[:,None]//2)//D[:,None],u)
        assert hashlib.sha256(buf[:2]).hexdigest()==ref[label,pattern,gain]
        actual=norm(Y)
        target=norm(l/(gain*B*s[:,None]))
        codes=[]
        for arm,x in [('direct',l),('reconstructed',y*qp)]:
            ref0=norm(x/(gain*B*s[:,None]))
            data=[query(t,gain,clock,arm=='direct') for t,clock in zip(x,s)]
            H,d,mk,extra,jumps,zero=map(np.asarray,zip(*data))
            phys=H/2048.
            codes.append(phys)
            err=np.sqrt(np.mean((phys-ref0)**2,axis=1))
            assert np.max(err)<=1/4096+1/16384+1e-14
            rows.append(dict(clock=label,pattern=pattern,gain=gain,arm=arm,
                d_low=d.min(),d_high=d.max(),band_low=mk.min(),band_high=mk.max(),
                second=extra.sum(),max_jumps=jumps.max(),jumps=jumps.sum(),zeros=zero.sum(),
                word=abs(H).max(),rounding=rms(phys-ref0),rounding_max=err.max(),
                read=rms(phys-target),recurrence=rms(target-actual),total=rms(phys-actual),
                isolated=rms(ref0-target),digest=hashlib.sha256(H.astype('<i8')).hexdigest()))
        for row in rows[-2:]:
            row.update(changed=np.count_nonzero(codes[0]!=codes[1]),
                       separation=rms(codes[0]-codes[1]))
    print(label,pattern,flush=True)
exec(previous[previous.index("exec(hist[hist.index('def build("):previous.index("    write('cases',rows)")])
assert len(rows)==128
write('query',rows)
summary=[]
for pattern,gain in sorted(set((r['pattern'],r['gain']) for r in rows)):
    rr=[x for x in rows if (x['pattern'],x['gain'])==(pattern,gain)]
    r=dict(pattern=pattern,gain=gain)
    for arm in ('direct','reconstructed'):
        case=[x for x in rr if x['arm']==arm]
        assert len(case)==4
        for key in ('rounding','read','isolated','total','separation','recurrence'):
            r[arm+'_'+key]=math.sqrt(sum(x[key]**2 for x in case)/len(case))
    summary.append(r)
write('query-summary',summary)
