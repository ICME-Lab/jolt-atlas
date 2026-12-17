"""I0612. Counterfactuals on the four registered 128-channel clocks."""
from pathlib import Path
script=Path(__file__).with_name('query.py').read_text()
setup=script[:script.index('def measure(')]
# Feed fractional gates or externally fixed innovations to the same floating bank.
extra=r'''
realfn=cpp[cpp.index('extern "C" void real'):cpp.index('I rnd(')]
extra=realfn.replace('void real(', 'void fractional(').replace('const I* gate','const double* gate')
extra+=realfn.replace('void real(', 'void fixed(').replace('const I* gate','const double* gate').replace('U[u]=(gate[t]/256.)*(s[t]*val[u]-x[j]/512.);','U[u]=gate[u]+0*val[u];')
cpp+=extra
'''
setup=setup.replace('def query(t,gain,s,raw):','def query(t,gain,s,raw,scale=1):')
setup=setup.replace('128*1024*gain*B*int(s)','128*1024*gain*B*int(s)*scale')
setup=setup.replace('B*int(s)*4194336','B*int(s)*4194336*scale')
setup=setup.replace('m<=2**20','m<=2**23').replace('d<=2**36','d<=2**39')
exec(setup.replace("exec(previous[:previous.index('mapping={}')]",
    """exec(previous[:previous.index('mapping={}')].replace("src.write_text(cpp)",extra+"\\nsrc.write_text(cpp)")"""))
for fn in (lib.fractional,lib.fixed):
    fn.argtypes=[ct.c_int,p,p,q,p,p,q,q,q,q]
    fn.restype=None
baseq={(r['clock'],r['pattern'],int(r['gain'])):r['digest']
       for r in read('qwen35-transfer/query.csv') if r['arm']=='direct'}
def measure(label,pattern,coord,e,s,j,ix,v,k,q,Q,Y):
    h,a,D=np.ascontiguousarray(np.array(policy,'<i8')[j].T)
    K=direction(k,h)
    key=K/np.maximum(h[:,None],1)
    beta=512*a*h*h/D
    assert beta.min()>=0 and beta.max()<=1
    def output(fn,gate,k0,q0):
        u,y=np.empty((2,T,V),float)
        fn(coord,e,s,gate,ix,v,k0,q0,u,y)
        return y
    actual=norm(Y)
    policy_out=norm(output(lib.fractional,256*beta,k,q))
    key_out=norm(output(lib.fractional,256*beta,key,q))
    for gain in (8,16):
        baseline=None
        for scale in (1,2,4,8):
            R=128*scale
            Q1=direction(q,np.full(T,R))
            assert ((Q1*Q1).sum(axis=1)<=R*R).all()
            buf=np.empty((4,T,V),'<i8')
            lib.pairs(qp,coord,gain,e,s,j,ix,v,K,Q1,h,D,a,buf)
            u,y,m,l=buf
            if scale==1:
                assert np.array_equal(Q1,Q)
                assert hashlib.sha256(buf[:2]).hexdigest()==ref[label,pattern,gain]
                baseline=u.copy(),m.copy()
                oracle=norm(output(lib.fixed,u/gain,K.astype(float),q))
            assert np.array_equal(baseline[0],u) and np.array_equal(baseline[1],m)
            assert np.array_equal((a[:,None]*m+D[:,None]//2)//D[:,None],u)
            assert np.array_equal(output(lib.fixed,u/gain,K.astype(float),Q1/R),
                                  l/(gain*scale*B*s[:,None]))
            raw=norm(l/(gain*scale*B*s[:,None]))
            table=[query(t,gain,clock,True,scale) for t,clock in zip(l,s)]
            H,d,mk,attempt,changes,zero=map(np.asarray,zip(*table))
            result=H/2048.
            digest=hashlib.sha256(H.astype('<i8')).hexdigest()
            if scale==1:assert digest==baseq[label,pattern,gain]
            assert np.max(np.sqrt(np.mean((result-raw)**2,axis=1)))<=1/4096+1/16384+1e-14
            rows.append(dict(clock=label,pattern=pattern,gain=gain,radius=R,
                gate=rms(policy_out-actual),key=rms(key_out-policy_out),innovation=rms(oracle-key_out),
                feedback=rms(oracle-actual),query=rms(raw-oracle),rounding=rms(result-raw),
                read=rms(result-oracle),total=rms(result-actual),max_word=abs(H).max(),
                max_band=mk.max(),second=attempt.sum(),jumps=changes.max(),zero=zero.sum(),digest=digest))
    print(label,pattern,flush=True)
exec(previous[previous.index("exec(hist[hist.index('def build("):previous.index("    write('cases',rows)")])
assert len(rows)==256
write('ablation',rows)
summary=[]
for pattern,gain,radius in sorted(set((r['pattern'],r['gain'],r['radius']) for r in rows)):
    group=[r for r in rows if (r['pattern'],r['gain'],r['radius'])==(pattern,gain,radius)]
    assert len(group)==4
    line=dict(pattern=pattern,gain=gain,radius=radius)
    for f in ('gate','key','innovation','feedback','query','rounding','read','total'):
        line[f]=rms(np.array([r[f] for r in group]))
    summary.append(line)
write('ablation-summary',summary)
