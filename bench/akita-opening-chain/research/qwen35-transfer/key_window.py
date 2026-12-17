"""I0623. Fixed drives, finite exponent windows and finer integer keys."""
from pathlib import Path
if not __debug__:raise RuntimeError('enable assertions')
script=Path(__file__).with_name('query.py').read_text()
setup=script[:script.index('def measure(')]
# The original floating bank charges every new write at 512 regardless of
# cutoff. Only the integer bank changes the write coefficient to 2^W.
extra=r'''
cpp=cpp.replace('V=128,N=4096,W=9;', 'V=128,N=4096; static int W=9; extern "C" void set_window(int w){W=w;}')
cpp=cpp.replace('if(gap>W){','assert(gap<30); if(W>=0 && gap>W){')
cpp=cpp.replace('for(;left<t && e[t]-e[left]>W;', 'for(;W>=0 && left<t && e[t]-e[left]>W;')
cpp=cpp.replace('bank[i]/=d;', '{if(W>=0 && !std::is_floating_point_v<A>)assert(I(bank[i])%I(d)==0);bank[i]/=d;}')
cpp=cpp.replace('-A(1<<f),coord?', '-A(1<<(std::is_floating_point_v<A>?f+9-W:f)),coord?')
cpp='#include <type_traits>\n'+cpp
cpp=cpp.replace('q[j]*512;', 'q[j]*(1<<W);').replace('I(512),p);','I(1<<W),p);')
assert 'q[j]*(1<<W);' in cpp and 'I(1<<W),p);' in cpp
'''
setup=setup.replace('128*1024*gain*B*int(s)','128*1024*gain*B*int(s)*7')
setup=setup.replace('B*int(s)*4194336','B*int(s)*4646000*7')
setup=setup.replace('m<=2**20','m<=2**23').replace('d<=2**36','d<=2**39')
exec(setup.replace("exec(previous[:previous.index('mapping={}')]",
    """exec(previous[:previous.index('mapping={}')].replace("src.write_text(cpp)",extra+"\\nsrc.write_text(cpp)")"""))
lib.set_window.argtypes=[ct.c_int]
lib.set_window.restype=None
R=896
def measure(label,pattern,coord,e,s,j,ix,v,k,q,Q,Y):
    h,a,D=np.ascontiguousarray(np.array(policy,'<i8')[j].T)
    assert np.all(a==1) and np.all((D>=26213917)&(D<=33420000)&(D>=512*h*h))
    assert np.max(abs(v))<=4096 and 257<=min(s)<=max(s)<=511
    def real(W):
        u,y=np.empty((2,T,V),float)
        lib.set_window(W)
        lib.real(coord,e,s,j,ix,v,k,q,u,y)
        for t in [0,23,99,1023,T-1]:
            # Rebuild the sampled read from the realized writes with the
            # original 512 transfer factor cancelled on both sides.
            age=e[t]-e[:t+1]
            weights=np.ldexp(k[:t+1]@q[t],-age)
            if W>=0:weights[age>W]=0
            direct=weights@u[:t+1]/s[t]
            assert np.allclose(direct,y[t],atol=1e-8,rtol=1e-9),(label,pattern,W,t)
        return norm(y)
    def solve(W,K,Z,gain):
        lib.set_window(W)
        buf=np.empty((4,T,V),'<i8')
        lib.pairs(qp,coord,gain,e,s,j,ix,v,K,Z,h,D,a,buf)
        u,y,m,l=buf
        assert np.array_equal((m+D[:,None]//2)//D[:,None],u)
        assert abs(u).max()<=16775167 and abs(m).max()<=316000000000000
        return buf
    full=real(-1)
    assert np.array_equal(real(9),norm(Y))
    k0=direction(k,h)
    q0=direction(q,np.full(T,R))
    for gain in (8,16):
        buf=solve(9,k0,Q,gain)
        assert hashlib.sha256(buf[:2]).hexdigest()==ref[label,pattern,gain]
    if label=='slow':assert np.array_equal(full,norm(Y))
    for W,S in [(9,1),(7,2),(5,4)]:
        trunc=real(W)
        fine=direction(k,S*h)
        z=direction(q,np.full(T,S*R))
        assert np.all(np.sum(fine**2,axis=1)<=(S*h)**2) and np.all(np.sum(z*z,1)<=(S*R)**2)
        width=np.arange(T)+1-np.searchsorted(e,e-W)
        for gain in (8,16):
            modes={'held':(S*k0,S*q0)}
            if S>1:modes.update(key=(fine,S*q0),both=(fine,z))
            previous=None
            for name,(K,Z) in modes.items():
                u,y,m,l=solve(W,K,Z,gain)
                if name=='key':unew=u.copy()
                if name=='both':assert np.array_equal(unew,u)
                digest=hashlib.sha256(u.tobytes()+l.tobytes()).hexdigest()
                if W==9:control[gain]=digest
                if name=='held' and width[-1]==T:assert control[gain]==digest
                raw=norm(l/(gain*7*B*s[:,None]))
                table=[query(t,gain,clock,True) for t,clock in zip(l,s)]
                H,d,mk,attempt,changes,zero=map(np.asarray,zip(*table))
                result=H/2048.
                assert np.max(np.sqrt(np.mean((result-raw)**2,axis=1)))<=1/4096+1/16384+1e-14
                rows.append(dict(clock=label,pattern=pattern,gain=gain,window=W,scale=S,arm=name,
                   key_max=abs(K).max(),query_max=abs(Z).max(),max_U=abs(u).max(),max_m=abs(m).max(),max_l=abs(l).max(),
                   direct_max=abs(H).max(),max_band=mk.max(),max_jumps=changes.max(),zero=zero.sum(),
                   mean_live=width.mean(),peak_live=width.max(),base=rms(norm(Y)-full),expiration=rms(trunc-full),
                   against_truncated=rms(result-trunc),against_old=rms(result-norm(Y)),total=rms(result-full),
                   rounding=rms(result-raw),step=rms(result-previous) if previous is not None else 0.,
                   digest=digest,output=hashlib.sha256(H.astype('<i8')).hexdigest()))
                previous=result
    lib.set_window(9)
    print(label,pattern,flush=True)
control={}
exec(previous[previous.index("exec(hist[hist.index('def build("):previous.index("    write('cases',rows)")])
assert len(rows)==448
write('key-window',rows)
summary=[]
for pattern,gain,w,arm in sorted(set((r['pattern'],r['gain'],r['window'],r['arm']) for r in rows)):
    group=[r for r in rows if (r['pattern'],r['gain'],r['window'],r['arm'])==(pattern,gain,w,arm)]
    assert len(group)==4
    line=dict(pattern=pattern,gain=gain,window=w,arm=arm)
    for f in ('base','expiration','against_truncated','against_old','rounding','step','total'):
        line[f]=rms(np.array([r[f] for r in group]))
    summary.append(line)
write('key-window-summary',summary)
