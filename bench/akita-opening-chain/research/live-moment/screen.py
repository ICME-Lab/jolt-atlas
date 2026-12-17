"""I0555. Test the whole-head screens against the I0554 causal replay."""
from pathlib import Path
source=(Path(__file__).resolve().parents[1]/'prime-clock/screen.py').read_text()
exec(source[:source.index('arms=[')].replace("results/prime-clock","results/live-moment"))
def data(file):
    return list(csv.DictReader((out.parent/'prime-clock'/file).with_suffix('.csv').open()))
prior_rows={(r['clock'],r['pattern'],int(r['gain']),r['arm']):r for r in data('cases')}
policy=data('policy')
arms=sorted(set(x['arm'] for x in policy))
mapping={a:np.array([[int(x[k]) for k in ('h','a','p')] for x in policy if x['arm']==a],'<i8') for a in arms}
def ceilroot(x):
    return 0 if x==0 else math.isqrt(int(x)-1)+1
def radius(e,x):
    # squared live coefficient weight. 2^18 * T * 256^2 < 2^47.
    ans=[]
    i=w=0
    for t in range(T):
        if t and e[t]>e[t-1]:
            while i<t and e[t]>e[i]+9:
                w-=int(x[i])<<(2*(9+int(e[i]-e[t-1])))
                i+=1
            shift=2*int(e[t]-e[t-1])
            assert w>=0 and w%(1<<shift)==0
            w>>=shift
        w+=int(x[t])<<18
        ans.append(w)
    return ans
def measure(label,pattern,coord,e,s,j,ix,v,k,q,Q,Y):
    assert (abs(v)<=4096).all() and ((Q*Q).sum(1)<=128**2).all()
    vs=(v*v).sum(1).cumsum()
    times=np.arange(T,dtype='<i8')
    stats={'whole':np.full(T,T),'quarter':(1+times//1024)*1024,
           'block':(1+times//64)*64,'prefix':times+1}
    for arm in arms:
        h,a,D=np.ascontiguousarray(mapping[arm][j].T)
        K=direction(k,h)
        assert np.all((K*K).sum(1)<=h*h)
        live=radius(e,h*h)
        for gain in (1,16):
            buf=np.empty((4,T,V),'<i8')
            lib.pairs(8380861,coord,gain,e,s,j,ix,v,K,Q,h,D,a,buf)
            u,y,m,l=buf
            ref=prior_rows[label,pattern,gain,arm]
            digest=hashlib.sha256(buf[:2]).hexdigest()
            assert ref['digest']==digest
            screen=np.empty((T,4),'<i8')
            lib.screen(e,s,gain,h,buf,screen)
            d,old,local,_=screen.T
            assert d.max()<1<<31 and old.sum()==int(ref['global_fail']) and local.sum()==int(ref['local_fail'])
            zero=(l==0).all(1)
            us=int(np.sum(u*u,dtype=np.uint64))
            assert abs(u).max()<=204800000 and us==sum(map(int,(u*u).sum(1)))<=9223512774880002048
            room=d*((1<<32)-7)
            M=B*s
            fail={'initial':old}
            fail['state']=M*((ceilroot((2*gain*4096+1)**2*T*V)+1)//2)>room
            for name,rows_used in stats.items():
                # Upper round both norms independently. Each product fits a signed word.
                x=np.array([ceilroot(vs[t-1]) for t in rows_used],'<i8')
                z=np.array([ceilroot(t*V) for t in rows_used],'<i8')
                cap=M*(gain*x+(z+1)//2)
                fail[name]=cap>room
                assert (np.abs(l).max(1)<=cap).all()
            capu=np.array([128*ceilroot(us*wt) for wt in live],dtype=object)
            fail['innov']=capu>room.astype(object)
            fail['local']=local
            fail['both']=fail['whole']&fail['innov']
            fail['all']=fail['whole']&local
            summary=dict(clock=label,pattern=pattern,gain=gain,arm=arm,
                         rows=T,zero=int(zero.sum()),energy_v=int(vs[-1]),energy_u=us,dmin=int(min(d)))
            for name,masks in fail.items():
                summary[name]=int(masks.sum())
                summary[name+'_nz']=int((masks&~zero).sum())
            results.append(summary)
            for t in np.flatnonzero((fail['all']|local|fail['whole'])&(~zero|(local==1))):
                miss.append(dict(clock=label,pattern=pattern,gain=gain,arm=arm,t=t,j=j[t],e=e[t],s=s[t],
                     d=d[t],lmax=abs(l[t]).max(),zero=int(zero[t]),value=int(fail['whole'][t]),
                     local=int(local[t]),innov=int(fail['innov'][t]),prefix=int(fail['prefix'][t])))
    print(label,pattern,len(results),len(miss),flush=True)
exec(hist[hist.index('def build('):hist.index('    for side in (0,1,16')]+
     '    measure(label,pattern,coord,e,s,j,ix,v,k,q,Q,Y)\n')
results,miss=[],[]
for x,label in enumerate(('slow','mid','unit','jump')):
    for ptn in ('half','varied','weak','hard','independent','aligned','low','tiny'):
        build(label,ptn,x+406270)
    write('moments',results)
assert len(results)==384 and sum(x['rows'] for x in results)==1572864
write('exceptions',miss)
total=[]
for arm in arms+['all']:
    subset=[x for x in results if x['arm']==arm or arm=='all']
    r=dict(arm=arm,count=len(subset))
    for key in list(subset[0])[4:]:
        vals=[x[key] for x in subset]
        r[key]=min(vals) if key=='dmin' else max(vals) if key.startswith('energy_') else sum(vals)
    total.append(r)
write('total',total)
print(total[-1])
