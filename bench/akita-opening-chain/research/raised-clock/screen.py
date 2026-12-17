"""I0557. Retune only the high primes. Measure both gains at fixed scale."""
from pathlib import Path
source=(Path(__file__).resolve().parents[1]/'prime-clock/screen.py').read_text()
exec(source[:source.index('mapping={}')].replace('results/prime-clock','results/raised-clock'))
def read_clock(f):return list(csv.DictReader((out.parent/'prime-clock'/(f+'.csv')).open()))
ref={(x['clock'],x['pattern']):x for x in read_clock('cases') if x['gain']=='16' and x['arm']=='wide_joint'}
wide=[tuple(int(r[k]) for k in ('h','a','p')) for r in read_clock('policy') if r['arm']=='wide_joint']
assert len(wide)==257
options[512]=[p for p in options[512] if p<=33420000]
tight=[row if row[2]<=33420000 else select(j,'wide_joint') for j,row in enumerate(wide)]
moved=[j for j in range(257) if wide[j]!=tight[j]]
assert moved==[0,113,120,149,171,222]
policy=[]
for j in moved:
    h,a,v=tight[j]
    policy.append(dict(j=j,h=h,a=a,p=v,c=(v-B)//511,root=pow(2,(v-1)//4,v),
                 absolute=512*h*h/v-j/256))
write('retuned',policy)
assert all(a==1 and 512*h*h<=p and p>=26213917 and p<=33420000 for h,a,p in tight)
M=B*511
for gain in (8,16):
    X=64*(4096*gain)+32
    # Sufficient lift condition for the retuned policy.
    assert 102*(2*(X+4096*gain)*M+33420000)+33420000*4097*134479359 < (1<<64)-59
    assert (X*M+qp//2)//qp <4096*(256*gain)-2048
    assert ((X+4096*gain)*M+7400000)//14800000<4096*(256*gain)-2048
exec(source[source.index('def normalized('):source.index('def measure(')])
def measure(label,pattern,coord,e,s,j,ix,v,k,q,Q,Y):
    for arm,policy in [('wide',wide),('tight',tight)]:
        h,a,D=np.ascontiguousarray(np.array(policy,'<i8')[j].T)
        K=direction(k,h)
        assert np.all((K*K).sum(1)<=h*h)
        for gain in (16,8):
            buf=np.empty((4,T,V),'<i8')
            lib.pairs(qp,coord,gain,e,s,j,ix,v,K,Q,h,D,a,buf)
            u,y,m,l=buf
            assert np.array_equal((m+D[:,None]//2)//D[:,None],u)
            assert np.array_equal((l+qp//2)//qp,y)
            digest=hashlib.sha256(buf[:2]).hexdigest()
            if arm=='wide' and gain==16:assert digest==ref[label,pattern]['digest']
            r=dict(clock=label,pattern=pattern,arm=arm,gain=gain,entries=u.size)
            for key,x in [('u',u),('y',y)]:
                hi=(x+2048)//4096
                lo=x-4096*hi
                r['max_'+key]=int(abs(x).max())
                r['high_'+key]=int(abs(hi).max())
                assert -2048<=lo.min()<=lo.max()<2048 and -256*gain<=hi.min()<=hi.max()<256*gain
            raw=l/(gain*B*s[:,None])
            z=y*qp/(gain*B*s[:,None])
            r.update(err=rms(z-Y),raw=rms(raw-Y),isolated=rms(z-raw),
                angular=rms(normalized(z)-normalized(Y))*math.sqrt(V),
                raw_angular=rms(normalized(raw)-normalized(Y))*math.sqrt(V),
                peak=float(abs(z-Y).max()),digest=digest)
            rows.append(r)
    print(len(rows),label,pattern,flush=True)
exec(source[source.index("exec(hist[hist.index('def build("):source.index("    write('cases',rows)")])
write('cases',rows)
assert len(rows)==128
summary=[]
for key in sorted(set((r['pattern'],r['arm'],r['gain']) for r in rows)):
    rr=[x for x in rows if (x['pattern'],x['arm'],x['gain'])==key]
    assert len(rr)==4
    t=dict(zip(('pattern','arm','gain'),key))
    for k in ('err','raw','isolated','angular','raw_angular'):t[k]=rms(np.array([r[k] for r in rr]))
    for k in ('peak','max_u','max_y','high_u','high_y'):t[k]=max(r[k] for r in rr)
    summary.append(t)
write('summary',summary)
print(moved,max(abs(x['absolute']) for x in policy))
