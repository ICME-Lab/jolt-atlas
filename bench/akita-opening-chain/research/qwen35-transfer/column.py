"""I0625. Static integer scales for the trained value channels of layer zero."""
from pathlib import Path
import pyarrow.parquet as pq
def histories_with_test():
    streams=histories()
    tok=Tokenizer.from_file(str(work/'tokenizer.json'))
    files=[
        ('valid','204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c',range(16000,96000,20000)),
        ('wiki','5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91',range(16000,196000,30000)),
        ('math','ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59',(0,40000))]
    for k,(label,digest,starts) in enumerate(files):
        path=Path(sys.argv[4+k])
        verified(path,digest)
        data=pq.read_table(path).to_pydict()
        if label=='math':text=''.join(x+'\n'+y+'\n' for x,y in zip(data['question'],data['answer']))
        else:text=''.join(data['text'])
        ids=np.asarray(tok.encode(text,add_special_tokens=False).ids,dtype='<i8')
        for i,t in enumerate(starts):
            assert len(ids)>=t+T
            streams[label+str(i)]=(len(ids),ids[t:t+T])
    return streams
program0=Path(__file__).with_name('trained.py').read_text().split('\ndef head(')[0]
exec(program0.replace('cases=histories()', 'cases=histories_with_test()'))
# Use the previous grid search with the physical input M=512*s*R.
calc=script[script.index('def query('):script.index('def norm(')]
calc=calc.replace('t,gain,s,raw','t,gain,s,radius').replace('gain*B*int(s)','gain*512*int(s)*radius')
calc=calc.replace('if raw:assert Z-E <= V*(B*int(s)*4194336)**2','assert Z-E<=upper')
calc=calc.replace('m<=2**20','m<=2**23').replace('d<=2**36','d<=2**39')
assert 'assert Z-E<=upper' in calc
exec(calc)
budget=274341036032
upper=128*(budget*4097)**2
limits={896:136,768:185,512:417,256:1669,128:6679}
for radius,lim in limits.items():assert upper//(512*511*radius*4646000)**2==lim
policy0=[(int(r['bits']),int(r['window'])) for r in manifest('trained-policy') if r['scale']=='0']
seen={(r['history'],int(r['head']),int(r['bits']),int(r['window'])):r['digest'] for r in manifest('trained-heads')}
def inputs(ids):return emb[np.searchsorted(tokens,ids)]
peak=np.zeros((16,V))
for name,(_,ids) in cases.items():
    if name=='demo' or name.startswith('valid'):
        peak=np.maximum(peak,np.max(abs(prepare(inputs(ids))[2]),axis=0))
def max_scale(i,cost):
    def cost_at(G):
        f=np.ones(V,'<i8')
        for _ in range(6):f[peak[i]*(G*64//f)>0.8*4096]*=2
        fits=np.all(peak[i]*(G*64//f)<=0.8*4096) and f@f<=cost
        return fits,f
    lo,hi=0,1171
    while lo+1<hi:
        mid=(lo+hi)//2
        if cost_at(mid)[0]:lo=mid
        else:hi=mid
    assert lo>0 and cost_at(lo)[0] and (lo==1170 or not cost_at(hi)[0])
    return lo,cost_at(lo)[1]
plans,allocation=[],[]
for i,(b,w) in enumerate(policy0):
    one=np.ones(V,'<i8')
    d={'q10w9':(9,896,16,one),'previous':(w,896,(1<<b)//64,one)}
    common=max_scale(i,128)
    for radius,lim in limits.items():
        d['common'+str(radius)]=(w,radius,*common)
        d['columns'+str(radius)]=(w,radius,*max_scale(i,lim))
    for key,(W,r,G,f) in d.items():
        assert G*512*511*r<=budget and (512*511*r*4646000)**2*int(f@f)<=upper
        assert (G*64%f==0).all()
        allocation.append(dict(head=i,arm=key,window=W,radius=r,G=G,cost=f@f,
            changed=np.count_nonzero(f!=1),peak=peak[i].max(),min_scale=min(G*64//f),max_scale=max(G*64//f),
            multipliers=' '.join(map(str,f))))
    plans.append(d)
names=list(plans[0])
rows,summary,choice=[],[],[]
def calculate(name,i,k,q,v,mask,beta,g):
    target=standardized(causal(k,q,v,beta,g))
    e,s=clocks(g)
    j=np.floor(256*beta+.5).astype('<i8')
    h,a,D=np.ascontiguousarray(np.array(policy,'<i8')[j].T)
    ix=np.zeros(T,'<i8')
    K,Z,cache0,results={},{},{},{}
    for key,(W,r,G,f) in plans[i].items():
        spec=(W,r,G,f.tobytes())
        if spec in cache0:
            results[key],line=cache0[spec]
            rows.append(dict(line,arm=key))
            continue
        S=1<<((9-W)//2)
        scale=64*G//f
        rounded=np.floor(v*scale+.5).astype('<i8')
        val=np.clip(rounded,-4096,4096)
        if W not in K:K[W]=direction(k,S*h)
        if (W,r) not in Z:Z[W,r]=direction(q,np.full(T,r*S))
        assert np.all(np.sum(K[W]**2,1)<=(h*S)**2) and np.all(np.sum(Z[W,r]**2,1)<=(r*S)**2)
        lib.set_window(W)
        buf=np.empty((4,T,V),'<i8')
        lib.pairs(qp,False,gain,e,s,j,ix,val,K[W],Z[W,r],h,D,a,buf)
        u,y,m,l=buf
        assert np.array_equal((m+D[:,None]//2)//D[:,None],u)
        assert abs(u).max()<=16775167 and abs(m).max()<=316000000000000
        assert abs(l).max()<2**54 and f.max()<=64
        x=l*f
        # A direct columnwise conversion checks the unit change independently.
        physical=l.astype(float)/(512*s[:,None]*r*gain*scale)
        assert np.array_equal(physical,x.astype(float)/(512*s[:,None]*r*1024*G))
        table=[query(z,G,clock,r) for z,clock in zip(x,s)]
        H,d,mk,attempt,jumps,zero=map(np.asarray,zip(*table))
        result=H/2048.
        digest=sha(H.astype('<i8'))
        if key in ('q10w9','previous') and (name,i,10,9) in seen:
            b=10 if key=='q10w9' else policy0[i][0]
            assert digest==seen[name,i,b,W]
        direct=standardized(physical)
        error=result-direct
        assert np.max(np.sqrt(np.mean(error*error,axis=1)))<=1/4096+1/16384+1e-14
        line=dict(history=name,head=i,arm=key,clipped=np.count_nonzero(rounded!=val),
            max_code=abs(rounded).max(),max_U=abs(u).max(),max_m=abs(m).max(),max_x=abs(x).max(),
            band_max=mk.max(),raw=rms(val/scale-v),rounding=rms(error),post=rms(mask*(result-target)),
            post_ref=rms(mask*target),digest=digest)
        rows.append(line)
        results[key]=result
        cache0[spec]=(result,line)
    return target,results
for name,(n,ids) in cases.items():
    if name.startswith('valid'):continue
    x0=inputs(ids)
    drives=prepare(x0)
    mask0=drives[3]
    target=np.empty_like(mask0)
    arms={key:np.empty_like(mask0) for key in names}
    for i in range(16):
        target[:,i],res=calculate(name,i,*(np.ascontiguousarray(x[:,i]) for x in drives))
        for key in names:arms[key][:,i]=res[key]
        if name=='demo':
            opts=[key for key in names if key.startswith('columns') or key=='common896']
            choice.append(min(opts,key=lambda key:rms(mask0[:,i]*(target[:,i]-res[key]))))
    arms['fixed']=np.stack([arms[a][:,i] for i,a in enumerate(choice)],axis=1)
    def project(y):return (mask0*y).reshape(T,-1)@proj['out_proj.weight'].T
    y0=project(target)
    for key,x1 in arms.items():
        diff=project(x1)-y0
        selected=[r for r in rows[-16*len(names):] if r['arm']==(choice[r['head']] if key=='fixed' else key)]
        assert len(selected)==16
        summary.append(dict(history=name,arm=key,distinct=len(np.unique(ids)),ids=sha(ids),
            clipped=sum(r['clipped'] for r in selected),norm=rms(x1-target),post=rms(mask0*(x1-target)),
            output=rms(diff),ref_out=rms(y0),ref_res=rms(x0+y0),output_rel=rms(diff)/rms(y0),
            residual_rel=rms(diff)/rms(x0+y0),max_abs=abs(diff).max()))
    print(name,*(f"{r['arm']} {r['residual_rel']:.6f}" for r in summary if r['history']==name),flush=True)
assert len(rows)==12*16*12 and len(summary)==12*13
for d in allocation:d['selected']=int(choice[d['head']]==d['arm'])
write('column-plan',allocation)
write('column-heads',rows)
write('column-summary',summary)
