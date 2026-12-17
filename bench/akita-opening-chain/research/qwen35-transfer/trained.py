"""I0624. Text layer zero with FP64 projections and a quantized causal core."""
from pathlib import Path
import json,time,urllib.request
from concurrent.futures import ThreadPoolExecutor
from tokenizers import Tokenizer

patch=r'''
cpp=cpp.replace('N=4096;', 'N=1024;')
cpp=cpp.replace('assert(gap<30);', 'if(W<0){assert(gap<2147483648LL);for(int i=0;i<V*V;++i)bank[i]=A(std::ldexp(double(bank[i]),-int(gap)));return;}')
assert 'N=1024;' in cpp and 'std::ldexp' in cpp
'''
program=Path(__file__).with_name('key_window.py').read_text().split('\ndef measure(')[0]
exec(program.replace('exec(setup.replace','extra+=patch\nexec(setup.replace'))
T=1024
model='Qwen3.5-0.8B'
cache=work.parent/'ffn'
def sha(x):return hashlib.sha256(x).hexdigest()
def manifest(name):
    with (out/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def verified(path,digest):
    data=path.read_bytes()
    assert sha(data)==digest,path
    return data
meta=work.parent/'metadata'
if not meta.is_dir():meta=work.parent
for row in manifest('sources'):
    if row['name'] in ('qwen3_5.py',model+'.json'):
        content=verified(meta/row['name'],row['sha256'])
        if row['name'].endswith('json'):cfg=json.loads(content)['text_config']
assert (cfg['layer_types'][0],cfg['hidden_act'],cfg['rms_norm_eps'])==('linear_attention','silu',1e-6)
assert (cfg['hidden_size'],cfg['linear_num_key_heads'],cfg['linear_num_value_heads'])==(1024,16,16)
assert (cfg['linear_key_head_dim'],cfg['linear_value_head_dim'],cfg['linear_conv_kernel_dim'])==(V,V,4)
r=next(r for r in manifest('ranges') if r['model']==model and r['tensor']=='header_prefix')
rev=r['revision']
assert rev=='2fc06364715b967f1860aea9cf38778875588b17'
prefix=verified(cache/f"{rev}-{r['shard']}-0-262144.bin",r['sha256'])
origin=8+int.from_bytes(prefix[:8],'little')
header=json.loads(prefix[8:origin])
stem='model.language_model.layers.0.'
def offsets(name):
    return tuple(origin+i for i in header[stem+name]['data_offsets'])
lo=offsets('input_layernorm.weight')[0]
hi=offsets('linear_attn.out_proj.weight')[1]
assert (lo,hi)==(508629576,529717864)
blocks=[x for x in manifest('cover-ranges') if x['model']==model]
url=blocks[0]['url']
assert rev in url and url.endswith(r['shard'])
def fetch(spec):
    name,link,left,right=spec
    path=work/name
    if not path.exists():
        for i in range(4):
            try:
                request=urllib.request.Request(link+('','?download=true')[i%2],headers={'Accept-Encoding':'identity'})
                if right:request.add_header('Range',f'bytes={left}-{right-1}')
                with urllib.request.urlopen(request,timeout=90) as f:
                    if right:assert f.status==206 and f.headers['Content-Range'].startswith(f'bytes {left}-{right-1}/')
                    else:assert f.status==200
                    data=f.read(32000001)
                if right:assert len(data)==right-left
                else:assert len(data)<=32000000 and 'model' in json.loads(data)
                path.write_bytes(data)
                break
            except Exception:
                if i==3:raise
                time.sleep(2**i)
    data=path.read_bytes()
    if right:assert len(data)==right-left
    return dict(name=name,url=link,start=left,stop=left+len(data),sha256=sha(data))
with ThreadPoolExecutor(2) as pool:
    sources=list(pool.map(fetch,[('layer.bf16',url,lo,hi),('tokenizer.json',url.rsplit('/',1)[0]+'/tokenizer.json',0,0)]))
if (out/'trained-sources.csv').exists():
    assert [s['sha256'] for s in sources]==[s['sha256'] for s in manifest('trained-sources')]
write('trained-sources',sources)
layer=(work/'layer.bf16').read_bytes()
def bf(u):return (u.astype('<u4')<<16).view('<f4').astype(float)
def weight(name):
    spec=header[stem+name]
    a,b=offsets(name)
    if spec['dtype']=='F32':
        assert b<=len(prefix)
        x=np.frombuffer(prefix[a:b],'<f4').astype(float)
    else:
        assert spec['dtype']=='BF16' and lo<=a<b<=hi
        x=bf(np.frombuffer(layer[a-lo:b-lo],'<u2'))
    assert np.isfinite(x).all()
    return x.reshape(spec['shape'])
inp=1+weight('input_layernorm.weight')
proj={n:weight('linear_attn.'+n) for n in ('A_log','norm.weight','conv1d.weight','dt_bias',
    'in_proj_a.weight','in_proj_b.weight','in_proj_qkv.weight','in_proj_z.weight','out_proj.weight')}
def histories():
    tok=Tokenizer.from_file(str(work/'tokenizer.json'))
    old=Tokenizer.from_file(str(Path(sys.argv[2])/'tokenizer.json'))
    req=json.loads(verified(Path(sys.argv[3]),'2cb5ffd04633066525d4d11931adcc1bd304054a32ebfcbc660fbbd7cbd662f1'))
    texts=dict(demo=old.decode(req['prompt']+req['response'],skip_special_tokens=True),
        sums=''.join(f'第{i}問　赤い玉が{7*i%103}個あり、青い玉を{5*i%31}個加えます。合計は{7*i%103+5*i%31}個です。\n' for i in range(1,151)),
        code=''.join(f'def dot_{i}(x, y):\n    return sum(a*b for a, b in zip(x, y)) % {2*i+1}\n\n' for i in range(1,151)),
        loop='The quick brown fox jumps over the lazy dog.\n')
    ans={}
    for name,t in texts.items():
        raw=tok.encode(t,add_special_tokens=False).ids
        ans[name]=(len(raw),np.resize(np.asarray(raw,dtype='<i8'),T))
    return ans
cases=histories()
tokens=np.unique(np.concatenate([ids for _,ids in cases.values()]))
emb=np.empty((len(tokens),1024))
first=0
for b in blocks:
    assert int(b['first'])==first
    stop=first+int(b['rows'])
    path=cache/'embedding'/f"{model}-{b['offset']}-{b['stop']}.bf16"
    mat=np.frombuffer(verified(path,b['sha256']),'<u2').reshape(stop-first,1024)
    idx=np.flatnonzero((first<=tokens)&(tokens<stop))
    emb[idx]=bf(mat[tokens[idx]-first])
    first=stop
assert first==cfg['vocab_size'] and tokens.min()>=0 and tokens.max()<first
def silu(x):return x*np.exp(-np.logaddexp(0.,-x))
def l2(x):return x/np.sqrt(np.sum(x*x,axis=2,keepdims=True)+1e-6)
def prepare(x):
    z=x/np.sqrt(np.mean(x*x,axis=1,keepdims=True)+1e-6)*inp
    def projx(n):return z@proj['in_proj_'+n+'.weight'].T
    padded=np.pad(projx('qkv'),((3,0),(0,0)))
    w=proj['conv1d.weight'][:,0,:]
    y=sum(padded[j:j+T]*w[:,j] for j in range(4))
    for t in (0,1,3,T-1):
        assert np.allclose(y[t],np.sum(w*padded[t:t+4].T,axis=1),atol=1e-13,rtol=1e-13)
    q,k,v=silu(y).reshape(T,3,16,V).transpose(1,0,2,3)
    mask=silu(projx('z').reshape(T,16,V))*proj['norm.weight']
    beta=np.exp(-np.logaddexp(0.,-projx('b')))
    g=-np.exp(proj['A_log'])*np.logaddexp(0.,projx('a')+proj['dt_bias'])
    return l2(k),l2(q),v,mask,beta,g

bits_list=(10,9,8)
settings=((9,1),(7,2),(5,4))
all_arms=[(b,w) for b in bits_list for w,_ in settings]
gain=16
checks=(0,1,6,127,511,T-1)
def standardized(y):return y/np.sqrt(np.mean(y*y,axis=1,keepdims=True)+128e-6)
def causal(k,q,v,beta,g):
    bank=np.zeros((V,V))
    y,u=np.empty((2,T,V))
    decay=np.exp(g)
    for t in range(T):
        bank*=decay[t]
        u[t]=(v[t]-k[t]@bank)*beta[t]
        bank+=k[t,:,None]*u[t]
        y[t]=q[t]@bank
    for t in checks:
        f=np.exp(np.cumsum(g[t:0:-1]))[::-1] if t else np.empty(0)
        before=(f*(k[:t]@k[t]))@u[:t]
        after=(np.append(f,1.)*(k[:t+1]@q[t]))@u[:t+1]
        assert np.allclose(beta[t]*(v[t]-before),u[t],atol=1e-10,rtol=1e-9)
        assert np.allclose(after,y[t],atol=1e-10,rtol=1e-9)
    return y
def clocks(g):
    ticks=np.floor((-g/math.log(2))*(1<<32)+.5)
    assert (ticks>=0).all() and sum(map(int,ticks))<2**63
    t=np.cumsum(ticks.astype('<i8'))
    f=257*np.exp2((((t>>16)&65535)+.5)/65536)
    up=2*f>=511+514
    e=(t>>32)+up
    s=np.where(up,257,np.minimum(511,(f+.5).astype('<i8')))
    assert np.all(np.diff(e)>=0) and np.all(s[1:]<<np.minimum(1,np.diff(e))>=s[:-1])
    assert e[-1]<2**31 and 257<=min(s)<=max(s)<=511
    return e,s
def head(name,i,k,q,v,mask,beta,g):
    e,s=clocks(g)
    j=np.floor(256*beta+.5).astype('<i8')
    h,a,D=np.ascontiguousarray(np.array(policy,'<i8')[j].T)
    assert np.all(a==1) and np.all((D>=26213917)&(D<=33420000)&(D>=512*h*h))
    ix=np.zeros(T,'<i8')
    def real(W,val):
        u,y=np.empty((2,T,V))
        lib.set_window(W)
        lib.real(False,e,s,j,ix,val,k,q,u,y)
        for t in checks:
            age=e[t]-e[:t+1]
            weights=np.ldexp(k[:t+1]@q[t],-age)
            if W>=0:weights[age>W]=0
            assert np.allclose(weights@u[:t+1]/s[t],y[t],atol=1e-8,rtol=1e-9)
        return y
    base_y=causal(k,q,v,beta,g)
    ref=standardized(base_y)
    b_y=causal(k,q,v,j/256.,g)
    def err(x,y):return rms(mask*(x-y))
    dirs={}
    for W,S in settings:
        K=direction(k,h*S)
        Z=direction(q,np.full(T,R*S))
        assert np.all(np.sum(K*K,1)<=(h*S)**2) and np.all(np.sum(Z*Z,1)<=(S*R)**2)
        dirs[W]=(K,Z)
    approx={}
    for b in bits_list:
        scale=1<<b
        rounded=np.floor(v*scale+.5).astype('<i8')
        val=np.clip(rounded,-4096,4096)
        gate_y=causal(k,q,rounded/scale,j/256.,g)
        full=real(-1,rounded)/scale
        clipped=real(-1,val)/scale if not np.array_equal(rounded,val) else full
        for W,S in settings:
            trunc=real(W,val)/scale
            width=np.arange(T)+1-np.searchsorted(e,e-W)
            K,Z=dirs[W]
            buf=np.empty((4,T,V),'<i8')
            lib.pairs(qp,False,gain,e,s,j,ix,val,K,Z,h,D,a,buf)
            u,y,m,l=buf
            assert np.array_equal((m+D[:,None]//2)//D[:,None],u)
            assert abs(u).max()<=16775167 and abs(m).max()<=316000000000000
            raw=l/(gain*7*B*s[:,None]*scale)
            direct=standardized(raw)
            table=[query(t,scale*gain//1024,c,True) for t,c in zip(l,s)]
            H,d,mk,attempt,jumps,zero=map(np.asarray,zip(*table))
            result=H/2048.
            assert np.max(np.sqrt(np.mean((result-direct)**2,axis=1)))<=1/4096+1/16384+1e-14
            approx[b,W]=result
            rows.append(dict(history=name,head=i,bits=b,window=W,exp_span=e[-1]-e[0],max_jump=np.diff(e).max(),
                gate_min=j.min(),gate_max=j.max(),mean_live=width.mean(),peak_live=width.max(),
                value_max=abs(v).max(),clipped=np.count_nonzero(rounded!=val),key_max=abs(K).max(),
                query_max=abs(Z).max(),U_max=abs(u).max(),m_max=abs(m).max(),l_max=abs(l).max(),
                band_max=mk.max(),jumps=jumps.sum(),zero=zero.sum(),raw_ref=rms(base_y),raw_error=rms(raw-base_y),
                raw_norm_error=rms(result-ref),post_ref=rms(mask*ref),gate=err(standardized(b_y),ref),
                value=err(standardized(gate_y),standardized(b_y)),clock=err(standardized(full),standardized(gate_y)),
                clip=err(standardized(clipped),standardized(full)),expire=err(standardized(trunc),standardized(clipped)),
                integer=err(direct,standardized(trunc)),read=err(result,direct),post_error=err(result,ref),
                digest=sha(H.astype('<i8'))))
    return ref,approx
def run_case(name,count,ids):
    x=emb[np.searchsorted(tokens,ids)]
    drives=prepare(x)
    mask=drives[3]
    ref=np.empty_like(mask)
    res={arm:np.empty_like(ref) for arm in all_arms}
    for i in range(16):
        ref[:,i],results=head(name,i,*(np.ascontiguousarray(a[:,i]) for a in drives))
        for arm in all_arms:res[arm][:,i]=results[arm]
        print(name,i,flush=True)
    if name=='demo':
        for b in (*bits_list,0):
            candidates=[a for a in all_arms if b in (0,a[0])]
            def best(i):
                return min(candidates,key=lambda a:rms(mask[:,i]*(res[a][:,i]-ref[:,i])))
            chosen[b]=[best(i) for i in range(16)]
    def project(y):return (mask*y).reshape(T,-1)@proj['out_proj.weight'].T
    y0=project(ref)
    for label,assign in [*( (f'q{b}w{w}',[(b,w)]*16) for b,w in all_arms),
                         *( (f'q{b}fixed' if b else 'fixed',chosen[b]) for b in chosen)]:
        used=[r for r in rows[-16*len(all_arms):] if (r['bits'],r['window'])==assign[r['head']]]
        assert len(used)==16
        outnorm=np.stack([res[a][:,i] for i,a in enumerate(assign)],axis=1)
        diff=project(outnorm)-y0
        line=dict(history=name,arm=label,length=count,positions=T,distinct=len(np.unique(ids)),ids=sha(ids),
                 clipped=sum(r['clipped'] for r in used),mean_live=sum(r['mean_live'] for r in used)/16,
                 norm=rms(outnorm-ref),post=rms(mask*(outnorm-ref)),post_rel=rms(mask*(outnorm-ref))/rms(mask*ref),
                 output=rms(diff),output_rel=rms(diff)/rms(y0),residual_rel=rms(diff)/rms(x+y0),
                 max_abs=abs(diff).max(),ref_out=rms(y0),ref_res=rms(x+y0))
        for col in ('gate','value','clock','clip','expire','integer','read'):
            line[col]=rms(np.array([r[col] for r in used]))
        summary.append(line)
    print(name,[(a['arm'],round(a['residual_rel'],6)) for a in summary if a['history']==name],flush=True)
rows,summary,chosen=[],[],{}
for name,(count,ids) in cases.items():run_case(name,count,ids)
assert len(rows)==576 and len(summary)==52
write('trained-heads',rows)
write('trained-summary',summary)
write('trained-policy',[dict(scale=b,head=i,bits=m,window=w) for b in chosen for i,(m,w) in enumerate(chosen[b])])
