"""I0645. Hold full attention in FP32. Integer feed-forward and residual replay."""
from pathlib import Path
import ctypes as ct,sys,json,hashlib
import numpy as np
import mlx.core as mx
from mlx_lm.models import qwen3,qwen3_5
from single import source,save,bf,bits,A,B,out,decoder_data
from decoder_data import sha,read
if not __debug__:raise RuntimeError('enable checks')
work,home,reg=map(Path,sys.argv[1:4])
tag=sys.argv[4]
assert tag in ('4','08')
model,n,m,layers,vocab=(A,2560,9728,36,151936) if tag=='4' else (B,1024,3584,24,248320)
cache=work/('inputs'+tag)
names=['wiki'+str(i) for i in range(6)]+['math0','math1']
controls={r['history']:r for r in read('inputs'+tag+'-trace') if int(r['depth'])==layers and r['b']=='0'}
config=(work/(model+'.json')).read_bytes()
assert sha(config)==next(r['sha256'] for r in read('sources') if r['name']==model+'.json')
if model==A:args=qwen3.ModelArgs.from_dict(json.loads(config))
else:args=qwen3_5.TextModelArgs.from_dict(json.loads(config)['text_config'])
for r in read('inputs'+tag+'-code'):
    if r['source']:assert sha((Path(qwen3.__file__).parent/r['source']).read_bytes())==r['sha256']
mx.set_cache_limit(128*1024**2)
assert mx.default_device()==mx.gpu
def maxmag(a):return max(int(a.max()),-int(a.min()))
def magnitude(x):return float(np.einsum('ij,ij->',x,x,dtype=float))
def rawids(name):
    a=np.load(cache/(name+'.npz'))
    assert sha(a['ids'])==controls[name]['token_sha256'] and sha(a['raw'][0])==controls[name]['state_sha256']
    return a['ids']
def embed(ids):
    x=np.empty((*ids.shape,n),dtype=float);pos=0
    for r in read('cover-ranges'):
        if r['model']!=model:continue
        cnt=int(r['rows'])
        assert int(r['first'])==pos
        raw=(work/'ffn/embedding'/f"{model}-{r['offset']}-{r['stop']}.bf16").read_bytes()
        assert sha(raw)==r['sha256']
        ix=(pos<=ids)&(ids<pos+cnt)
        x[ix]=bf(raw,(cnt,n))[ids[ix]-pos]
        pos+=cnt
    assert pos==vocab
    return x
def integer(a):return np.floor(a.astype(float)+.5).astype('<i8')
def bound(i,arm):
    return int(ceilings[i,'mixed' if arm=='mixed' else 'fine8'])
def project(h,w):
    assert maxmag(h)*magnitudes[id(w)]*h.shape[1]<2**53
    return (h.astype(float)@w.T).astype('<i8')
def down(x,w):
    # Exact dgemm. Split only if a bound on the absolute partial sums needs it.
    row=int(np.sum(abs(x),axis=1,dtype=np.int64).max())
    b=magnitudes[id(w)]
    shift=max(0,(row*b).bit_length()-53)
    if shift:
        lo=x&((1<<shift)-1)
        assert (row>>shift)*b+len(w.T)*b<2**53
        assert len(w.T)*b*(1<<shift)<2**53
        v=((x>>shift).astype(float)@w.T).astype('<i8')
        a=(lo.astype(float)@w.T).astype('<i8')
        assert (maxmag(v)<<shift)+maxmag(a)<2**63
        y=(v<<shift)+a
    else:y=(x.astype(float)@w.T).astype('<i8')
    return y,shift
def label(x):
    a=(np.clip(x,-T,T)+T).astype('<i4')
    hi=x>T
    f,g=table[0][a],table[1][a]
    f[hi]=(x[hi]+4096)>>13
    g[hi]=(x[hi]+512)>>10
    return f,g
def labels():
    b=reg.read_bytes()
    assert sha(b)=='230f4dcab02aade2c47d3e1c1ee207a33b20beba2b9504293439e0b59998109c'
    off=len(b'Q3once24-reg-G\0')+64+712616-4769*12
    z=np.frombuffer(b,'<i4',4769*3,off).reshape(-1,3)
    assert z[0,0]==-T and z[0,1]==z[0,2]==0
    counts=np.diff(np.r_[z[:,0],T+1])
    t=[np.repeat(v,counts) for v in z[:,1:].T]
    assert [sha(x) for x in t]==['3ea383fa4f3e3a53080e4b47e00c4cda3a6ef48843b4c1ad0b632e34daa80ee4',
                                '18ddfd53a74e721770f2a1b107992a17aeba5aba54111ef553b710d5e882420a']
    for x,c in zip(t,[4096,512]):assert (abs(x)<=(abs(np.arange(-T,T+1))+c)//(2*c)).all()
    return t
T=16<<18
table=labels()
fit=ct.CDLL(str(home/'dir.dylib')).directions
fit.argtypes=[ct.c_int]*4+[ct.c_void_p]*3
fit.restype=ct.c_int
def direction(x,k,p):
    assert x.flags.c_contiguous and x.dtype==np.int64
    v=np.empty_like(x);a=np.empty((len(x),8),dtype='<i8')
    rc=fit(len(x),n,k,p,x.ctypes.data,v.ctypes.data,a.ctypes.data)
    assert not rc,(rc,k,p,maxmag(x))
    return v,a
src=source(work,model)
def block(i):
    if model==A:
        data={k:bf(b,shape) for k,shape,b in src(i,lambda _:True)}
        layer=qwen3.TransformerBlock(args)
    else:
        p=f'model.language_model.layers.{i}.'
        data={}
        for key,r,b in src8(lambda k:k.startswith(p)):
            a=bf(b,r['shape']) if r['dtype']=='BF16' else np.frombuffer(b,'<f4').reshape(r['shape'])
            k=key[len(p):]
            if k.endswith('conv1d.weight'):a=np.moveaxis(a,2,1)
            if k.startswith(('input_layernorm.','post_attention_layernorm.')) or k.endswith(('.q_norm.weight','.k_norm.weight')):a=a+1
            data[k]=a
        layer=qwen3_5.DecoderLayer(args,i)
    layer.load_weights([(k,mx.array(a)) for k,a in data.items()],strict=True)
    layer.eval()
    post=data['post_attention_layernorm.weight'].astype(float)
    g=bits(data['mlp.gate_proj.weight']*post,10)
    u=bits(data['mlp.up_proj.weight']*post,12)
    d=bits(data['mlp.down_proj.weight'].astype(float),12)
    u0=(u+4)//8;d0=(d+4)//8
    assert g.shape==u.shape==(m,n) and d.shape==(n,m)
    return layer,[w.astype(float) for w in (g,u,d,u0,d0,u-8*u0,d-8*d0)]
if model==B:src8,_=decoder_data.decoder(work)
ceilings={(int(r['layer']),r['arm']):r['envelope'] for r in __import__('csv').DictReader((out/'scale.csv').open()) if r['model']==model}
arms={'mixed':34,'single':40}
ids=np.stack([rawids(nm) for nm in names])
X=embed(ids)
magnitudes={}
if __name__=='__main__':
    states={arm:integer(X*4096)<<(p-12) for arm,p in arms.items()}
    REF=X.astype('f4')
    del X
    hist={arm:[[] for _ in names] for arm in arms}
    traces=[];checks=[]
    for depth in range(layers):
        layer,parameters=block(depth)
        G,U,D,U0,D0,U1,D1=parameters
        magnitudes={id(w):maxmag(w) for w in parameters}
        recurrent=model==B and layer.is_linear
        att=layer.linear_attn if recurrent else layer.self_attn
        def attend(x):
            inp=mx.array(x[None])
            return att(layer.input_layernorm(inp),None if recurrent else 'causal',None)[0]
        for j,name in enumerate(names):
            v=mx.array(REF[j])+attend(REF[j])
            ffn=layer.mlp(layer.post_attention_layernorm(v[None]))[0]
            base=np.asarray(ffn)
            REF[j]=np.asarray(v+ffn)
            for arm,p in arms.items():
                old=states[arm][j]
                delta=np.asarray(attend(np.ldexp(old.astype('f4'),-p)))
                inc=integer(delta*2.**34)<<(p-34)
                assert maxmag(old)+maxmag(inc)<2**57
                mid=old+inc
                h,stat=direction(mid,256,p)
                gate=project(h,G)
                assert maxmag(gate)<=2**30
                tail=gate[(gate< -2224128)|(gate>=4198400)]
                hist[arm][j].append(np.unique(tail.astype('<i4')))
                f5,f8=label(gate)
                if arm=='single':
                    up=project(h,U)
                    y,shift=down(up*f8,D)
                else:
                    a,b=project(h,U0),project(h,U1)
                    z,t=down(a*f8+b*f5,D0)
                    r,l=down(a*f5,D1)
                    y=z+r
                    shift=max(t,l)
                # Direct integer audit of all products at independent row and output indices.
                at=(47*depth+7*j)%1024;col=(31*depth+11*j)%n
                g=G[::509].astype('<i8')@h[at]
                assert np.array_equal(g,gate[at,::509])
                u=U@h[at].astype(float)
                assert np.array_equal(u,up[at] if arm=='single' else a[at]*8+b[at])
                if arm=='single':dot=sum(int(x)*int(v)*int(w) for x,v,w in zip(u,f8[at],D[col]))
                else:
                    dot=sum(int(w)*int(r)*int(g)+int(w)*int(s)*int(l)+int(k)*int(r)*int(l)
                           for w,k,r,s,g,l in zip(D0[col],D1[col],a[at],b[at],f8[at],f5[at]))
                assert dot==int(y[at,col]) and maxmag(y)<=bound(depth,arm)
                assert maxmag(y)+maxmag(mid)<2**57
                final=mid+y
                _,after=direction(final,1024,p)
                err=final*2.**-p-REF[j]
                traces.append(dict(model=model,history=name,depth=depth+1,arm=arm,scale=p,
                    energy=magnitude(REF[j]),error=magnitude(err),ffn_energy=magnitude(base),ffn_delta=magnitude(y*2.**-p-base),
                    gate=maxmag(gate),tail=len(tail),unique=len(hist[arm][j][-1]),inc=maxmag(inc),update=maxmag(y),
                    state=maxmag(final),split=shift))
                for stage,info in [('feed',stat),('after',after)]:
                    checks.append(dict(model=model,history=name,depth=depth+1,arm=arm,stage=stage,
                        min_d=info[:,0].min(),max_d=info[:,0].max(),large=(info[:,0]>=2**40).sum(),
                        stride=(info[:,0]>2**32).sum(),code=info[:,2].max(),carries=info[:,3].sum(),
                        steps=info[:,4].max(),moves=info[:,5].sum(),cross=info[:,6].sum(),max_energy=info[:,7].max()))
                old[:]=final
                del gate,f5,f8,err,mid,h,final,y,delta,inc
                if arm=="mixed":del a,b,r,z
                else:del up
        print(model,depth+1,*[f"{np.sqrt(r['error']/r['energy']):.6f}" for r in traces[-2:]],max(int(z['max_d']) for z in checks[-32:]),flush=True)
        del layer,att,parameters,G,U,D,U0,D0,U1,D1
        if depth%4==3:
            save('transfer'+tag,traces);save('directions'+tag,checks)
    audits=[]
    for j,name in enumerate(names):
        prev=np.load(cache/(name+'.npz'))['raw'][0]
        rel=np.sqrt(magnitude(REF[j]-prev)/magnitude(prev))
        assert rel<3e-5,(name,rel)
        bundle={'ids':ids[j],'ref':prev}
        for arm,p in arms.items():
            union=np.unique(np.concatenate(hist[arm][j]))
            z=states[arm][j]
            h,s=direction(z,1024,p)
            bundle[arm]=h.astype('<i4')
            np.save(home/f'keys{tag}-{name}-{arm}.npy',union)
            audits.append(dict(model=model,history=name,arm=arm,control_rel=rel,exact=sha(REF[j])==sha(prev),
                neg=(union<0).sum(),pos=(union>0).sum(),peak=maxmag(union) if len(union) else 0,
                tail_sha256=sha(union),state_sha256=sha(z),h_sha256=sha(bundle[arm])))
        np.savez(home/f'end{tag}-{name}.npz',**bundle)
    save('transfer'+tag,traces);save('directions'+tag,checks);save('addresses'+tag,audits)
    print('reference controls',max(float(r['control_rel']) for r in audits),flush=True)
