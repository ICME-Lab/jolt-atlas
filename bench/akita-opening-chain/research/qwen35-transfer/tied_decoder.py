"""I0629. Isolate rounding of the input rows before a common FP32 decoder."""
import sys,json,importlib.metadata
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models import qwen3,qwen3_5
from tokenizers import Tokenizer
from decoder_data import decoder,read,save,sha,model as small
import four_data as large
if not __debug__:raise RuntimeError('enable checks')
work=Path(sys.argv[1])
tag=sys.argv[2]
assert tag in ('08','4')
model=small if tag=='08' else large.model
home=work/('inputs'+tag)
home.mkdir(exist_ok=True)
src=Path(qwen3.__file__).parent
config=(work/(model+'.json')).read_bytes()
assert sha(config)==next(r['sha256'] for r in read('sources') if r['name']==model+'.json')
assert mx.metal.is_available() and mx.default_device()==mx.gpu
mx.set_cache_limit(128*1024**2)
if model==small:
    args=qwen3_5.TextModelArgs.from_dict(json.loads(config)['text_config'])
    tok=work/'first-layer/tokenizer.json'
    assert sha(tok.read_bytes())==read('trained-sources')[1]['sha256']
    data,_=decoder(work)
    prefix='model.language_model.'
    def layer(i):
        key=prefix+f'layers.{i}.'
        for k,info,b in data(lambda z:z.startswith(key)):
            if info['dtype']=='F32':v=np.frombuffer(b,'<f4')
            else:
                assert info['dtype']=='BF16'
                v=bf(b)
            v=mx.array(v.reshape(info['shape']))
            k=k[len(key):]
            if k.endswith('conv1d.weight'):v=v.moveaxis(2,1)
            if k.startswith(('input_layernorm.','post_attention_layernorm.')) or k.endswith(('.q_norm.weight','.k_norm.weight')):v=v+1
            yield k,v
else:
    args=qwen3.ModelArgs.from_dict(json.loads(config))
    tok=work/'four/tokenizer.json'
    data,_=large.assemble(work)
    def layer(i):
        for k,shape,b in data(f'model.layers.{i}.'):
            yield k,mx.array(bf(b).reshape(shape))
assert args.tie_word_embeddings and args.rms_norm_eps==1e-6
n=args.hidden_size
assert (n,args.num_hidden_layers)==((1024,24) if tag=='08' else (2560,36))
def bf(data):return (np.frombuffer(data,'<u2').astype('<u4')<<16).view('<f4')
def tokens():
    tokenizer=Tokenizer.from_file(str(tok))
    streams={}
    for path,digest,name,starts in zip(sys.argv[3:],
        ['5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91','ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59'],
        ['wiki','math'],[range(16000,196000,30000),(0,40000)],strict=True):
        assert sha(Path(path).read_bytes())==digest
        table=pq.read_table(path).to_pydict()
        txt=''.join(table['text']) if name=='wiki' else ''.join(q+'\n'+a+'\n' for q,a in zip(table['question'],table['answer'],strict=True))
        ids=np.asarray(tokenizer.encode(txt,add_special_tokens=False).ids,dtype='<i8')
        for i,t in enumerate(starts):
            key=name+str(i)
            part=ids[t:t+1024].copy()
            if tag=='08':assert np.array_equal(part,np.load(work/'decoder'/(key+'.npz'))['ids'])
            assert part.size==1024 and 0<=part.min()<=part.max()<args.vocab_size
            streams[key]=part
    return streams
def embed(ids):
    x=np.empty((*ids.shape,n),dtype='<f4')
    pos=0
    for r in read('cover-ranges'):
        if r['model']!=model:continue
        cnt=int(r['rows'])
        assert int(r['first'])==pos
        b=(work/'ffn/embedding'/f"{model}-{r['offset']}-{r['stop']}.bf16").read_bytes()
        assert sha(b)==r['sha256']
        ix=(pos<=ids)&(ids<pos+cnt)
        x[ix]=bf(b).reshape(cnt,n)[ids[ix]-pos]
        pos+=cnt
    assert pos==args.vocab_size
    return x
def init():
    streams=tokens()
    X=embed(np.stack(list(streams.values())))
    return streams,[[mx.array(a)]+[mx.array(np.floor(a*2**b+.5)/2**b) for b in (10,11,12)] for a in X]
streams,H=init()
arms=(0,10,11,12)
trace=[]
def score(depth,key,group):
    base=np.asarray(group[0]).astype(float)
    den=np.sum(base**2)
    for b,h in zip(arms,group,strict=True):
        y=np.asarray(h)
        assert y.dtype==np.float32 and y.shape==(1024,n) and np.isfinite(y).all()
        err=y-base
        sq=np.sum(err**2)
        trace.append(dict(model=model,history=key,b=b,depth=depth,energy=den,error=sq,rel=np.sqrt(sq/den),
            peak=abs(err).max(),token_sha256=sha(streams[key]),state_sha256=sha(y.tobytes())))
for key,z in zip(streams,H,strict=True):score(0,key,z)
partial=[z[:128] for z in H[0]]
for i in range(args.num_hidden_layers):
    block=qwen3_5.DecoderLayer(args,i) if tag=='08' else qwen3.TransformerBlock(args)
    block.load_weights(list(layer(i)),strict=True)
    block.eval()
    mask=None if tag=='08' and block.is_linear else 'causal'
    def apply(group):
        for j,h in enumerate(group):
            group[j]=block(h[None],mask=mask)[0]
            mx.eval(group[j])
    apply(partial)
    for key,z in zip(streams,H,strict=True):
        apply(z)
        if (i+1)%4==0 or i==0:score(i+1,key,z)
    print(model,i+1,trace[-1]['rel'],flush=True)
    del block
checks=[]
for b,s,full in zip(arms,partial,H[0],strict=True):
    a=np.asarray(s).astype(float);r=np.asarray(full[:128]).astype(float)
    rel=np.linalg.norm(a-r)/np.linalg.norm(r)
    assert rel<0.001
    checks.append(dict(model=model,b=b,prefix_rel=rel,short=sha(a.astype('f4')),full=sha(r.astype('f4'))))
gain=np.load(work/'ffn'/(model+'-tied.npz'))['gain'].reshape(n)
norm=nn.RMSNorm(n,eps=args.rms_norm_eps)
norm.load_weights([('weight',mx.array(gain.astype('f4')))])
for key,z in zip(streams,H,strict=True):
    out=np.asarray(norm(z[0]))
    if tag=='08':
        prev=np.load(work/'decoder'/(key+'.out.npy'),mmap_mode='r')[0]
        assert np.allclose(out,prev,rtol=1e-5,atol=2e-6)
    a=np.stack([np.asarray(x) for x in z])
    r=a[0].astype(float)
    check=r/np.sqrt(np.mean(r*r,axis=-1,keepdims=True)+1e-6)*gain
    assert np.linalg.norm(out-check)/np.linalg.norm(check)<1e-6
    np.savez(home/(key+'.npz'),ids=streams[key],raw=a)
files=[dict(package='mlx-lm',version=importlib.metadata.version('mlx-lm'),source=p,sha256=sha((src/p).read_bytes()))
       for p in ('qwen3.py','qwen3_5.py','qwen3_next.py','gated_delta.py','base.py','rope_utils.py')]
files.extend(dict(package=x,version=importlib.metadata.version(x),source='',sha256='') for x in ('mlx','tokenizers','numpy'))
save('inputs'+tag+'-code',files)
save('inputs'+tag+'-trace',trace)
save('inputs'+tag+'-prefix',checks)
print('prefix',max(r['prefix_rel'] for r in checks))
