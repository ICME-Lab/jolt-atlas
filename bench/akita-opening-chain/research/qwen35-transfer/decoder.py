"""I0628. Stream the pinned 24 text layers and compare one isolated intervention."""
import sys,json,importlib.metadata
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models import qwen3_5
from decoder_data import decoder,read,save,sha,model
if not __debug__:raise RuntimeError('enable checks')
work=Path(sys.argv[1])
home=work/'decoder'
src=Path(qwen3_5.__file__).parent
config=(work/(model+'.json')).read_bytes()
assert sha(config)==next(r['sha256'] for r in read('sources') if r['name']==model+'.json')
args=qwen3_5.TextModelArgs.from_dict(json.loads(config)['text_config'])
assert args.tie_word_embeddings and args.num_hidden_layers==24 and args.vocab_size==248320
assert mx.metal.is_available() and mx.default_device()==mx.gpu
mx.set_cache_limit(128*1024**2)
files=[dict(package='mlx-lm',version=importlib.metadata.version('mlx-lm'),source=p,sha256=sha((src/p).read_bytes()))
    for p in ('qwen3_5.py','qwen3_next.py','gated_delta.py','base.py')]
files.append(dict(package='mlx',version=importlib.metadata.version('mlx'),source='',sha256=''))
assert [r['version'] for r in files]==['0.32.2']*4+['0.32.5']
if (Path(__file__).resolve().parents[2]/'results/qwen35-transfer/decoder-code.csv').exists():
    assert files==read('decoder-code')
tensors,receipts=decoder(work)
assert len(receipts)==116
names=['wiki'+str(i) for i in range(6)]+['math0','math1']
arms=['mlx','continuous','q10w9','previous','common896','columns512','fixed']
T=1024
def bf(data):return (np.frombuffer(data,'<u2').astype('<u4')<<16).view('<f4')
def fetch(key):
    def decode(info,raw):
        if info['dtype']=='BF16':x=bf(raw)
        else:
            assert info['dtype']=='F32'
            x=np.frombuffer(raw,'<f4')
        assert np.isfinite(x).all()
        return mx.array(x.reshape(info['shape']))
    return {k[len(key):]:decode(info,data) for k,info,data in tensors(lambda z:z.startswith(key))}
def embedding(ids):
    out=np.zeros((*ids.shape,1024),dtype='f4')
    seen=np.zeros(ids.shape,dtype=bool)
    for r in read('cover-ranges'):
        if r['model']!=model:continue
        i=int(r['first']);n=int(r['rows'])
        a=work/'ffn/embedding'/f"{model}-{r['offset']}-{r['stop']}.bf16"
        data=a.read_bytes()
        assert sha(data)==r['sha256']
        pos=(ids>=i)&(ids<i+n)
        w=np.frombuffer(data,'<u2').reshape(n,-1)
        out[pos]=(w[ids[pos]-i].astype('<u4')<<16).view('<f4')
        seen|=pos
    assert seen.all()
    return out
def states():
    streams=[np.load(home/(k+'.npz')) for k in names]
    ids=np.stack([r['ids'] for r in streams])
    assert ids.shape==(8,T)
    x=embedding(ids)
    H=[[mx.array(x[i])]+[mx.array(rows[a]) for a in arms[1:]] for i,rows in enumerate(streams)]
    for r in streams:r.close()
    return ids,H
trace=[]
def score(level,h,X):
    ref=np.asarray(X[1]).astype(float)
    den=float(np.sum(ref**2))
    for a,row in zip(arms,X,strict=True):
        u=np.asarray(row).astype(float)
        assert u.shape==(T,1024) and np.isfinite(u).all()
        trace.append(dict(depth=level,history=h,arm=a,norm2=den,error2=float(np.sum((u-ref)**2)),
            rel=float(np.linalg.norm(u-ref)/np.linalg.norm(ref)),peak=float(abs(u-ref).max())))
def run():
    _,H=states()
    prefix='model.language_model.'
    # The checkpoint uses [channels,1,4] and delta gains. Compare the conversion
    # with the installed loader using the original layer-zero convolution as its marker.
    first=fetch(prefix+'layers.0.')['linear_attn.conv1d.weight']
    def adapt(raw):
        tmp={'model.x.'+k:v for k,v in raw.items()}
        tmp['marker.conv1d.weight']=first
        from types import SimpleNamespace
        chk=qwen3_5.TextModel.sanitize(SimpleNamespace(args=args),tmp)
        out={}
        for k,v in raw.items():
            if k.endswith('conv1d.weight'):v=v.moveaxis(2,1)
            if k.startswith(('input_layernorm.','post_attention_layernorm.')) or k.endswith(('.q_norm.weight','.k_norm.weight')):v=v+1
            assert mx.array_equal(v,chk['model.x.'+k]).item()
            out[k]=v
        return out
    partial=H[0][0][:128]
    for idx in range(24):
        block=qwen3_5.DecoderLayer(args,idx)
        block.load_weights(list(adapt(fetch(prefix+f'layers.{idx}.')).items()),strict=True)
        block.eval()
        assert block.is_linear==(idx%4!=3)
        mask=None if block.is_linear else 'causal'
        def apply(x):return block(x[None],mask=mask)[0]
        partial=apply(partial);mx.eval(partial)
        for t,key in enumerate(names):
            group=H[t]
            if idx==0:
                x=group[0][None]
                direct=apply(group[0])
                group[0]=(x+block.linear_attn(block.input_layernorm(x),None))[0]
                mx.eval(group[0],direct)
                score('input_mlp',key,group)
                assert trace[-len(arms)]['rel']<2e-4
                for j,a in enumerate(group):
                    v=a[None]
                    result=(v+block.mlp(block.post_attention_layernorm(v)))[0]
                    mx.eval(result)
                    if j==0:assert mx.allclose(direct,result,rtol=1e-5,atol=2e-6).item()
                    group[j]=result
            else:
                for j,a in enumerate(group):
                    group[j]=apply(a)
                    mx.eval(group[j])
            if idx in (0,3,7,11,15,19,23):score(str(idx+1),key,group)
        print('depth',idx+1,round(trace[-1]['rel'],7),flush=True)
        del block
    a=np.asarray(partial).astype(float)
    b=np.asarray(H[0][0][:128]).astype(float)
    rel=float(np.linalg.norm(a-b)/np.linalg.norm(b))
    print('independent prefix',rel,flush=True)
    assert rel<0.001
    norm=nn.RMSNorm(1024,eps=args.rms_norm_eps)
    norm.load_weights([('weight',fetch(prefix+'norm.')['weight']+1)])
    for k,rows in zip(names,H,strict=True):
        raw=np.asarray(rows[1])
        np.save(home/(k+'.raw.npy'),raw)
        out=norm(mx.stack(rows))
        mx.eval(out)
        score('norm',k,out)
        np.save(home/(k+'.out.npy'),np.asarray(out))
    save('decoder-code',files)
    save('decoder-trace',trace)
    save('decoder-prefix',[dict(history=names[0],tokens=128,hidden_rel=rel,full=sha(b.astype('f4')),short=sha(a.astype('f4')))])
if __name__=='__main__':run()
