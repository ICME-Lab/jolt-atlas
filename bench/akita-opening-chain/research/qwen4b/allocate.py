"""I0649. Allocate every recurrent value head without any test activations."""
from pathlib import Path
import sys,math
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models import qwen3_5
from single import save,B,bf,decoder_data
from decoder_data import read,sha
import json
work,path=map(Path,sys.argv[1:3])
assert __debug__ and sha(path.read_bytes())=='204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c'
tok=work/'first-layer/tokenizer.json'
assert sha(tok.read_bytes())==read('trained-sources')[1]['sha256']
ids=np.array(Tokenizer.from_file(str(tok)).encode(''.join(pq.read_table(path).to_pydict()['text']),add_special_tokens=False).ids,dtype='<i8')
ids=np.stack([ids[i:i+1024] for i in range(16000,96000,20000)])
assert ids.shape==(4,1024)
h=np.empty((*ids.shape,1024),dtype='<f4');pos=0
for r in read('cover-ranges'):
    if r['model']!=B:continue
    assert int(r['first'])==pos
    buf=(work/'ffn/embedding'/f"{B}-{r['offset']}-{r['stop']}.bf16").read_bytes()
    assert sha(buf)==r['sha256']
    size=int(r['rows'])
    ok=(pos<=ids)&(ids<pos+size)
    h[ok]=bf(buf,(size,1024))[ids[ok]-pos]
    pos+=size
assert pos==248320 and 0<=ids.min() and ids.max()<pos
mx.set_cache_limit(128*1024**2)
assert mx.default_device()==mx.gpu
states=[mx.array(x[None]) for x in h]
raw=(work/(B+'.json')).read_bytes()
assert sha(raw)==next(r['sha256'] for r in read('sources') if r['name']==B+'.json')
args=qwen3_5.TextModelArgs.from_dict(json.loads(raw)['text_config'])
src,_=decoder_data.decoder(work)
def layer(i):
    p=f'model.language_model.layers.{i}.'
    d={}
    for k,r,b in src(lambda k:k.startswith(p)):
        a=bf(b,r['shape']) if r['dtype']=='BF16' else np.frombuffer(b,'<f4').reshape(r['shape'])
        key=k[len(p):]
        if key.endswith('conv1d.weight'):a=np.moveaxis(a,2,1)
        if key.startswith(('input_layernorm.','post_attention_layernorm.')) or key.endswith(('.q_norm.weight','.k_norm.weight')):a=a+1
        d[key]=mx.array(a)
    block=qwen3_5.DecoderLayer(args,i)
    block.load_weights(list(d.items()),strict=True);block.eval()
    return block
g=np.arange(1,2049,dtype='<i8')
a=np.arange(1,18)
allowed={'common':a==1,'binary':(a&(a-1))==0,'integer':(64*g[:,None])%a==0,'rational':a>0}
tables={}
for arm,v in allowed.items():
    fits=np.broadcast_to(v,(2048,17))
    t=np.minimum.accumulate(np.where(fits,a,18)[:,::-1],axis=1)[:,::-1]
    tables[arm]=np.column_stack((t,t[:,-1]*0+18))
def schedule(i,head,peak):
    assert peak.shape==(128,) and peak.dtype==np.float64
    # Factor 5 times an FP32 peak times G<=2048 remains exact in FP64.
    low=np.clip(np.ceil(5*g[:,None]*peak/256),1,18).astype(np.int32)-1
    for arm,t in tables.items():
        f=t[g[:,None]-1,low]
        c=np.einsum('ij,ij->i',f,f)
        feasible=np.flatnonzero((f.max(1)<=17)&(c<=417))
        if not feasible.size:
            plans.append(dict(layer=i,head=head,arm=arm,goal='none',G=0,cost=0,proxy=0,feasible=0,
                holes=0,changed=0,rational=0,peak=peak.max(),factors=''))
            continue
        idx=feasible[-1]
        best=idx
        for k in feasible[::-1]:
            if c[k]*g[best]**2<=c[best]*g[k]**2:best=k
        for goal,k in [('max',idx),('proxy',best)]:
            G=g[k];w=f[k]
            assert 512*511*512*int(G)<=274341036032
            assert (512*511*512*4646000)**2*int(w@w)<=128*(274341036032*4097)**2
            assert (5*peak*G<=256*w).all()
            if arm!='rational':assert (64*G%w==0).all()
            plans.append(dict(layer=i,head=head,arm=arm,goal=goal,G=G,cost=c[k],proxy=c[k]/G**2,feasible=len(feasible),
                holes=g[idx]-len(feasible),changed=(w>1).sum(),rational=np.count_nonzero(64*G%w),peak=peak.max(),
                factors=' '.join(map(str,w))))
plans=[];checks=[];peaks=[]
for i in range(24):
    block=layer(i);peak=np.zeros((16,128))
    for j,x in enumerate(states):
        if block.is_linear:
            op=block.linear_attn
            data=op.in_proj_qkv(block.input_layernorm(x))
            padded=mx.pad(data,((0,0),(3,0),(0,0)))
            v=nn.silu(op.conv1d(padded))[:,:,4096:]
            peak=np.maximum(peak,np.max(np.abs(np.asarray(v).reshape(1024,16,128)),axis=0))
        z=block(x,mask=None if block.is_linear else 'causal')
        mx.eval(z);states[j]=z
        checks.append(dict(layer=i,history=j,ids=sha(ids[j]),state=sha(np.ascontiguousarray(np.asarray(z)))))
    if block.is_linear:
        for j in range(16):
            schedule(i,j,peak[j])
            peaks.append(dict(layer=i,head=j,peak=' '.join(map(str,peak[j]))))
        print(i,peak.max(),len(plans),flush=True)
    del block
assert len(peaks)==288
save('delta-plan',plans);save('delta-peaks',peaks);save('delta-valid',checks)
