"""Free generations. No model or text is written to the results directory."""
from pathlib import Path
import gc, hashlib, json, math, re, struct, sys
from decimal import Decimal
import numpy as np
import pyarrow.parquet as pq
import mlx.core as mx
from mlx_lm.models.cache import BatchKVCache
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'unit-calibration'))
import calibrate as uc
from calibrate import u,z,run,work,out,write,sha

batch=16
steps=512
stops=(151643,151645)
arms=['base','base2','q10','shaped10','g26','group17','group17p10']
file=work/'test.parquet'
assert sha(file.read_bytes())=='ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59'
def items():
    rows=pq.read_table(file).to_pylist()
    rows.sort(key=lambda r:sha(r['question'].encode()))
    assert len(rows)==1319
    tasks=[]
    for j,r in enumerate(rows[:256]):
        truth=int(r['answer'].split('#### ')[-1].replace(',',''))
        msg=r['question']+'\nPlease reason step by step, and put your final answer within \\boxed{}.'
        prompt=run.tok.apply_chat_template([{'role':'user','content':msg}],tokenize=False,
                           add_generation_prompt=True,enable_thinking=False)
        ids=run.tok.encode(prompt,add_special_tokens=False)
        tasks.append((j,sha(r['question'].encode()),truth,ids))
    assert len({r[1] for r in tasks})==len(tasks)
    return sorted(tasks,key=lambda x:(len(x[-1]),x[0]))

def top20(y):
    # Resolve truncation ties before ordering on the host.
    y=y.astype(mx.float32)
    n=y.shape[1]
    z=mx.min(mx.topk(y,k=20,axis=1),axis=1,keepdims=True)
    a=mx.arange(n)[None,:]+mx.where(y>z,0,mx.where(y==z,n,2*n))
    j=mx.argpartition(a,kth=19,axis=1)[:,:20]
    x=mx.take_along_axis(y,j,axis=1)
    mx.eval(x,j)
    x,j=np.array(x,dtype=np.float64),np.array(j)
    assert np.isfinite(x).all()
    order=np.lexsort((j,-x),axis=1)
    return tuple(np.take_along_axis(w,order,axis=1) for w in (j,x))

def sample(ids,val,key,position,seed):
    logits=(val-val[0])/0.7
    p=np.exp(logits)
    k=min(20,1+np.searchsorted(np.cumsum(p),.8*p.sum()))
    best,chosen=-math.inf,None
    for i,a in zip(ids[:k],logits[:k],strict=True):
        data=struct.pack('<4I',seed,key,position,int(i))
        u52=int.from_bytes(hashlib.sha256(data).digest()[:8],'little')>>12
        v=(u52+.5)/2**52
        score=a-math.log(-math.log(v))
        if score>best:
            best,chosen=score,int(i)
    return chosen

def build(tag):
    if tag.startswith('base'):
        m,_=z.qwen.load(str(run.root))
        assert m.model.embed_tokens.weight.dtype==mx.bfloat16
        return m,None
    if tag=='q10':
        m,fresh,_=run.build(tag)
    elif tag=='shaped10':
        m,fresh=z.make(z.arms[tag],False)
    elif tag=='g26':
        m,fresh,c=u.make(26,8)
        m.track=False
        goal=next(r for r in uc.read('grid-transfer/labels.csv') if r['mode']==tag)
        assert c['gain_digest']==goal['gain_digest'] and c['table_digest']==goal['table_digest']
    else:
        plan=[r for r in uc.read('unit-calibration/placement.csv') if r['mode']==tag]
        A=np.array([int(r['n']) for r in plan]).reshape(28,8)
        m,fresh,meta,c=uc.build(A,17,10 if tag.endswith('p10') else 8)
        goal=next(r for r in uc.read('unit-calibration/summary.csv') if r['mode']==tag)
        assert c['gains']==goal['gains']
    return m,fresh

def typed(m,l,q,k,v,mask,H):
    s=z.qwen.dot(q,k,wide=True)
    hi=mx.max(mx.where(mask,s,-(1<<62)),axis=-1,keepdims=True)
    d=mx.where(mask,hi-s,0)
    ix=mx.minimum(d,m.width_code-1).astype(mx.int32)+mx.tile(m.base[l],(H,1,1))
    weights=mx.where(mask,m.exp[ix],0)
    mass=mx.sum(weights.astype(mx.int64),axis=-1,keepdims=True)
    num=z.qwen.dot(weights,v.transpose(0,2,1),wide=True)
    extra=z.att.adjust(mass)
    anchor=mx.repeat(v[:,-q.shape[1]:,:],m.heads//m.groups,axis=0)
    return z.qwen.divide(num+extra*anchor,mass+extra)

def batched(m,inputs,cache,start,skip,rope):
    h,n=inputs.shape
    if rope is None:
        x=m.model(inputs,cache=cache)
        return m.model.embed_tokens.as_linear(x[:,-1,:])
    y=mx.arange(start,start+n)[None,:]
    pos=mx.maximum(0,y-skip[:,None]).reshape(-1)
    assert start+n<=4096
    m.rope_tables=tuple(r[pos] for r in rope)
    j=mx.arange(start+n)[None,None,:]
    live=((j>=skip[:,None,None])&(j<=y[:,:,None]))|(j==y[:,:,None])
    mask=mx.repeat(live,m.heads,axis=0)
    x=m.weights['model.embed_tokens.weight'][inputs.reshape(-1)].astype(mx.int32)
    for l in range(m.layers):
        root=f'model.layers.{l}.'
        att=root+'self_attn.'
        a=m.norm(x,root+'input_layernorm')
        def part(side,count):
            y=m.linear(a,att+side+'_proj').reshape(h*n,count,m.width)
            if side!='v':
                y=m.rotary(m.norm(y,att+side+'_norm'),0)
            return y.reshape(h,n,count,m.width).transpose(0,2,1,3)
        q=part('q',m.heads).reshape(h*m.heads,n,m.width)
        k,v=cache[l].update_and_fetch(part('k',m.groups),part('v',m.groups))
        k=k.reshape(h*m.groups,start+n,m.width)
        v=v.reshape(h*m.groups,start+n,m.width)
        b=typed(m,l,q,k,v,mask,h) if isinstance(m,uc.Many) else m.attention_output(q,k,v,mask)
        b=b.reshape(h,m.heads,n,m.width).transpose(0,2,1,3).reshape(h*n,-1)
        x=x+m.linear(b,att+'o_proj')
        c=m.norm(x,root+'post_attention_layernorm')
        x=x+m.linear(m.gated_output(c,root+'mlp.'),root+'mlp.down_proj')
    x=m.norm(x.reshape(h,n,-1)[:,-1,:],'model.norm')
    return m.linear(x,'model.embed_tokens').astype(mx.float32)/m.scale

def rollout(tag,m,fresh,pack,check):
    H=len(pack)
    length=max(len(r[-1]) for r in pack)
    sizes=[length-len(r[-1]) for r in pack]
    x=mx.array([[0]*s+r[-1] for s,r in zip(sizes,pack,strict=True)])
    skip=mx.array(sizes)
    cache=[BatchKVCache(sizes) for _ in range(28)]
    rope=None if fresh is None else m.rope_tables
    if check and rope is not None:single=fresh()
    outputs=[[] for _ in pack]
    seed=2979+int(tag=='base2')
    start=0
    for pos in range(steps):
        y=batched(m,x,cache,start,skip,rope)
        idx,logits=top20(y)
        if check and pos in (0,1):
            host=np.array(y.astype(mx.float32))
            assert np.isfinite(host).all()
            gold=np.lexsort((np.arange(host.shape[1]),-host[0]))[:20]
            assert np.array_equal(gold,idx[0]) and np.array_equal(host[0,gold],logits[0])
            if rope is not None:
                m.rope_tables=rope
                ids=pack[0][-1] if pos==0 else outputs[0][-1:]
                ref=m(ids,single,1)
                assert np.array_equal(np.array(ref[0]),host[0]),(tag,pos)
                if isinstance(m,uc.Many):m.stats.clear()
        start+=x.shape[1]
        nxt=[]
        for j,record in enumerate(pack):
            seq=outputs[j]
            if seq and seq[-1] in stops:
                nxt.append([0])
            else:
                seq.append(sample(idx[j],logits[j],record[0],pos,seed))
                nxt.append([seq[-1]])
        if all(seq[-1] in stops for seq in outputs):break
        x=mx.array(nxt)
    if rope is not None:m.rope_tables=rope
    return outputs

number=r'[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?'
def parse(answer,truth,stop):
    boxes=re.findall(r'\\boxed\s*\{([^{}]*)\}',answer)
    pred=''
    if boxes:
        pred=boxes[-1].strip().replace('\\$','').replace('$','').strip()
        if re.fullmatch(number,pred) is None:pred=''
    nums=re.findall(number,answer)
    def ok(x):return int(stop and bool(x) and Decimal(x.replace(',',''))==truth)
    return int(bool(pred)),ok(pred),ok(nums[-1] if nums else '')

def stats(tag,tasks,seqs,ref):
    samples=[]
    for (j,key,truth,prompt),seq,other in zip(tasks,seqs,ref,strict=True):
        n=len(seq)
        m=len(prompt)+n-1
        stop=int(seq[-1] in stops)
        assert (stop or n==steps) and all(i not in stops for i in seq[:-1])
        answer=run.tok.decode(seq[:-1] if stop else seq)
        box,correct,last=parse(answer,truth,stop)
        grams=[tuple(seq[t:t+16]) for t in range(n-15)]
        runlength=next((i for i,(x,y) in enumerate(zip(seq,other)) if x!=y),min(n,len(other)))
        samples.append(dict(mode=tag,item=j,question_sha256=key,prompt=len(prompt),generated=n,
                     stop=stop,boxed=box,correct=correct,last=last,
                     repeated16=int(len(grams)!=len(set(grams))),same=int(seq==other),prefix=runlength,
                     pairs=448*m*(m+1)//2,token_sha256=sha(np.array(seq,'<i4'))))
    return samples

def reduce(items):
    total,paired,output=[],[],[]
    seed=np.random.default_rng(2979)
    idx=seed.integers(0,256,(30000,256),dtype=np.int32)
    def series(tag,name):return np.array([r[name] for r in items[tag]])
    for tag,rows in items.items():
        output.extend(rows)
        r=dict(mode=tag,n=len(rows))
        for k in ('stop','boxed','correct','last','repeated16','same','prompt','generated','pairs'):
            r[k]=int(series(tag,k).sum())
        r['short_prefix_median']=np.median(series(tag,'prefix'))
        r['tokens_per_correct']=r['generated']/r['correct'] if r['correct'] else ''
        r['pairs_per_correct']=r['pairs']/r['correct'] if r['correct'] else ''
        total.append(r)
        for ref in ('base','q10','shaped10','g26','group17'):
            if ref not in items or tag==ref:continue
            for k in ('correct','last','stop','generated','pairs'):
                d=series(tag,k)-series(ref,k)
                diff=d.astype(float)*(100 if k in ('correct','last','stop') else 1)
                lo,hi=np.percentile(diff[idx].mean(1),[2.5,97.5])
                paired.append(dict(mode=tag,reference=ref,key=k,delta=diff.mean(),lo=lo,hi=hi,
                                   plus=int((d>0).sum()),minus=int((d<0).sum())))
    for name,rows in [('items',output),('summary',total),('paired',paired)]:
        if rows:write(out/(name+'.csv'),rows)
    print(total[-1],flush=True)

def main():
    tasks=items()
    digest=sha(json.dumps(tasks).encode())
    print(digest,max(len(t[-1]) for t in tasks),flush=True)
    assert parse('Final \\boxed{2,409}.',2409,True)==(1,1,1)
    assert parse('Result -2.0',-2,True)==(0,0,1)
    assert parse('Final \\boxed{4}',4,False)==(1,0,0)
    items_done={}
    for tag in arms:
        m=fresh=None
        complete=[]
        for start in range(0,len(tasks),batch):
            f=work/f'{tag}-{start}.json'
            if not f.exists():
                if m is None:m,fresh=build(tag)
                output=rollout(tag,m,fresh,tasks[start:start+batch],start==0)
                f.write_text(json.dumps([digest,output]))
                print(tag,start+batch,sum(map(len,output)),flush=True)
            sig,output=json.loads(f.read_text())
            assert sig==digest
            complete.extend(output)
        if tag=='base':ref=complete
        items_done[tag]=stats(tag,tasks,complete,ref)
        reduce(items_done)
        del m,fresh
        gc.collect()
        mx.clear_cache()
if __name__=='__main__':main()
