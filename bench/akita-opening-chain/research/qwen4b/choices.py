"""I0655. First-answer logits, full vocabulary, no pooling across prompts."""
from pathlib import Path
import sys,csv,ctypes as ct,json
import jinja2,tokenizers
import pyarrow.parquet as pq
import mlx.core as mx
import numpy as np
import trajectory as tr
import integer as d
from trajectory import bits,work,home,n,model,sha,maxmag,integer,bf,read
from single import out,save
assert sys.argv[4:6]==['4','head']
src=Path(sys.argv[6])
tmp=home/'choices'
tmp.mkdir(exist_ok=True)
parts={'Easy':'4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177',
       'Challenge':'62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9'}
def template():
    data=(work/'four/tokenizer_config.json').read_bytes()
    assert sha(data)=='a62ff0a2472a0fa1b8eaabcb57c59b58afa42a22831dc141400b6e0cf2b65ce3'
    path=work/'four/tokenizer.json'
    assert sha(path.read_bytes())=='aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'
    tok=tokenizers.Tokenizer.from_file(str(path))
    fmt=jinja2.Environment(trim_blocks=True,lstrip_blocks=True).from_string(json.loads(data)['chat_template'])
    def message(text):
        s=fmt.render(messages=[dict(role='user',content=text)],add_generation_prompt=True)
        assert s=='<|im_start|>user\n'+text+'<|im_end|>\n<|im_start|>assistant\n'
        return tok.encode(s,add_special_tokens=False).ids
    return message,tok
def tasks():
    prompt,tok=template()
    letters=[tok.encode(x,add_special_tokens=False).ids for x in 'ABCD']
    assert all(len(t)==1 for t in letters)
    prev=list(csv.DictReader((out.parent/'grid-choices/items.csv').open()))
    rows=[]
    for split,pin in parts.items():
        part=src/(split+'.parquet')
        assert sha(part.read_bytes())==pin
        q=[r for r in pq.read_table(part).to_pylist() if r['choices']['label']==list('ABCD') and r['answerKey'] in list('ABCD')]
        q=sorted(q,key=lambda r:sha(r['id'].encode()))[:128]
        earlier={r['id']:int(r['key']) for r in prev if r['mode']=='base' and r['split']==split}
        assert len(earlier)==128 and earlier=={r['id']:'ABCD'.index(r['answerKey']) for r in q}
        for r in q:
            for shift in range(4):
                lines=[r['question']]+[c+'. '+r['choices']['text'][(k+shift)%4] for k,c in enumerate('ABCD')]
                ids=prompt('\n'.join(lines+['Reply with just the letter A, B, C, or D.']))
                assert 1<len(ids)<=1024
                rows.append((split,r['id'],earlier[r['id']],shift,ids))
    return rows,np.array(letters).ravel()

mix=d.lib.mix_batch
mix.argtypes=[d.I,d.I,*d.lib.mix.argtypes]
mix.restype=d.I
tail=np.zeros(1<<21,dtype='<u8')
bounds=list(csv.DictReader((out/'headbounds4.csv').open()))

def batch_step(x,b,t,weights,gain,lim,powers,check):
    Q,K,V,O,G,U,D=weights
    h,_=tr.direction(x,1024,40)
    y=[]
    for w,e in zip((Q,K,V),powers,strict=True):
        z=(tr.project(h,w)+32768)>>16
        assert maxmag(z)<32768
        z<<=e
        y.append(z.reshape(b,t,-1,128).transpose(0,2,1,3).reshape(-1,t,128))
    q,k,v=y
    q=d.shaped(q,gain[0])[0].reshape(-1,4*t,128)
    k=d.shaped(k,gain[1])[0]
    assert maxmag(q)*maxmag(k)*128<2**53 and maxmag(v)*d.mass<2**53
    score=q.astype(float)@k.astype(float).swapaxes(1,2)
    stats=np.zeros(12,dtype='<i8')
    assert score.flags.c_contiguous
    assert mix(t,b*32*t,score.ctypes.data,d.table.ctypes.data,d.cut,32768,d.mass,
               stats.ctypes.data,tail.ctypes.data)==0
    assert stats[9]==b*32*t*(t+1)//2 and (score.sum(axis=-1)==d.mass).all()
    av=(score@v.astype(float)).astype('<i8')
    i,j=check%(8*b),check%(4*t)
    s=j%t+1
    d.verify(k[i,:s]@q[i,j],v[i,:s],av[i,j])
    z=av.reshape(b,32,t,128).transpose(0,2,1,3).reshape(-1,4096)
    att=tr.down(z,O)[0]<<6
    assert maxmag(att)<=lim['o_cap']
    mid=x+att
    h,_=tr.direction(mid,256,40)
    gate=tr.project(h,G)
    assert maxmag(gate)<=2**30
    f=tr.label(gate)[1]
    up=tr.project(h,U)
    assert maxmag(up)*maxmag(f)<2**63
    y=up*f
    change=tr.down(y,D)[0]
    assert maxmag(change)<=tr.bound(int(lim['layer']),'single')
    assert maxmag(mid)+maxmag(change)<2**63
    x[:]=mid+change
    assert maxmag(x)<2**57
    return int(stats[2]),int(stats[7])

def register(i):
    weights,gain,lim,powers=d.compile_layer(i)
    assert {k:str(v) for k,v in lim.items()}==bounds[i]
    tr.magnitudes={id(w):maxmag(w) for w in weights}
    return weights,gain,lim,powers

def decode(indices,tag):
    groups=[]
    for i in range(0,len(indices),12):groups.append(indices[i:i+12])
    groups.append([-1,-2])
    batches=[]
    z=0
    for group in groups:
        ids=[rows[i][4] if i>=0 else tr.ids[0,:(64 if i==-1 else 37)] for i in group]
        lens=np.array(list(map(len,ids)))
        b,t=len(ids),int(max(lens))
        a=np.zeros((b,t),dtype='<i4')
        for k,v in enumerate(ids):a[k,:len(v)]=v
        batches.append((group,lens,b,t,a,z))
        z+=a.size
    tokens=np.concatenate([item[4].ravel() for item in batches])
    ref=tr.embed(tokens).astype('<f4')
    x=integer(ref*4096)<<28
    print('paths',tag,len(indices),z,sha(tokens),flush=True)
    for i in range(36):
        params=register(i)
        layer=tr.qwen3.TransformerBlock(tr.args)
        layer.load_weights([(k,mx.array(bf(raw,shape))) for k,shape,raw in tr.src(i,lambda _:True)],strict=True)
        layer.eval()
        peak=overflow=0
        for k,(_,_,b,t,a,p) in enumerate(batches):
            y=ref[p:p+b*t].reshape(b,t,n)
            y[:]=np.asarray(layer(mx.array(y),'causal'))
            assert np.isfinite(y).all()
            g,o=batch_step(x[p:p+b*t],b,t,*params,137*i+193*k+7)
            peak=max(peak,g);overflow+=o
        print(tag,i+1,peak,overflow,maxmag(x),flush=True)
        del layer,params
    ctrl=np.load(home/'headend4-wiki0.npz')
    r=[];h=[]
    for group,lens,b,t,a,p in batches:
        if group[0]<0:
            for j,l in enumerate(lens):
                start=p+j*t
                v=tr.direction(x[start:start+l],1024,40)[0]
                assert np.array_equal(v,ctrl['head'][:l])
        else:
            ix=p+np.arange(b)*t+lens-1
            r.append(ref[ix]);h.append(tr.direction(x[ix],1024,40)[0])
    np.savez(tmp/f'ends-{tag}',index=indices,ref=np.concatenate(r),head=np.concatenate(h),inputs=sha(tokens))
def scores():
    ref=np.empty((1024,n),dtype=float);h=np.zeros((1024,n),dtype='<i8')
    seen=[]
    for j in range(2):
        a=np.load(tmp/f'ends-{j}.npz')
        ix=a['index'];seen+=list(ix)
        ref[ix]=a['ref'];h[ix]=a['head']
    assert sorted(seen)==list(range(1024))
    gain=np.load(work/'ffn'/(model+'-tied.npz'))['gain'].reshape(n)
    ref=ref/np.sqrt(np.mean(ref*ref,axis=1,keepdims=True)+1e-6)*gain
    assert (np.sum(h*h,axis=1)<=d.J).all()
    y=h*bits(gain,10)
    logit=np.full((2,1024,4),np.nan);top=np.full((2,1024),-np.inf)
    best=np.empty((2,1024),int);total=np.zeros_like(top);u=np.zeros(1024)
    first=0
    for v in read('cover-ranges'):
        if v['model']!=model:continue
        raw=(work/'ffn/embedding'/f"{model}-{v['offset']}-{v['stop']}.bf16").read_bytes()
        assert sha(raw)==v['sha256'] and first==int(v['first'])
        w=bf(raw,(int(v['rows']),n)).astype(float)
        W=bits(w,12)
        assert maxmag(W)*maxmag(y)*n+2**21<2**53
        for i in range(0,len(w),2048):
            l,r=first+i,first+min(i+2048,len(w))
            a=ref@w[i:i+2048].T
            b=y.astype(float)@W[i:i+2048].astype(float).T
            assert np.array_equal(b[14,::251],W[i:i+2048:251]@y[14])
            b=np.floor((b+2**21)*2.**-22)*2.**-10
            u+=(np.exp(a)*(a-b)).sum(axis=1)
            for j,m in enumerate([a,b]):
                assert -500<m.min() and m.max()<500
                ix=m.argmax(axis=1)
                val=m[np.arange(1024),ix]
                mask=val>top[j]
                best[j,mask]=l+ix[mask]
                top[j,mask]=val[mask]
                total[j]+=np.exp(m).sum(axis=1)
                part=np.flatnonzero((letters>=l)&(letters<r))
                logit[j][:,part]=m[:,letters[part]-l]
        first+=len(w)
    assert first==151936 and np.isfinite(logit).all()
    kl=u/total[0]+np.log(total[1]/total[0])
    assert kl.min()>-1e-10
    results=[]
    for i,(split,key,target,shift,ids) in enumerate(rows):
        r=dict(split=split,id=key,target=target,shift=shift,tokens=len(ids),prompt=sha(np.array(ids,'<i4')),KL=kl[i])
        for j,name in enumerate(['ref','head']):
            m=logit[j,i]
            r.update({name+'_'+c:y for c,y in zip('ABCD',m,strict=True)})
            r[name+'_mass']=np.exp(m).sum()/total[j,i]
            r[name+'_winner']=best[j,i]
            r[name+'_free']=int(best[j,i]==letters[(target-shift)%4])
        results.append(r)
    save('choices4',results)
if __name__=='__main__':
    rows,letters=tasks()
    print('panel',len(rows),sum(len(t[-1]) for t in rows),letters,sha(json.dumps(rows).encode()),flush=True)
    order=sorted(range(len(rows)),key=lambda i:len(rows[i][4]))
    del tr.X
    if sys.argv[7:]!=['score']:
        for j in range(2):decode(order[j::2],j)
    scores()
