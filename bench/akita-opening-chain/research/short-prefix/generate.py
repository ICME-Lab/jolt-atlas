"""I0543. Sample the same fixed once24 arithmetic checked on the complete histories."""
from pathlib import Path
folder=Path(__file__).resolve().parents[1]
level=(folder/'level-history/quality.py').read_text()
exec(level[:level.index('\nstamp=')])
exec(level[level.index('def intgrid'):level.index('def hostcheck')])
from metal import boundaries,direction
from mlx_lm.models.cache import BatchKVCache
import csv, pyarrow.parquet as pq
for sibling in ('unit-reasoning','quality-confirm'):
    sys.path.insert(0,str(folder/sibling))
import rollout as g
from rollout import uc
from compare import interval,upper,D

tag='once24'
confirm=work.parent/'quality-confirm'
prior=(folder/'shared-slopes/generate.py').read_text()
stamp=sha(b''.join(f.read_bytes() for f in (Path(__file__),Path(__file__).with_name('metal.py'),
    Path(g.__file__),Path(reg.__file__),Path(cm.__file__),folder/'level-history/quality.py',
    folder/'prefix-history/quality.py',folder/'shared-slopes/generate.py'))+panel)
exec(prior[prior.index('# Reuse the task'):prior.index('cpp=ct.')])
exec(prior[prior.index('def cached'):prior.index('if __name__')].replace(
    'assert int(e[0])<=1<<56 and int(e[1])<=1<<24',
    'assert e[5]==0 and 65536<=-e[1]<=e[0] and e[2]<1<<48 and e[3]<=32768 and e[4]<=1,e'))

def build():
    m,_,_=cm.make('r20')
    m.__class__=Replay
    m.inspect=False
    m.mass_bits,m.A,m.exp=12,4096,mx.array(table(12))
    assert m.K==1 and not m.track
    m.emb=m.weights['model.embed_tokens.weight']
    m.ff=[]
    stages=prepare(m)
    assert list(csv.DictReader((out/'digests.csv').open()))==read('level-history/digests.csv')
    layers=[r for r in read('level-ffn/layers.csv') if (r['E'],r['u'],r['d'],r['f'],r['s'],r['L'])==('24','9','9','5','3','1')]
    heads=[r for r in read('folded-prefix/heads.csv') if r['h']=='10']
    for i,(w,l,a) in enumerate(zip(stages,layers,heads,strict=True)):
        assert i==int(l['layer'])==int(a['layer'])
        assert int(l['cap'])<1<<61 and int(a['p14'])<1<<61 and int(a['v'])<1<<31
        u=digits(w[4],9,3,1)
        d=digits(w[6],9,3,1)
        mx.eval(*u,*d)
        # A split before the Down projection leaves both operands in signed i32.
        G,U,V=[reg.envelope(np.array(z),8) for z in (w[3],*u)]
        hi=max(int(a)*((int(g)+512)>>10)+int(c)*((int(g)+4096)>>13)
               for g,a,c in zip(G,U,V,strict=True))
        assert hi<1<<53 and int(G.max())<1<<53
        m.ff.append(([w[j,10] for j in (0,1,2)],w[3],u,d))
    m.label={}
    grid=np.arange(-(16<<18),(16<<18)+1,dtype=float)/(1<<18)
    z=grid/(1+np.exp(-grid))
    for f in (5,8):
        arr=np.floor(np.ldexp(z,f)+.5).astype('<i4')
        assert sha(arr)==next(r['sha256'] for r in read('level-history/tables.csv') if int(r['f'])==f)
        m.label[f]=mx.array(arr)
    return m

def forward(m,inputs,cache,start,skip,rope,targets=1,check=None):
    h,n=inputs.shape
    pos=mx.arange(start,start+n)[None,:]
    assert start+n<=4096 and targets<=n
    m.rope_tables=tuple(r[mx.maximum(0,pos-skip[:,None]).reshape(-1)] for r in rope)
    j=mx.arange(start+n)[None,None,:]
    live=((j>=skip[:,None,None])&(j<=pos[:,:,None]))|(j==pos[:,:,None])
    mask=mx.repeat(live,16,axis=0)
    x=m.emb[inputs.reshape(-1)].astype(mx.int64)<<24
    m.skips=skip
    assert not m.counters
    stats=[]
    def stage(z,b):
        y,a=direction(z,b)
        if check is not None:
            mx.eval(z,y,a)
            w=np.ascontiguousarray(np.array(z),dtype='<i8')
            expected=np.empty(z.shape,np.int32)
            log=np.empty((len(w),22),np.int64)
            norm(12,b,len(w),w.ctypes.data,expected.ctypes.data,log.ctypes.data)
            assert np.array_equal(expected,np.array(y)) and not log[:,14].any()
            info=np.array(a)
            assert np.array_equal(info[:,0],log[:,0]) and np.array_equal(info[:,4],log[:,7])
            assert np.array_equal(info[:,2],abs(w).max(1)) and np.array_equal(info[:,3],log[:,11])
            check.update(expected)
            check.update(log)
        stats.append(a)
        return y
    for l,(Q,G,U,V) in enumerate(m.ff):
        att=f'model.layers.{l}.self_attn.'
        a=stage(x,10)
        def part(i,count,side):
            y=rnd(dot(a,Q[i]),16).reshape(h*n,count,128)
            if i<2:y=m.rotary(m.norm(y,att+side+'_norm'),0)
            return y.reshape(h,n,count,128).transpose(0,2,1,3)
        q=part(0,16,'q').reshape(h*16,n,128)
        k,v=cache[l].update_and_fetch(part(1,8,'k'),part(2,8,'v'))
        y=m.attention_output(q,k.reshape(h*8,start+n,128),v.reshape(h*8,start+n,128),mask)
        y=y.reshape(h,16,n,128).transpose(0,2,1,3).reshape(h*n,2048)
        x=x+mat(y,m.weights[att+'o_proj.weight'])
        H=stage(x,8)
        gate=dot(H,G)
        u0,u1=[dot(H,w) for w in U]
        t=16<<18
        ix=(mx.clip(gate,-t,t)+t).astype(mx.int32)
        c,f=[mx.where(gate < -t,0,mx.where(gate>t,integer(gate,18-b),m.label[b][ix])).astype(mx.int64)
             for b in (5,8)]
        x=x+mat(u0*f+u1*c,V[0])+mat(u0*c,V[1])
    y=stage(x,10).reshape(h,n,1024)[:,-targets:].reshape(h*targets,1024)
    u=y*m.weights['model.norm.weight']
    out=qwen.dot(u[None],m.emb[None],shift=20)[0].astype(mx.float32)/1024
    assert len(stats)==57 and len(m.counters)==28
    e=mx.max(mx.concatenate(stats),axis=0)
    p=mx.max(mx.stack(m.counters),axis=0)
    m.counters.clear()
    m.skips=None
    return out,e,p

class Replay(cm.Projected):
    def __call__(self,ids,prior,one):
        # Fresh unpadded prefill through the new prediction on the cache audit.
        prior.extend(ids)
        y,e,_=forward(self,mx.array([prior]),[BatchKVCache([0]) for _ in range(28)],0,
                      mx.array([0]),self.rope_tables)
        mx.eval(y,e)
        assert one==1 and int(e[5])==0
        return y

def histories(m):
    rope=m.rope_tables
    rows=[]
    prev=[r for r in read('level-history/items.csv') if r['rule']==tag]
    for i,((item,p,s),r) in enumerate(zip(fixed,prev,strict=True)):
        assert int(r['item'])==item
        seq=(p+s)[:-1]
        n,t=len(s),len(seq)
        sig=hashlib.sha256()
        y,e,a=forward(m,mx.array([seq]),[BatchKVCache([0]) for _ in range(28)],0,mx.array([0]),rope,n,sig)
        z=lp(y)
        loss=-z[mx.arange(n),mx.array(s)]
        pred=mx.argmax(z,axis=1)
        gap=mx.max(a)
        mx.eval(pred,loss,gap,e)
        hs=sha(np.array(pred).astype('<i4'))
        delta=abs(np.array(loss).mean(dtype=float)-float(r['nll']))
        assert hs==r['pred_sha256'] and sig.hexdigest()==r['digest'] and delta<1e-7
        assert int(gap)==int(r['gap']) and int(e[5])==0 and int(e[2])==int(r['x_peak'])
        rows.append(dict(item=item,inputs=t,targets=n,values=57*t*1024,gap=int(gap),
            peak=int(e[2]),nll_diff=delta,digest=sig.hexdigest(),pred_sha256=hs))
        if i%8==7:
            print('fixed',i+1,flush=True)
            mx.clear_cache()
            gc.collect()
    write(out/'fixed.csv',rows)
    m.rope_tables=rope

energy,peaks=[],[]
def collect(m,inputs,cache,start,skip,rope):
    y,e,a=forward(m,inputs,cache,start,skip,rope)
    mx.async_eval(y,e,a)
    energy.append(e)
    peaks.append(a)
    return y

if __name__=='__main__':
    checks=boundaries()
    print('boundary',checks,flush=True)
    write(out/'boundary.csv',checks)
    bf,base=cached('base')
    control,old=cached('r20')
    m=build()
    histories(m)
    g.batched=collect
    outputs,gaps,stats=[],[],[]
    for start in range(0,len(tasks),g.batch):
        x,p,info=run_batch(start,m,list)
        outputs.extend(x)
        gaps.extend(p)
        stats.append(dict(start=start,n=len(p),maximum=info[0],minimum=-info[1],x=info[2],
                          code=info[3],second=info[4],error=info[5],address=max(p)))
        print('complete',len(outputs),'gap',max(gaps),'stats',info,flush=True)
    group=g.stats(tag,tasks,outputs,bf)
    for row,gap in zip(group,gaps,strict=True):
        row.update(gap=gap,overflow=int(gap>=131072),eligible=int(gap<131072)*row['correct'])
    assert all(int(x['item'])==int(y['item'])==z['item'] for x,y,z in zip(base,old,group,strict=True))
    write(out/'batches.csv',stats)
    write(out/'items.csv',base+old+group)
    compare({'base':base,'r20':old,tag:group})
