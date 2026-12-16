"""I0499. Exact displacement sites on complete, hash-checked attention histories."""
from pathlib import Path
from collections import Counter
import gc,json,math,sys
import numpy as np
import pyarrow.parquet as pq
import mlx.core as mx
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"unit-reasoning"))
import rollout as g
from rollout import work,out,z,uc,run,write,sha

tag='group17p10'
base=1<<17
def token_hash(s):return sha(np.asarray(s,'<i4'))
frozen=work.parent/'answer-proof/fixed.json'
assert sha(frozen.read_bytes())=='0d37d9075591d17a3be70bd4583e5e63c0386bf853fec6d78bbca31116ec80cc'
fixed=json.loads(frozen.read_bytes())
assert len(fixed)==64 and sum(len(p)+len(s)-1 for _,p,s in fixed)==22956
assert sum(len(s) for _,p,s in fixed)==17375
for (j,p,s),r in zip(fixed,uc.read('answer-proof/fixed.csv'),strict=True):
    assert int(r['item'])==j and token_hash((p+s)[:-1])==r['input_sha256']
    assert token_hash(p)==r['prompt_sha256'] and token_hash(s)==r['response_sha256']
data=sorted(pq.read_table(g.file).to_pylist(),key=lambda x:sha(x['question'].encode()))
tasks=[]
for j,r in enumerate(data[256:],256):
    truth=int(r['answer'].split('#### ')[-1].replace(',',''))
    msg=r['question']+'\nPlease reason step by step, and put your final answer within \\boxed{}.'
    prompt=run.tok.apply_chat_template([{'role':'user','content':msg}],tokenize=False,
                         add_generation_prompt=True,enable_thinking=False)
    tasks.append((j,sha(r['question'].encode()),truth,run.tok.encode(prompt,add_special_tokens=False)))
tasks.sort(key=lambda r:(len(r[-1]),r[0]))
key=sha(json.dumps(tasks).encode())
assert key=='eca272df8e3cec914fb3ce26759c9a40083472587132bf51d2d79575f84d20ae'
items={int(r['item']):r for r in uc.read('quality-confirm/items.csv') if r['mode']==tag}
histories=[]
for start in range(0,len(tasks),g.batch):
    stamp,arm,answers,peaks=json.loads((work/f'{tag}-{start}.json').read_text())
    assert stamp==key and arm==tag
    for (j,h,_,p),s,d in zip(tasks[start:start+g.batch],answers,peaks,strict=True):
        r=items[j]
        assert h==r['question_sha256'] and token_hash(s)==r['token_sha256']
        assert (len(p),len(s),d,int(d>=base))==tuple(int(r[k]) for k in ('prompt','generated','gap','overflow'))
        histories.append((j,p,s,d))
assert len(items)==len(histories)==1063 and sum(d>=base for j,p,s,d in histories)==316
T={int(r['n']):int(r['T']) for r in uc.read('unit-calibration/labels.csv') if r['mode']==tag}
n={(int(r['layer']),int(r['group'])):int(r['n']) for r in uc.read('unit-calibration/placement.csv') if r['mode']==tag}
assert len(n)==224 and max(T.values())==56026
m,fresh=g.build(tag)
assert m.width_code==base
exp=np.array(m.exp).reshape(6,-1)
assert all(sha(tab)==r['table'] for tab,r in zip(exp,[r for r in uc.read('unit-calibration/labels.csv') if r['mode']==tag],strict=True))
# Every forced occurrence can be named in a triangular domain of size N.
def positions(t):return 448*t*(t+1)//2
def nbytes(b):return (int(b)+7)//8
def leb(k):return max(1,(int(k).bit_length()+6)//7)
def runs(a,B,low):
    # Minimum number of nonempty intervals per 1D line, clipped to its forced hull.
    hi=a>=B
    ans=span=0
    for i in np.flatnonzero(hi.any(1)):
        f=np.flatnonzero(hi[i])
        gaps=np.cumsum(a[i]<low)[f]
        starts=np.r_[0,np.flatnonzero(np.diff(gaps))+1]
        ends=np.r_[starts[1:]-1,len(f)-1]
        ans+=len(starts)
        span+=int((f[ends]-f[starts]+1).sum())
    return ans,span

def describe(t,raw,peak,B,L):
    N=positions(t)
    k=rows=cols=h=qnum=qspan=knum=kspan=0
    layers=set()
    cnt=Counter()
    level=max(0,(peak-B+L)//L)
    assert 0<L<=B-max(T.values())
    for l,j,a in raw:
        if a.max()<B:continue
        z=T[n[l,j//2]]
        i,u=np.nonzero(a>=B)
        b=a[i,u]
        c=1+(b-B)//L
        rem=b-c*L
        assert np.all((u<=i)&(c<=level)&(z<=rem)&(rem<B))
        assert np.all(exp[sorted(T).index(n[l,j//2]),rem]==0)
        cnt[l,j]=len(i)
        h+=1
        k+=len(i)
        layers.add(l)
        rows+=len(np.unique(i))
        cols+=len(np.unique(u))
        if level==1:
            ct,span=runs(a,B,z+L)
            qnum+=ct
            qspan+=span
            ct,span=runs(a.T,B,z+L)
            knum+=ct
            kspan+=span
    assert bool(k)==bool(level) and h==len(cnt)
    common=1+leb(k)+(leb(level) if level>1 else 0)
    cb=max(0,level-1).bit_length()
    bits=(N-1).bit_length()
    direct=common+nbytes(k*(bits+cb)) if k else 1
    enum=common+nbytes((math.comb(N,k)-1).bit_length()+k*cb) if k else 1
    def runs_bytes(v):
        if not k:return 1
        if level>1:return ''
        return 1+leb(v)+nbytes(v*(bits+(t-1).bit_length()))
    qbytes,kbytes=runs_bytes(qnum),runs_bytes(knum)
    best=min(w for w in (direct,enum,qbytes,kbytes) if w!='')
    return dict(width=B,step=L,peak=peak,levels=level,count=k,layers=len(layers),heads=h,rows=rows,cols=cols,
       row_runs=qnum if level<=1 else '',row_span=qspan if level<=1 else '',
       col_runs=knum if level<=1 else '',col_span=kspan if level<=1 else '',
       direct=direct,rank=enum,row_bytes=qbytes,col_bytes=kbytes,best=best),cnt

def replay(p,s,width):
    raw=[]
    highs=[]
    def collect(q,k,v,mask):
        l=len(highs)
        t=q.shape[1]
        assert q.shape[0]==16 and t==k.shape[1]==len(p)+len(s)-1
        scores=z.qwen.dot(q,k,wide=True)
        high=mx.max(mx.where(mask,scores,-(1<<62)),axis=-1,keepdims=True)
        gap=mx.where(mask,high-scores,0)
        ix=mx.minimum(gap,base-1).astype(mx.int32)+m.base[l]
        e=mx.where(mask,m.exp[ix],0)
        mass=mx.sum(e.astype(mx.int64),axis=-1,keepdims=True)
        num=z.qwen.dot(e,v.transpose(0,2,1),wide=True)
        extra=z.att.adjust(mass)
        anchor=mx.repeat(v,m.heads//m.groups,axis=0)
        y=z.qwen.divide(num+extra*anchor,mass+extra)
        a=mx.max(gap,axis=(1,2))
        mx.eval(y,a)
        h=np.array(a)
        highs.append(int(h.max()))
        for j in np.flatnonzero(h>=width):
            raw.append((l,int(j),np.array(gap[int(j)])))
        return y
    m.attention_output=collect
    m((p+s)[:-1],fresh(),0)
    assert len(highs)==28
    return max(highs),raw

cache=work.parent/'repair-history'
cache.mkdir(exist_ok=True)
stamp=sha(Path(__file__).read_bytes())
rows,detail=[],[]
for panel,data in [('fixed',[(j,p,s,None) for j,p,s in fixed]),('generated',histories)]:
    plans=[(base,34800),(base,75046)]
    if panel=='fixed':plans.append((110949,54923))
    for idx,(j,p,s,d) in enumerate(data):
        t=len(p)+len(s)-1
        ident=dict(panel=panel,item=j,prompt=len(p),response=len(s),inputs=t,live=positions(t),
                   token_sha256=token_hash(p+s))
        path=cache/f'{panel}-{j}.json'
        old=json.loads(path.read_bytes()) if path.exists() else {}
        if old.get('key')!=[ident,stamp,d]:
            if d is None or d>=base:
                top,raw=replay(p,s,min(b for b,l in plans))
                assert d is None or top==d,(idx,j,d,top)
            else:top,raw=d,[]
            old=dict(key=[ident,stamp,d],rows=[],entries=[])
            for B,L in plans:
                info,counts=describe(t,raw,top,B,L)
                old['rows'].append({**ident,**info})
                for (l,h),k in counts.items():
                    old['entries'].append(dict(panel=panel,item=j,width=B,step=L,layer=l,head=h,unit=n[l,h//2],count=k))
            del raw
            tmp=path.with_suffix('.partial')
            tmp.write_text(json.dumps(old))
            tmp.replace(path)
        rows.extend(old['rows'])
        detail.extend(old['entries'])
        if (idx+1)%16==0 or idx+1==len(data):
            print(panel,idx+1,old['rows'][0]['peak'],old['rows'][0]['count'],flush=True)
            mx.clear_cache()
            gc.collect()
write(out/'histories.csv',rows)
if detail:write(out/'heads.csv',detail)
sums=[]
for panel,B,L in sorted(set((r['panel'],r['width'],r['step']) for r in rows)):
    u=[r for r in rows if (r['panel'],r['width'],r['step'])==(panel,B,L)]
    result=dict(panel=panel,width=B,step=L,n=len(u),peak=max(r['peak'] for r in u),
        affected=sum(r['count']!=0 for r in u),multi=sum(r['levels']>1 for r in u),
        max_count=max(r['count'] for r in u),max_best=max(r['best'] for r in u))
    for s in 'inputs response live count layers heads rows cols row_runs row_span col_runs col_span direct rank row_bytes col_bytes best'.split():
        result[s]=sum(r[s] for r in u) if all(r[s]!='' for r in u) else ''
    assert result['count']==sum(r['count'] for r in detail if (r['panel'],r['width'],r['step'])==(panel,B,L))
    sums.append(result)
    print(result)
write(out/'summary.csv',sums)
