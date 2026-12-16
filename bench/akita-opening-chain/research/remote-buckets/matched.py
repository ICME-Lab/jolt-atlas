"""Compare identical counts per row using a growing recent window."""
from collections import deque
from experiment import *

def matched(ids,tag):
    W=cases[tag]
    t=len(ids)
    src=np.arange(t)
    dest,info=plan(ids,tag)
    x=np.full_like(dest,-1)
    past=set()
    # Assign public contiguous columns in insertion order. Reuse the
    # expired key's column whenever the width stays unchanged.
    queue=deque()
    bound=0
    for i in range(t):
        if i>=S+W:past.add(ids[i-W])
        low=max(S,i-W-len(past)+1)
        if i<S:slot=i
        elif queue and queue[0][0]<low:
            j,slot=queue.popleft()
            assert j==low-1
        else:slot=i if i<S else S+len(queue)
        if i>=S:queue.append((i,slot))
        live=(src<=i)&((src<S)|(src>=low))
        x[i,live]=src[live]
        opened=set(range(min(i+1,S)))|{v for _,v in queue}
        count=int(live.sum())
        assert opened==set(range(count)) and count==len(np.unique(dest[i,dest[i]>=0]))
        bound=max(bound,count)
    assert bound==info['max_slots']
    assert 192*t*(t+1)//2+256*int((x>=0).sum())==info['slots']
    return x,info['slots']

def summary(rows):
    save(out/'same-slots-items.csv',rows)
    total=[]
    keep=['kl','nll','correct','changed','strong_changed']
    for tag in ['token128','token96']:
        subset=[r for r in rows if r['tag']==tag]
        def col(k):return np.array([r[k] for r in subset])
        n=col('n')
        ix=np.random.default_rng(3171).integers(0,len(n),(30000,len(n)))
        r=dict(tag=tag,requests=len(n),positions=int(sum(n)),slots=int(sum(col('slots'))),
               peak=int(max(col('recent_gap'))),over=int(sum(col('recent_gap')>=131072)))
        for key in keep:
            factor=n if key in ('kl','nll') else 100
            a=col('tied_'+key)*factor
            b=col('recent_'+key)*factor
            r['tied_'+key]=a.sum()/n.sum()
            r['recent_'+key]=b.sum()/n.sum()
            r[key]=(a-b).sum()/n.sum()
            r[key+'_lo'],r[key+'_hi']=np.percentile((a-b)[ix].sum(1)/n[ix].sum(1),[2.5,97.5])
        total.append(r)
    save(out/'same-slots.csv',total)
    print(len(n),[round(r['kl'],7) for r in total],flush=True)

m,fresh=g.build('g26')
m.__class__=Tied
m.member=mx.array(np.repeat(local,2,axis=1)[:,:,None,None])
base,init,_=run.build('base')
rows=[]
for i,(item,p,s) in enumerate(tasks):
    path=work/f'equal-{i}.json'
    if not path.exists():
        original={r['mode']:r for r in json.loads((work/f'row-{i}.json').read_bytes())}
        ids=(p+s)[:-1]
        ref=logp(base(ids,init(),len(s)))
        mx.eval(ref)
        block=[]
        for tag in ('token128','token96'):
            dest,n=matched(ids,tag)
            control=original[tag]
            assert control['slots']==n and control['item']==item and control['n']==len(s)
            m.cols=mx.array(np.maximum(0,dest)[None])
            m.kept=mx.array((dest>=0)[None])
            m.layer,m.tag,m.gaps=0,'recent',[]
            recent=score(ref,logp(m(ids,fresh(),len(s))),s)
            assert m.layer==28
            row=dict(index=i,item=item,tag=tag,n=len(s),slots=n,recent_gap=int(mx.max(mx.stack(m.gaps)).item()))
            for k,v in recent.items():row['tied_'+k],row['recent_'+k]=control[k],v
            block.append(row)
        tmp=path.with_suffix('.part')
        tmp.write_text(json.dumps(block))
        tmp.replace(path)
    rows.extend(json.loads(path.read_bytes()))
    if i%8==7:summary(rows)
