"""I0568. Price each exact graph and its extra tied input column."""
import csv,hashlib,json,math,random,struct,sys
from pathlib import Path
import numpy as np
import mlx.core as mx
if not __debug__:raise RuntimeError("assertions required")
v,replay,out=map(Path,sys.argv[1:])
def records(name):
    with (out.parent/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def save(name,rows):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def sha(b):return hashlib.sha256(b).hexdigest()
def power(n):return 1<<(n-1).bit_length()
def cover(neighbor):
    # Start from times. An uncovered alternating path augments a matching.
    mr={}
    def augment(t,seen):
        for i in neighbor[t]:
            if i in seen:continue
            seen.add(i)
            if i not in mr or augment(mr[i],seen):
                mr[i]=t
                return True
        return False
    for t in range(len(neighbor)):augment(t,set())
    mt={t:i for i,t in mr.items()}
    assert len(mt)==len(mr) and all(i in neighbor[t] for t,i in mt.items())
    times=set(range(len(neighbor)));seen=times-set(mt);todo=list(seen)
    ids=set()
    while todo:
        t=todo.pop()
        for i in neighbor[t]:
            if mt.get(t)==i or i in ids:continue
            ids.add(i)
            assert i in mr
            if mr[i] not in seen:
                seen.add(mr[i]);todo.append(mr[i])
    selected=times-seen
    assert all(t in selected or i in ids for t,g in enumerate(neighbor) for i in g)
    assert len(selected)+len(ids)==len(mr)
    return selected,ids,sorted(mt.items())
K=1024;V=151936;P=2**64-59
mx.set_cache_limit(512<<20)
wi=np.fromfile(v/'private/W','<i2').reshape(V,K)
assert sha(wi)==records('vocabulary-blocks/weights')[0]['embedding']
W=mx.array(wi).astype(mx.float32).T
mx.eval(W)
meta=(v/'public/model').read_bytes()
gamma=np.frombuffer(meta,'<i2',K).astype(np.int64)
radius=np.frombuffer(meta,'<u2',V,2*K).astype(np.int32)
assert np.array_equal(radius,[math.isqrt(int(s)-1)+1 if s else 0 for s in (wi.astype(np.int32)**2).sum(1)])
reference={(int(r['item']),int(r['scale'])):r for r in records('vocabulary-blocks/items') if r['rule']=='cap'}
panel={(int(r['item']),r['mode']):r for r in records('vocabulary-proof/panel')}
def score(item,y,input_ids,scale,typ,G):
    rng=random.Random(34+item+scale)
    time,ids,match=cover(G)
    k=len(match)
    count=sum(map(len,G))
    all_ids=sorted(set().union(*map(set,G)))
    multiple=idcount=0;rows={};cols={}
    # A single deterministic choice at double-covered edges.
    for t,near in enumerate(G):
        for i in near:
            multiple+=int(t in time and i in ids)
            if t in time:cols.setdefault(t,[]).append(i)
            else:rows.setdefault(i,[]).append(t);idcount+=1
    assert set(rows)==ids and set(cols)==time
    # Two projected channels. Test both star arms and the cross terms.
    chans=rng.sample(range(K),2)
    sample={i:[int(wi[i,j]) for j in chans] for i in all_ids}
    ys=[[int(r[j]) for j in chans] for r in y]
    tags={(i,t):rng.randrange(P) for t,g in enumerate(G) for i in g}
    if typ=='tied':
        c=[rng.randrange(P) for _ in chans];ys.append(c)
        eta=rng.randrange(P)
        p=[rng.randrange(P) for _ in input_ids]
        for i in G[-1]:tags[i,len(y)]=0
        for i,z in zip(input_ids,p):tags[i,len(y)]=(tags[i,len(y)]+eta*z)%P
        for j in range(2):
            assert (sum(tags[i,len(y)]*sample[i][j] for i in G[-1])-eta*sum(z*sample[i][j] for z,i in zip(p,input_ids)))%P==0
    chosen={i:rng.randrange(P) for i in sorted(ids)}
    used={t:rng.randrange(P) for t in sorted(time)}
    a=chosen.copy();b=used.copy()
    for (i,t),z in tags.items():
        if t in time:a[i]=(a.get(i,0)+used[t]*z)%P
        else:b[t]=(b.get(t,0)+chosen[i]*z)%P
    for j in range(2):
        lhs=sum(z*sample[i][j]*ys[t][j] for (i,t),z in tags.items())%P
        stars=[(sample[i][j],sum(tags[i,t]*ys[t][j] for t in g),chosen[i]) for i,g in rows.items()]
        stars+=[(sum(tags[i,t]*sample[i][j] for i in g),ys[t][j],used[t]) for t,g in cols.items()]
        assert lhs==sum(x*u for x,u,_ in stars)%P
        assert (sum(x*l for x,_,l in stars)-sum(z*sample[i][j] for i,z in a.items()))%P==0
        assert (sum(u*l for _,u,l in stars)-sum(z*ys[t][j] for t,z in b.items()))%P==0
    seen=len({i//32 for i in all_ids})
    cert=[G,sorted(time),sorted(ids),match]
    rec=dict(item=item,scale=scale,arm=typ,targets=len(y),live_input=len(input_ids),distinct_input=len(set(input_ids)),
       edges=count,times=len(G),ids=len(all_ids),match=k,stars_id=len(ids),stars_time=len(time),
       double_covered=multiple,id_terms=idcount,time_terms=count-idcount,
       padded_edges=power(count),padded_time=power(len(G)),padded_ids=power(len(all_ids)),padded_stars=power(k),
       first_rows=32*seen,blocks=seen,certificate=sha(json.dumps(cert,separators=(',',':')).encode()))
    return rec
result=[]
for j,line in enumerate(records('vocabulary-proof/sources')):
    item=int(line['item']);n=int(line['targets']);p=int(line['prompt'])
    raw=(v/'public'/str(item)).read_bytes()
    assert sha(raw)==line['source_sha256'] and struct.unpack_from('<3I',raw)==(item,p,n)
    sequence=list(struct.unpack_from(f'<{p+n}I',raw,12))
    live=sequence[:-1]
    H=np.frombuffer(raw,dtype='<i4',offset=12+(p+n)*4).reshape(n,K)
    y=H*gamma
    fixed=np.load(replay/f'row-{j}.npz')
    pol,z,idx=fixed['policy'],fixed['z'],fixed['ids']
    assert np.array_equal(fixed['h'],H)
    leaders=[set(map(int,idx[t,:pol[t,5]])) for t in range(n)]
    T=np.array([(1<<20)*min(int(pol[t,6]),int(z[t,pol[t,5]-1])-1)+524287 for t in range(n)])
    for scale in [786432,524288]:
        q=(y+scale//2)//scale
        rem=((y-scale*q)**2).sum(1)
        e=np.array([(math.isqrt(int(a)-1)//scale+1) if a else 0 for a in rem],dtype=np.int32)
        assert (q*q).sum(1).max()<=1024**2 and e.max()<=16
        Q=mx.array(q.astype(np.int32)).astype(mx.float32)
        G=[];neg=high=0
        for lo in range(0,n,64):
            a=slice(lo,lo+64)
            dots=np.array(Q[a]@W,dtype=np.int32)
            cap=(T[a]//scale).astype(np.int32)
            r=cap[:,None]-e[a,None]*radius-dots
            low=r<0;neg+=int(low.sum());high+=int((r>=65536).sum())
            for t,mask in enumerate(low,lo):G.append(sorted(leaders[t]|set(map(int,np.flatnonzero(mask)))))
        ref=reference[item,scale]
        assert (neg,high)==(int(ref['negative']),int(ref['high']))
        used=sum(map(len,G))
        assert used==int(ref['leaders'])+int(ref['extra'])==int(panel[item,'direct' if scale==786432 else 'dyadic']['original'])
        bare=score(item,y,live,scale,'output',G)
        tied=score(item,y,live,scale,'tied',G+[sorted(set(live))])
        assert tied['match']-bare['match'] in (0,1)
        result.extend([bare,tied])
    print(j+1,item,n,*(x['match'] for x in result[-4:]),flush=True)
assert len(result)==256
save('items',result)
summary=[]
for scale in [786432,524288]:
    for arm in ['output','tied']:
        a=[x for x in result if x['scale']==scale and x['arm']==arm]
        assert len(a)==64
        rec=dict(scale=scale,arm=arm)
        for k in list(a[0])[3:-1]:rec[k]=sum(x[k] for x in a)
        rec['beats_smaller_side']=sum(x['match']<min(x['ids'],x['times']) for x in a)
        rec['beats_smaller_padded']=sum(x['padded_stars']<min(x['padded_ids'],x['padded_time']) for x in a)
        rec['tied_doublings']=sum(u['padded_stars']>t['padded_stars'] for u,t in zip(a,[x for x in result if x['scale']==scale and x['arm']=='output']))
        summary.append(rec)
        print(rec)
save('summary',summary)
