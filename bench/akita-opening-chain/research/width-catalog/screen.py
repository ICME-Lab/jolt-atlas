"""Bind catalog shapes to exact low digits and sorted point corrections."""
from pathlib import Path
import csv,hashlib,sys
import numpy as np
folder=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(folder/'folded-prefix'))
import registered as reg
model,work,out=map(Path,sys.argv[1:])
if not __debug__:raise RuntimeError('enable assertions')
def read(p):
    with (out.parent/p).open() as f:return list(csv.DictReader(f))
def sha(a):return hashlib.sha256(a).hexdigest()
n=1024
def blocks():
    data=read('deferred-updates/model.csv')[0]
    e=np.memmap(work.parent/'vocabulary-proof/private/W','<i2','r',shape=(151936,n))
    d=np.memmap(work.parent/'deferred-updates/weights','<i2','r',shape=(224,n,n))
    assert sha(e)==data['vocabulary'] and sha(d)==data['tail']
    for i in range(149):
        a=np.zeros((n,n),'<i4')
        b=e[i*n:(i+1)*n]
        a[:len(b)]=b
        yield 'E',a
    for i,t in enumerate(read('deferred-updates/tiles.csv')):
        assert sha(d[i])==t['weight_sha256']
        yield t['op'],d[i].astype('<i4')
    raw=reg.read(model)
    inner={(int(t['layer']),t['op']):t['sha256'] for t in read('deferred-updates/inner.csv')}
    for i in range(28):
        def get(s):return raw(f'model.layers.{i}.'+s)
        gain=get('post_attention_layernorm')
        g=reg.pack(get('mlp.gate_proj')*gain,10)[0]
        u=reg.grid(get('mlp.up_proj')*gain,12)
        a=(u+4)>>3
        for op,w in [('G',g),('U0',a),('U1',u-8*a)]:
            assert sha(w)==inner[i,op] and w.shape==(3072,n)
            for piece in w.reshape(3,n,n):yield op,piece
def signed(w,b):
    mask=(1<<b)-1
    mid=1<<(b-1)
    # Verify the dense code plus all corrections for each changed coordinate.
    p=np.flatnonzero((w>=mid)|(w< -mid))
    v=w.ravel()[p]
    a=((v+mid)&mask)-mid
    k=(v+mid)>>b
    assert (k!=0).all() and np.array_equal(a+(k<<b),v)
    assert ((-mid<=a)&(a<mid)).all() and ((-32768<=k)&(k<32768)).all()
    return len(p),int(abs(k).max(initial=0))
def applicable(scope,lo,both):
    # Actual roles in the precommitted groups, then the final one.
    base=['E']
    if scope!='W':base+=['O','D0','D1']
    if scope=='WDU':base+=['G','U0','U1']
    result=[]
    if lo:result.append([x for x in base if x in ['D1','U1']])
    if both:result.append([x for x in base if x in ['E','D0','U0']])
    return result+[[x for x in base if not any(x in g for g in result)]]
roles={}
for i,(op,w) in enumerate(blocks()):
    a=roles.setdefault(op,dict(blocks=0,counts={},peak={}))
    a['blocks']+=1
    for b in ([3] if op in ('D1','U1') else [7,8,9,10,11,12,13,16]):
        cnt,k=signed(w,b)
        a['counts'][b]=a['counts'].get(b,0)+cnt
        a['peak'][b]=max(a['peak'].get(b,0),k)
    if i%100==99:print('blocks',i+1,flush=True)
assert i+1==625
profiles=read(out.resolve()/'profiles.csv')
rows=read(out.resolve()/'prices.csv')
assert len({t['case'] for t in rows})==len(rows)
staged=[]
for r in rows:
    label=r['case']
    if r['status']!='pass':continue
    scope,small,mid,top,how=label.split('-')
    groups=applicable(scope,int(small),int(mid))
    data=[p for p in profiles if p['case']==label]
    assert len(data)==len(groups)==int(r['groups'])
    ps=points=dense=0
    for idx,(p,ops) in enumerate(zip(data,groups,strict=True)):
        width=sum(roles[op]['blocks'] for op in ops)
        b=3 if ops[0] in ('D1','U1') else 8 if int(mid) and 'E' in ops else int(top)
        assert idx==int(p['index']) and width==int(p['width']),(label,idx,p,ops)
        h,basis=int(p['digits']),int(p['basis'])
        bound=1<<(b-1)
        assert int(p['negative'])>=bound and int(p['positive'])>=bound-1,(label,b,basis,h,p)
        if how=='pin':assert h==1 and b==basis
        ps+=width*h
        dense+=width*b*(n*n//8)
        # The three-bit planes fit all the wider contracts as well.
        points+=sum(roles[x]['counts'][3 if x in ('D1','U1') else b] for x in ops)
    assert ps==int(r['source_planes'])
    staged.append(dict(case=label,scope=scope,low=small,mid=mid,high=top,policy=how,points=points,
          list_bytes=points*6,packed_bytes=dense,source_digits=ps*n*n,**{k:r[k] for k in ('groups','root','total','setup','payload','catalog_bytes')}))
reg.save(out,'counts',[dict(role=k,blocks=v['blocks'],bits=b,exceptions=cnt,largest=v['peak'][b])
    for k,v in roles.items() for b,cnt in v['counts'].items()])
reg.save(out,'summary',staged)
print('validated',len(staged),'of',len(rows),'cases')
for scope in ('W','WD','WDU'):
    for t in staged:
        if t['scope']==scope and t['policy']=='auto' and t['low']=='0':
            print(t['case'],t['points'],t['source_digits']//(n*n),t['root'],t['total'],t['payload'])
