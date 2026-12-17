"""I0640. Independently price and exercise the two partial reductions with registered shifts."""
import csv,hashlib,struct,sys
from pathlib import Path
import numpy as np
if not __debug__:raise RuntimeError('enable checks')
out=Path(__file__).resolve().parents[2]/'results/qwen3-row-cost'
reg=Path(sys.argv[1]).read_bytes()
assert hashlib.sha256(reg).hexdigest()=='230f4dcab02aade2c47d3e1c1ee207a33b20beba2b9504293439e0b59998109c'
info=reg.split(b'1abed92325f49c66acfde605328f5688033afe4f70b7a2b3bf543a16d41c93ca',1)[1][:712616]
assert hashlib.sha256(info).hexdigest()=='dac4a386ac50a606e3bdb29f15ffa4f24faa26759645df708d3ff42e1d083ee0'
K=1024
shifts=np.frombuffer(info,'u1',112*K,2*K).reshape((112,K)).astype('i8')
assert shifts.max()<=15
edits=[]
for index,delta in struct.iter_unpack('<Ii',info[2*K+112*K+28*512+2*128*K+262144:][:24]):
    edits.append((index//(K*K),index//K%K,index%K,delta))
assert edits==[(726,527,1,-65536),(726,1014,1,-65536),(727,553,1,-65536)]
def save(path,rows):
    with (out/path).open('w') as f:
        w=csv.DictWriter(f,rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
layout=[]
def read(term,kind,tile,right=0,pair=-1):
    shift={0:0,1:0,2:1,3:2,6:3,7:3,8:3}.get((tile-149)%21) if tile>=149 else None
    sh=-1 if shift is None else ((tile-149)//21)*4+shift
    layout.append(dict(rid=len(layout),term=term,kind=kind,tile=tile,right=right,pair=pair,
                       extra=tile+3 if kind in ('up','down') else -1,shift=sh))
for i in range(112):read(i,'attention',149+21*(i//4)+i%4)
for i in range(149):
    read(112+i,'coarse',i)
for i in range(149):read(261+i,'final',i)
for i in range(84):
    a=149+21*(i//3)+i%3
    read(410+2*i,'gate',a+6)
    read(411+2*i,'up',a+9,0,i)
    read(411+2*i,'down',a+15,1,i)
for i in range(149):read(578+i,'embedding',i)
for i in range(56):read(727+i,'output',149+21*(i//2)+4+i%2,1,84+i)
assert len(layout)==867 and len({r['term'] for r in layout})==783
assert sum(r['pair']==-1 for r in layout)==643
assert sum(r['shift']>=0 for r in layout)==196
assert {r[k] for k in ('tile','extra') for r in layout if r[k]>=0}==set(range(737))
for row in layout:
    i=row['rid'];g=i-410
    term=i if g<0 else 410+2*(g//3)+int(g%3!=0) if g<252 else i-84
    right=(0<=g<252 and g%3==2) or term>=727
    pair=(term-410)//2 if 410<=term<578 and term%2 else 84+term-727 if term>=727 else -1
    assert (term,int(right),pair)==(row['term'],row['right'],row['pair'])
    assert pair<0 or row['shift']==-1
# Small-field synthetic folded rows. All shapes, masks, edits and tie indices are real.
P=257
rng=np.random.default_rng(640)
def sample(*shape):return rng.integers(0,P,size=shape,dtype=np.int64)
def eq(pt):
    w=np.ones(1,dtype='i8')
    for r in pt:w=np.r_[w*(1-r),w*r]%P
    assert int(w.sum())%P==1 and w[-1]==int(np.prod(pt.astype(object))%P)
    return w
def fold(x,r):return (x[...,::2]+r*(x[...,1::2]-x[...,::2]))%P
def product(a):return int(np.prod(a,axis=0).sum())%P
def reduce(table,pt,claim):
    t=table
    for r in pt:
        a=t[...,::2];b=t[...,1::2]
        left=product(a);delta=(b-a)%P;top=product(delta)
        if len(t)==2:k=top
        else:
            u,v,w=a;x,y,z=delta
            k=int((x*y*w+(x*v+u*y)*z).sum())%P
        claim=(left+r*(claim-2*left+(r-1)*k)+(r*(r*r-1)*top if len(t)==3 else 0))%P
        t=fold(t,r)
    return int(claim),t[...,0]
def trial(name):
    h=sample(8);q=sample(10);rho=sample(10)
    if name=='terms zero':h[:]=0
    if name=='padded slot':h[:]=1
    if name=='value slot':h[:]=[(110>>i)&1 for i in range(8)]
    if name=='column zero':q[6]=0
    if name=='column one':q[:]=1
    if name=='edit':q[:]=[1]+[0]*9;rho[:]=[(527>>i)&1 for i in range(10)]
    chi,y,r=eq(h),eq(q),eq(rho)
    dither=sample(3);z,lam,gamma=map(int,dither)
    if name=='zero scale':gamma=0
    if name=='zero mixer':lam=0
    w=sample(737,K)
    logical=w.copy()
    for tile,i,j,delta in edits:logical[tile,j]=(logical[tile,j]+r[i]*delta)%P
    projected=w@y%P
    for tile,i,j,delta in edits:projected[tile]=(projected[tile]+r[i]*y[j]*delta)%P
    assert np.array_equal(projected,logical@y%P)
    beta=sample(783);beta[727:]=1
    values=sample(56);lhs=np.r_[np.zeros(727,dtype='i8'),values];rhs=np.ones(783,dtype='i8')
    masks=np.ones((867,K),dtype='i8');mat=np.empty_like(masks);x=sample(867,K)
    for row in layout:
        i=row['rid'];w0=row['tile'];w1=row['extra'];si=row['shift']
        mat[i]=logical[w0] if w1<0 else (logical[w0]+z*logical[w1])%P
        if si>=0:masks[i]=(1<<shifts[si])%P
        (rhs if row['right'] else lhs)[row['term']]=np.sum(mat[i]*masks[i]*x[i])%P
    ids=np.r_[411:578:2,727:783]
    active=np.zeros((2,1,256),dtype='i8')
    active[0,0,:140]=beta[ids]*lhs[ids]%P;active[1,0,:140]=rhs[ids]
    initial=int(np.sum(lhs*beta*rhs))%P
    linear=(initial-product(active))%P
    goal,pair=reduce(active,h,initial)
    d=int(pair[1,0])
    assert (product(pair)+chi[-1]*linear)%P==goal
    tags=np.empty(867,dtype='i8')
    for row in layout:
        j=row['term'];k=row['pair']
        tags[row['rid']]=(lam*chi[k] if row['right'] else
            (chi[-1] if k<0 else d*chi[k])*beta[j])%P
    value=int(chi[84:140]@values)%P
    table=np.stack([mat,x,tags[:,None]*masks%P])
    goal=(goal+lam*d)%P
    assert (product(table)+d*value)%P==goal
    target,last=reduce(table,q,goal)
    assert (product(last)+y[-1]*d*value)%P==target
    known=secret=0
    for row in layout:
        i=row['rid'];a=row['tile'];b=row['extra']
        wr=(projected[a]+(z*projected[b] if b>=0 else 0))%P
        selector=(tags[i]*(masks[i]@y))%P
        mul=(gamma*wr*selector)%P
        assert wr==last[0,i] and selector==last[2,i]
        if row['kind'] in ('attention','coarse','gate','up'):secret+=mul*(x[i]@y%P)
        else:known+=mul*(x[i]@y%P)
    delayed=gamma*d*y[-1]*value%P
    assert (gamma*target-known-secret-delayed)%P==0
    return dict(test=name,theta=chi[-1],d=d,lam=lam,gamma=gamma,corner=y[-1],goal=goal,
                target=target,known=known%P,private=secret%P,delayed=delayed)
tests=[trial(v) for v in ['regular','terms zero','padded slot','value slot','column zero','column one',
                           'edit','zero scale','zero mixer']]
assert tests[2]['d']==0 and tests[0]['delayed']!=0
save('matrix-indices.csv',layout)
save('matrix-trials.csv',tests)
print(len(layout),len(tests),int(shifts.max()),edits)
