"""Evaluate the pinned public table routine in isolation and check the full gate cover."""
import hashlib,math,struct,sys
import numpy as np
from pathlib import Path
p=Path(sys.argv[1])
source=(p/'integer_model/tables.py').read_text()
code=source[source.index('KEY_OFFSET_16 ='):source.index('@dataclass(')]
reference=dict(math=math,struct=struct)
exec(compile(code,'tables','exec'),reference)
policy={row.split()[0]:row.split()[1:] for row in (p/'policy.txt').read_text().splitlines() if row}
assert policy['gcl']==['1'] and 'eg' not in policy and 'smax' not in policy
ts=reference['silu_table'](8,4095)
assert reference['table_digest']([x+4096 for x in ts])==[int(policy['tsilu'+str(k)][0]) for k in range(8)]
ts=np.array(ts,'<i2')
assert (ts[128:384]==0).all() and (ts[32384+32768:32640+32768]==4095).all()
print('SiLU reference',hashlib.sha256(ts.tobytes()).hexdigest(),'2 x 256 endpoints')
slopes=[1,2,4,8,16,32,43]
rows=[(0,t,0,0) for t in range(-32768,32640)]
rows.extend((1,a,0,int(ts[32768+a-128])) for a in range(-32512,32512))
assert len(rows)==130432
m=1<<22
seen=np.zeros(2*m,dtype=np.int16)
seen[m-32512:m+32512]=1
t=np.arange(-32768,32640,dtype=np.int64)
for b in slopes:
    start=-256 if b<43 else -27264
    for flip in (0,1):
        for a in range(start,start+b):
            A,B,S=(-1-a,-b,0) if flip else (a,b,4095)
            rows.append((1,A,B,S))
            g=A+B*(65536+t)
            assert g.min()>=-m and g.max()<m
            index=256*np.clip(g//256,-127,127)+g%256-128
            assert (ts[32768+index]==S).all()
            seen[m+g]+=1
assert seen.min()>=1 and len(rows)==130644
assert len(set(rows))==len(rows)
rows.extend([rows[0]]*(131072-len(rows)))
raw=np.array(rows,dtype='<i4')
print('public rows',hashlib.sha256(raw.tobytes()).hexdigest(),len(rows),len(set(rows)),'effective')
for q in range(-m,m,1<<17):
    g=np.arange(q,q+(1<<17),dtype=np.int64)
    z=np.where(g<0,-1-g,g)
    v=np.where(z<32512,65408+g+32512,-1)
    t=np.zeros(len(g),dtype=np.int64)
    offset=130432
    for b in slopes:
        start=-256 if b!=43 else -27264
        c=(v==-1)&(z<start+b*98176)
        assert (z[c]>=start+32768*b).all()
        v[c]=offset+(z[c]-start)%b+(g[c]<0)*b
        t[c]=(z[c]-start)//b-65536
        offset+=2*b
    assert v.min()>=65408 and v.max()<130644 and t.min()>=-32768 and t.max()<=32639
    flag,A,B,S=raw[v].T
    assert (flag==1).all() and (A+B*(65536+t)==g).all()
    w=g-128
    low=((w+128)&255)-128
    high=(w-low)>>8
    assert high.min()>=-16384 and high.max()<16384
    assert (ts[32768+256*np.clip(high,-127,127)+low]==S).all()
assert -256+42+43*98175>=m
assert np.array_equal(raw[:65408,1],np.arange(-32768,32640))
print('covered',seen.size,'inputs, representations per key ignoring free central T',int(seen.min()),int(seen.max()))
print('tail pairs checked',2*sum(slopes)*65408,'central codes',65024,'scalar inputs',65408,'duplicate padding',428)
print('wrong upper start rejected, full typed table including padding defined')
