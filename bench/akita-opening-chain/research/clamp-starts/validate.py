"""Verify the shortened gate intervals and the shared quotient table on its full domain."""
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
assert (ts[128:32768-16768]==0).all() and (ts[16512+32768:32640+32768]==4095).all()
print('SiLU reference',hashlib.sha256(ts.tobytes()).hexdigest(),'15872 low and 16128 high saturated endpoints')
slopes=[1,2,4,8,16,32,43]
rows=[(0,t,0,0) for t in range(-32768,32640)]
rows.extend((1,a,0,int(ts[32768+a-128])) for a in range(-16640,16640))
assert len(rows)==98688
m=1<<22
seen=np.zeros(2*m,dtype=np.int16)
seen[m-16640:m+16640]=1
t=np.arange(-32768,32640,dtype=np.int64)
for b in slopes:
    start=-16128 if b==1 else -256 if b<43 else -27264
    for flip in (0,1):
        for a in range(start,start+b):
            A,B,S=(-1-a,-b,0) if flip else (a,b,4095)
            rows.append((1,A,B,S))
            g=A+B*(65536+t)
            assert g.min()>=-m and g.max()<m
            index=256*np.clip(g//256,-127,127)+g%256-128
            assert (ts[32768+index]==S).all()
            seen[m+g]+=1
assert seen.min()>=1 and len(rows)==98900
assert len(set(rows))==len(rows)
for a in range(-32768,32640):
    j=int(not -2048<=a<2048)
    if not j or a%4==0:rows.append((2,a,j,min(2047,max(-2047,a))))
assert len(rows)==118324
for kind,step in ((3,2048),(4,1)):
    for j in (0,1):rows.extend((kind,r,j,0) for r in range(step*(1+3*j)))
assert len(rows)==128569 and len(set(rows))==len(rows)
rows.extend([rows[0]]*(131072-len(rows)))
raw=np.array(rows,dtype='<i4')
print('public rows',hashlib.sha256(raw.tobytes()).hexdigest(),len(rows),len(set(rows)),'effective')
for q in range(-m,m,1<<17):
    g=np.arange(q,q+(1<<17),dtype=np.int64)
    z=np.where(g<0,-1-g,g)
    v=np.where(z<16640,65408+g+16640,-1)
    t=np.zeros(len(g),dtype=np.int64)
    offset=98688
    for b in slopes:
        start=-16128 if b==1 else -256 if b!=43 else -27264
        c=(v==-1)&(z<start+b*98176)
        assert (z[c]>=start+32768*b).all()
        v[c]=offset+(z[c]-start)%b+(g[c]<0)*b
        t[c]=(z[c]-start)//b-65536
        offset+=2*b
    assert v.min()>=65408 and v.max()<98900 and t.min()>=-32768 and t.max()<=32639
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
print('tail pairs checked',2*sum(slopes)*65408,'central codes',33280,'scalar inputs',65408,'duplicate padding',2503)
print('wrong upper start rejected, full typed table including padding defined')

assert list(struct.iter_unpack('<13I',(p/'KL.bin').read_bytes()[:48*52]))
ks=np.fromfile(p/'KL.bin','<u4')[:48*13].reshape(48,13)
for col,lo,hi in ((0,23,28),(1,21,25),(2,11,13)):
    assert np.min(ks[:,col])==lo and np.max(ks[:,col])==hi
assert np.array_equal(ks[:,12],np.arange(48)%4!=3)
print('aligned Q K V shifts',ks[:,:3].min(0),ks[:,:3].max(0),'rotary layers',ks[:,12].sum())
a,j,c=raw[98900:118324,1:].T.astype(np.int64)
assert a[0]==-32768 and a[-1]+4==32640 and np.array_equal(np.diff(a),1+3*j[:-1])
assert np.array_equal(c,np.clip(a,-2047,2047)) and np.array_equal(c,np.clip(a+3*j,-2047,2047))
for step,kind,off in [(2048,3,118324),(1,4,128564)]:
    seen=0
    # Enumerate every allowed start and residual exactly once, in signed word order.
    for bit in (0,1):
        mask=j==bit
        b=a[mask]
        width=(1+3*bit)*step
        typ,rem,jr,zero=raw[off+bit*step:off+bit*step+width].T
        assert (typ==kind).all() and (jr==bit).all() and not zero.any() and np.array_equal(rem,np.arange(width))
        for at in range(0,len(b),128):
            key=b[at:at+128,None]*step+rem
            y=key//step
            assert y.min()>=-32768 and y.max()<32640 and (np.clip(y,-2047,2047)==c[mask][at:at+128,None]).all()
            seen+=key.size
    assert seen==65408*step
    print('checked',seen,'signed packed inputs for factor',step)
assert not any((kind,step,0,0) in rows for kind,step in ((3,2048),(4,1)))
print('distinct typed V residuals, no gaps, all widths and singleton boundaries')
