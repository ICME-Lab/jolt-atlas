"""Generate signed plans, validate thresholds and enumerate small integer controls."""
from pathlib import Path
from hashlib import sha256
import csv, itertools, math, subprocess, sys
import numpy as np

binary,work,out=map(Path,sys.argv[1:])
def write(name,rows):
    with (out/name).open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

examples=[]
for radices in [(8,),(2,4),(4,2),(2,2,2),(2,2,2,2)]:
    B=math.prod(radices)
    D=[B*b for b in radices]
    C=[(d+B-b)//2 for b,d in zip(radices,D)]
    diff=[0]*len(D)
    peak=[0]*len(D)
    count=0
    for X in itertools.product(range(B),repeat=len(D)+1):
        U=[x+b*y for x,y,b in zip(X,X[1:],radices)]
        # Add whole multiples of the divisor, covering negative inputs as well.
        V=[u%d-d*(1+(i%3)) for i,(u,d) in enumerate(zip(U,D))]
        z=0
        for u,b in reversed(list(zip(V,radices))):z=(u-b*z)%B
        assert z==X[0]
        for i,(u,b,c,d) in enumerate(zip(V,radices,C,D)):
            o,r=divmod(u-z,d)
            z,t=divmod(r,b)
            assert z==X[i+1] and not t and o*d+U[i]==u
            e=u-c-d*o
            assert -c<=e<c
            assert (o==(u-c+d//2)//d)==(B-b<=2*U[i]<2*d+B-b)
            diff[i]+=o!=(u-c+d//2)//d
            peak[i]=max(peak[i],abs(e))
        count+=1
    assert count==math.prod(D) and peak==C
    for i,b in enumerate(radices):
        assert (diff[i]==0 if b==B else diff[i]*4*b==count)
        examples.append(dict(radices='/'.join(map(str,radices)),row=i,radix=b,divisor=D[i],
                            words=B,tuples=count,peak=peak[i],disagreement=diff[i]))
write('small.csv',examples)
print('integer cases',sum(r['tuples'] for r in examples if r['row']==0))
tables=[]
tau=64*math.sqrt(128)*(26/16)**2
for bits in range(8,21):
    A=1<<bits
    e=np.floor(A*np.exp(-np.arange(131072)/tau)+.5).astype('<i4')
    f=np.r_[A+1,e[:-1]].astype(np.int64)
    den=int(min(e[f-e>1]//(f-e-1)[f-e>1],default=10**9))
    assert e[0]==A and e[32768]==0 and (f>=e).all()
    # Choose an integer depending only on the pinned table.
    guard=1024+A//den
    assert den>=1 and guard<65536 and (den*(f-e-1)<=e).all()
    tables.append(dict(bits=bits,mass=A,distinct=len(np.unique(e)),positive=np.count_nonzero(e),
                      slope=den,slack_max=guard,sha256=sha256(e).hexdigest()))
write('tables.csv',tables)
print('tables',[(r['bits'],r['slope'],r['slack_max']) for r in tables])
plans=[]
for n in range(25,19,-1):
    here=work/str(n)
    here.mkdir(exist_ok=True)
    r=subprocess.run([str(binary),str(n),'1'],cwd=here,capture_output=True,text=True,check=True,timeout=1500)
    keys='stage groups n columns digits partial packed images z root recursive setup commit payload catalog geometry'.split()
    for line in r.stdout.strip().splitlines():
        row=dict(zip(keys,line.split(','),strict=True))
        payload=(here/(row['stage']+'.akita')).read_bytes()
        assert len(payload)==int(row['catalog'])
        plans.append(dict(early=n,**row,sha256=sha256(payload).hexdigest()))
    assert plans[-1]['stage']=='pair' and int(plans[-1]['n'])==20
    print('plan',n,plans[-1]['digits'],plans[-1]['payload'])
assert len(plans)==12
write('plans.csv',plans)
