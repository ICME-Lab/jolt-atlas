"""I0509. One exact remainder occurrence per site with an optional public shift."""
import csv,math,sys,struct
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/'research/attention'))
from measure import tensor
root=Path(sys.argv[1])
out=base/'results/reverse-scale'
old={(r['case'],int(r['step'])):r for r in csv.DictReader((out.parent/'guarded-norm/steps.csv').open())}
state={(r['case'],int(r['step'])):r for r in csv.DictReader((out.parent/'low-energy/steps.csv').open())}
B,K=65536,1<<28
def save(name,rows):
    with (out/f'{name}.csv').open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def nearest(p,d):
    a=(math.isqrt((2*p)**2//d)+1)//2
    assert (a==0 or (2*a-1)**2*d<=(2*p)**2) and (2*p)**2<(2*a+1)**2*d
    return a
def reverse(d,v):
    a=math.isqrt(((B*v)**2-1)//d)+1
    q=nearest(a*d,v*v*d)
    assert (a-1)**2*d<(B*v)**2<=a*a*d and B<=q<=1<<24
    return a,q
def need(s,a,c):
    q=max(B,math.isqrt(max(0,s*a*a-1)//(48*c)**2)+1)
    assert (q==B or (48*(q-1)*c)**2<s*a*a) and (48*q*c)**2>=s*a*a
    return q
def peak(x):return int(abs(x).max())
def digits(g):
    z=g.copy()
    p=[]
    bit=1
    while z.any():
        d=np.where(z%2,2-z%4,0)
        if d.any():p.append((bit,d))
        z=(z-d)//2
        bit*=2
    assert np.array_equal(sum(k*d for k,d in p),g) and max(sum(abs(d) for k,d in p))<=5
    return p
def test(case,i,x,g,v):
    t,n=x.shape
    s=(x*x).sum(1).tolist()
    d=[4*h+4295 for h in s]
    assert max(s)==int(state[case,i]['energy'])<=2**56
    assert peak(x)==int(old[case,i]['Xmax']) and peak(g)==int(old[case,i]['Gmax'])<=196608
    target=(v*x*g)/np.sqrt(np.array(d,dtype=float)[:,None])
    a0,q0=np.array([reverse(h,v) for h in d],np.int64).T
    q1=[need(h,5,2) for h in s]
    q2=[need(h,20495,40960) for h in s]
    p=digits(g)
    ng=np.unique(g).size
    nn=sum(int(np.count_nonzero(f)) for k,f in p)
    def scalars(q,k):
        return np.fromiter((nearest(v*m*k,h) for m,h in zip(q,d,strict=True)),np.int64)[:,None]
    reverse_a=a0[:,None]*g
    naf_a=sum(scalars(q1,k)*f for k,f in p)
    s2=scalars(q2,K)
    assert peak(s2)*peak(g)+K//2<1<<63
    dense_a=(s2*g+K//2)//K
    dense_rows=np.array(q1)>B
    h=int(dense_rows.sum())
    naf_t,dense_t=len(p),int(ng)
    def emit(mode,a,q,terms,cols):
        q=np.array(q,np.int64)[:,None]
        assert B<=q.min() and q.max()<=1<<24
        assert peak(a)*peak(x)<1<<62
        u=x*a
        assert np.all(abs(u)<=q*6291504)
        y=(u+q//2)//q
        z=(u+q//2)-q*y
        j=z//B
        shift=np.minimum(j*B,q-B)
        label=z-shift
        assert 0<=z.min() and np.all(z<q)
        assert 0<=label.min() and label.max()<B
        assert np.all((0<=j)&(j<=(q-1)//B))
        assert np.array_equal(y*q+label+shift,u+q//2)
        counts=(q-1)//B
        bits=sum(k.bit_length() for k in counts.ravel().tolist())*n
        pre=u/q-target
        err=y-target
        energy=lambda z:float(np.sqrt((z*z).sum(1).max()))
        initial,final=energy(pre),energy(err)
        assert initial<=48.000001 and final<=64.000001
        high=abs((y+B//2)//B)
        rows.append(dict(case=case,step=i,v=v,mode=mode,rows=t,sites=x.size,smax=max(s),gmax=peak(g),
          qmax=int(q.max()),qmin=int(q.min()),shift_rows=int(np.count_nonzero(counts)),
          forced=int(np.count_nonzero(j)),bits=bits,terms=terms,columns=cols,
          peak_coeff=peak(a),peak_num=peak(u),peak_y=peak(y),high=int(np.count_nonzero(high)),
          rejected=int((high>127).sum()),initial=initial,final=final,sse=float((err*err).sum()),
          over_one=int((abs(err)>1).sum()),peak=float(abs(err).max())))
    emit('reverse',reverse_a,q0,t,n)
    emit('naf',naf_a,q1,t*naf_t,nn)
    emit('dense',dense_a,q2,t*dense_t,n)
    emit('mixed',np.where(dense_rows[:,None],dense_a,naf_a),
         np.where(dense_rows,q2,B),h*dense_t+(t-h)*naf_t,(n if h else 0)+(nn if t!=h else 0))
rows=[]
for case in dict.fromkeys(k[0] for k in old):
    here=root/case if case.startswith('p') else root/'pnext'/case
    model=here/'model' if case.startswith('p') else here.parent/'model'
    p,r=struct.unpack_from('<II',(here/'request').read_bytes())
    t=p+r-1
    gain=np.fromfile(model,'<i4',28*2304+1024).astype(np.int64)
    data=np.memmap(here/'hints',mode='r',dtype='<i2')
    x=data[:t*1024].astype(np.int64).reshape(t,1024)
    data=data[t*1024:]
    for i in range(57):
        start=(i//2)*2304+(i%2)*1280
        test(case,i,x,gain[start:start+1024],64)
        if case=='p1001' and i%2==0 and 46<=i<56:
            test(case,i,x,gain[start:start+1024],32)
        if i<56:
            for _ in range(5 if i%2==0 else 1):w,data,_=tensor(data,t*1024)
            x+=w
    assert len(data)==r*(1 if case=='pmax' else 2)
    print(case,len(rows),flush=True)
save('steps',rows)
summary=[]
for case in [*dict.fromkeys(k[0] for k in old),'old-nine','all','last-five']:
    for mode in ('reverse','naf','dense','mixed'):
        u=[r for r in rows if r['mode']==mode and (r['v']==32 if case=='last-five' else
           r['v']==64 and (case in ('all',r['case']) or (case=='old-nine' and r['case']!='p1001')))]
        stats=dict(case=case,mode=mode,steps=len(u))
        for key in 'sites rows shift_rows forced bits terms columns high rejected over_one'.split():
            stats[key]=sum(x[key] for x in u)
        for key in 'qmax peak_coeff peak_num peak_y initial final peak'.split():
            stats[key]=max(x[key] for x in u)
        stats['rms']=math.sqrt(sum(x['sse'] for x in u)/stats['sites'])
        stats['bytes']=stats['bits']//8
        summary.append(stats)
        if case in ('all','p1001'):print(stats)
save('summary',summary)
