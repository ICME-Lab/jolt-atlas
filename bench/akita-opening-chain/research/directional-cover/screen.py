"""I0486. Directional transfer on artificial and genuine anchor inputs."""
from pathlib import Path
import numpy as np
import sys, hashlib, csv, math, ctypes as ct

base=Path(__file__).resolve().parents[2]
out=base/"results/directional-cover"
control=list(csv.DictReader((base/"results/coarse-winner/control.csv").open()))[0]
here,lib=map(Path,sys.argv[1:])
scan=ct.CDLL(str(lib.resolve())).scan
scan.restype=None
scan.argtypes=[ct.c_int]*5+[ct.c_void_p]*11
t,k,V=1001,1024,151936
p,r,*ids=map(int,np.fromfile(here/"public/request","<u4"))
assert (p,r,len(ids))==(24,1001,1025)
win=np.array(ids[p:],dtype="i4")
y=np.fromfile(here/"public/state","<i4",k*k).reshape(k,k)[p-1:]
assert hashlib.sha256(y).hexdigest()==control["y_sha"]
W=np.vstack([np.memmap(here/f"prover/w{j:02}.i16",mode="r",dtype="<i2",shape=(16384,k))
             for j in range(28,38)])[:V]
assert hashlib.sha256(W).hexdigest()==next(csv.DictReader((base/"results/head-images/qwen.csv").open()))["digest"]
owner=np.fromfile(here/"public/hints","<u2",offset=2*k*k)
assert np.array_equal(owner[owner],owner) and len(set(owner))==693
seen=np.isin(np.arange(V),ids[:-1]).astype("u1")
assert seen[win].all()
A=np.einsum("ij,ij->i",y,y,dtype=np.int64)
H=(((np.einsum("ij,ij->i",y,W[win],dtype=np.int64)+512)//1024)*1024-512).astype("i4")
assert H.min()>0 and A.min()>0
z=y/np.sqrt(A[:,None])
h=H/np.sqrt(A)
R=np.array([math.isqrt(int(a)-1)+1 for a in np.einsum("ij,ij->i",W,W,dtype=np.int64)])
assert R.min()==310 and R.max()==1414

def save(name,rows):
    with (out/(name+".csv")).open("w") as f:
        w=csv.DictWriter(f,rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
# Form a hierarchy before using any non-winning product.
sets=[[i] for i in range(t)]
centers=list(z.copy())
kids=[None]*t
roots=list(range(t))
dist=z@z.T
np.fill_diagonal(dist,-2)
while True:
    i,j=divmod(int(dist.argmax()),t)
    if dist[i,j]<0.90: break
    a,b=roots[i],roots[j]
    group=sorted(sets[a]+sets[b])
    if len(group)>128:
        dist[i,j]=dist[j,i]=-2
        continue
    c=z[group].sum(0)
    c/=np.linalg.norm(c)
    roots[i],roots[j]=len(sets),-1
    sets.append(group)
    centers.append(c)
    kids.append((a,b))
    sim=np.array([centers[o]@c if o>=0 else -2 for o in roots])
    sim[i]=-2
    dist[i]=dist[:,i]=sim
    dist[j]=dist[:,j]=-2
roots=[a for a in roots if a>=0]
length=len(sets)
owner_nodes=[]
mean_nodes=[]
for i in sorted(set(owner)):
    group=np.flatnonzero(owner==i).tolist()
    if len(group)==1:
        owner_nodes.append(i)
        mean_nodes.append(i)
        continue
    c=z[group].sum(0)
    for panel,vec in [(owner_nodes,z[i]),(mean_nodes,c/np.linalg.norm(c))]:
        panel.append(len(sets))
        sets.append(group)
        centers.append(vec)
        kids.append(None)
U=[]
eta=[]
for m,c in zip(sets,centers):
    B=z[m]@c
    assert B.min()>0
    eta.append(float((B*h[m]-np.sqrt(np.maximum(0,(1-B*B)*(1050**2-h[m]**2)))).min()))
    U.append(np.floor(c*(65536/(min(h[m])+180))+.5).astype("i4"))
U=np.array(U)
N=len(sets)
assert abs(U).max()<2048 and abs(y).max()<=132512
assert int(max(int(W.max()),-int(W.min())))*132512*k<2**53
print("anchors",N,"hierarchy",length,"roots",len(roots),flush=True)
site=np.array(sum(sets,[]),dtype="i4")
start=np.array([0]+list(np.cumsum(list(map(len,sets)))),dtype="i4")
rows=[]
front=[]
actions=[]
for step in [128,32]:
    bucket=(R+step-1)//step
    energies=(np.unique(bucket)*step)**2
    col=np.searchsorted(energies,(bucket*step)**2).astype("i4")
    G=len(energies)
    def limits(q,i):
        u=U[q].astype("i8")
        b,c,a,t0=map(int,(u@y[i],u@u,A[i],H[i]))
        d=a*c-b*b
        assert a>0 and b>=0 and d>=0
        for r2 in map(int,energies):
            f=a*r2-t0*t0
            lim=(t0*b-math.isqrt(f*d)-1)//a if f>=0 else math.isqrt(c*r2)
            assert abs(lim)<2**30
            yield lim
    cap=np.array([list(limits(q,i)) for q,m in enumerate(sets) for i in m],dtype="i4")
    totals=np.zeros((N,13),dtype="i8")
    active=np.zeros((N,V//8),dtype="u1")
    U0,Y0=U.astype(float),y.astype(float)
    for j in range(0,V,2048):
        w=W[j:j+2048].astype(float)
        coarse=(U0@w.T).astype("i4",order="C")
        exact=Y0@w.T
        assert abs(exact).max()<2**30
        exact=exact.astype("i4",order="C")
        idx=np.arange(j,j+len(w))
        assert np.all(exact<H[:,None]+1024*(idx>=win[:,None]))
        data=(col,seen,start,site,cap,win,H,coarse,exact,totals,active)
        assert all(x.flags.c_contiguous for x in data)
        scan(j,len(w),N,V,G,*(x.ctypes.data for x in data))
    names="pos neg high high_units low full selective covered_win extra extra_wide unknown unknown_wide max_unknown".split()
    for q,m in enumerate(sets):
        rows.append(dict(step=step,node=q,n=len(m),eta=eta[q],peak=abs(U[q]).max(),
            **dict(zip(names,totals[q])),members=" ".join(map(str,m))))
    def collect(name,ch,oracle):
        ch=sorted(ch)
        assert sorted(sum((sets[q] for q in ch),[]))==list(range(t))
        vals=totals[ch].sum(0)
        bits=np.unpackbits(np.bitwise_or.reduce(active[ch],axis=0),bitorder="little")
        cols=np.flatnonzero(bits)
        tiles=len(set(cols//1024))
        work=[]
        for b in [1,2,4,8,16,32,64,128,256,512,1024]:
            blocks=len(set(cols//b))
            work.append(((blocks*b+2*tiles*(1024//b))*1024,b))
        tests=len(ch)*(V+k)+2*vals[8]
        rowscan=(t+len(ch) if name in ("assigned","mean") else length) if oracle else len(ch)
        d=dict(step=step,cut=name,anchors=len(ch),panels=rowscan,pairs=V*len(ch),
            tests=tests,peak=abs(U[ch]).max(),low=vals[4],high=vals[2],
            full=vals[5],selective=vals[6],win=vals[7],extra=vals[8],unknown=vals[10],
            unknown_ids=len(cols),tiles=tiles,terms=min(work)[0],block=min(work)[1],
            coarse_cols=len(ch)*G,limits=t*G,gram=2*t+len(ch))
        front.append(d)
        print(*(d[a] for a in ("step","cut","anchors","low","high","extra","unknown","unknown_ids","tests")),flush=True)
        for q in ch:
            actions.append(dict(step=step,cut=name,node=q))
    collect("single",range(t),False)
    collect("assigned",owner_nodes,True)
    collect("mean",mean_nodes,True)
    def visit(q,cutoff):
        if not kids[q] or eta[q]>=cutoff:
            return [q]
        return sum((visit(j,cutoff) for j in kids[q]),[])
    for threshold in [20,50,80,110,140]:
        collect("min"+str(threshold),sum((visit(q,threshold) for q in roots),[]),False)
    for price in [2,32,256,1024,4096]:
        opt=[]
        for q in range(length):
            cost=int(V+k+2*(totals[q,2]+totals[q,4])+price*totals[q,8])
            node=(cost,[q])
            if kids[q]:
                (a,x),(b,v)=(opt[i] for i in kids[q])
                if a+b<cost:node=(a+b,x+v)
            opt.append(node)
        collect("price"+str(price),sum((opt[q][1] for q in roots),[]),True)
save("nodes",rows)
save("cuts",front)
save("chosen",actions)
