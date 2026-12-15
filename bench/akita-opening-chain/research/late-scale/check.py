"""Last-level test with the actual 48 policies and small controlled row/time axes."""
from collections import Counter
import csv,hashlib,sys
from pathlib import Path
if not __debug__:raise RuntimeError('assertions required')
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'single-root'))
import check as f
from check import ZERO,ONE,P,mul,add,sub,eq,dot,little
base=here.parents[1]/'results'
target=base/'late-scale'
def scale(x,k):return x[0]*k%P,x[1]*k%P
def inv(x):
    a,b=x
    return scale((a,-b),pow((a*a-2*b*b)%P,-1,P))
def mix(a,b,t):return add(a,mul(t,sub(b,a)))
def plus(a,b):return (add(a[0],b[0]),add(a[1],b[1]))
def diff(a,b):return (sub(a[0],b[0]),sub(a[1],b[1]))
def times(a,t):return (mul(a[0],t),mul(a[1],t))
def line(a,b,t):return plus(a,times(diff(b,a),t))
def gate(a,b):return (add(mul(a[0],b[1]),mul(a[1],b[0])),mul(a[1],b[1]))
def draw(tag,elements):
    return f.elements(hashlib.sha3_256(tag+little(elements)).digest(),1)[0]
def power(x,n):
    if not n:return ONE
    z=power(x,n//2)
    return mul(mul(z,z),x) if n%2 else mul(z,z)
def product(xs):
    a=ONE
    for x in xs:a=mul(a,x)
    return a
def weighted(weights,i):
    u=ONE
    for a,b in weights:
        u=mul(u,b if i&1 else a)
        i>>=1
    return u

roles=[[] for _ in range(48)]
for row in csv.DictReader((target/'layout.csv').open()):
    l,r=int(row['layer']),int(row['role'])
    assert len(roles[l])==r
    roles[l].append((row['site'],*(int(row[k]) for k in ['piece','live_rows','shift','exponent'])))
src=list(csv.DictReader((base/'virtual-low/sites.csv').open()))
all_cells=0
coords=[(t,r) for t in [0,1023] for r in [0,127,128,1023]]
n=len(coords)
counts=Counter()
def test(l):
    global all_cells
    address=roles[l]
    reverse={(s,j):i for i,(s,j,*_) in enumerate(address) if s!='pad'}
    assert len(address)==64 and len(reverse)==49+(l%2)
    for row in src:
        if int(row['layer'])!=l:continue
        s=row['site']
        width=int(row['cells'])//(24*1024)
        for j in range((width+1023)//1024):
            _,_,ny,k,e=address[reverse.pop((s,j))]
            assert ny==min(1024,width-j*1024) and k==int(row['shift'])
            assert e+k==(28 if s in ('Q','K') else 17)
            all_cells+=24*1024*ny
    assert not reverse
    shifts=[a[-1]+b[-1] for a,b in zip(address[::2],address[1::2],strict=True)]
    g,h=1<<shifts[0],1<<shifts[-1]
    assert all((1<<e)==(g if i<16 else h) for i,e in enumerate(shifts)) and g!=h
    seed=b'I0250/test/'+bytes([l])
    z0,z1,t,rho,*point=f.elements(seed,12)
    z=mix(z0,z1,t)
    if l%4<3:point[-1]=[ZERO,ONE,(g*pow(g-h,-1,P)%P,0)][l%4]
    weights=[(sub(ONE,x),x) for x in point]
    count=Counter()
    a,b,values=[],[],[]
    for i,(s,j,ny,k,e) in enumerate(address):
        group=[]
        for pos,r in coords:
            if r<ny:
                half=1<<(k-1)
                x=(((i+43*l)*17+pos+1)*2654435761+r)%(1<<33)-(1<<32)
                if pos==0 and r<128:x=half if r else -half-1
                high,low=divmod((x+half)<<e,1<<17)
                count[low]+=1
                group.append((ONE,sub(z,(low,0))))
                c=sub(scale(add(z,(high<<17,0)),pow(1<<e,-1,P)),(half,0))
            else:
                group.append((ZERO,ONE))
                x,c=0,(pow(1<<e,-1,P),0)
            values.append((i,pos,r,x,c,group[-1]))
        (a if i%2==0 else b).extend(group)
    raw=[gate(x,y) for x,y in zip(a,b,strict=True)]
    # Check both original roots as products and as logarithmic derivatives.
    old=[]
    for pole in z0,z1:
        def orig(x):return (x[0],add(x[1],mul(x[0],sub(pole,z))))
        tree=[gate(orig(x),orig(y)) for x,y in zip(a,b,strict=True)]
        old.append(tree)
        while len(tree)>1:tree=[gate(x,y) for x,y in zip(tree[::2],tree[1::2],strict=True)]
        terms=[(sub(pole,(u,0)),m) for u,m in count.items()]
        denominator=product(power(x,m) for x,m in terms)
        assert denominator==tree[0][1]!=ZERO
        assert mul(tree[0][0],inv(denominator))==dot([inv(x) for x,m in terms],[(m,0) for x,m in terms])
        counts['roots']+=1
    for i,(x,y) in enumerate(zip(a,b,strict=True)):
        delta=sub(z1,z0)
        slope=gate((ZERO,mul(delta,x[0])),(ZERO,mul(delta,y[0])))
        assert diff(line(old[0][i],old[1][i],t),times(slope,mul(t,sub(ONE,t))))==raw[i]
        counts['copy']+=1
    for scalar in [True,False]:
        proj=lambda x:x[1] if scalar else add(x[0],mul(rho,x[1]))
        state=seed+bytes([scalar])
        start=dot(eq(point),[proj(x) for x in raw])
        value=start
        x,y=a,b
        tape=[]
        wf=list(weights)
        for k in range(8):
            if k==3:
                # Only 32 siblings remain. Scale at this boundary.
                wf[-1]=scale(wf[-1][0],g),scale(wf[-1][1],h)
                x=[times(e,(pow(1<<address[2*i][-1],-1,P),0)) for i,e in enumerate(x)]
                y=[times(e,(pow(1<<address[2*i+1][-1],-1,P),0)) for i,e in enumerate(y)]
            u,v=wf[k]
            tail=[weighted(wf[k+1:],j) for j in range(len(x)//2)]
            p=lambda a,b:proj(gate(a,b))
            lo,hi,curve=[dot(tail,vec) for vec in (
                [p(x[i],y[i]) for i in range(0,len(x),2)],
                [p(x[i],y[i]) for i in range(1,len(x),2)],
                [p(diff(x[i+1],x[i]),diff(y[i+1],y[i])) for i in range(0,len(x),2)])]
            assert add(mul(u,lo),mul(v,hi))==value
            msg=(lo if v!=ZERO else hi,curve)
            tape.append(msg)
            r=draw(state,[value,*msg])
            state=little([r])
            value=add(mix(lo,hi,r),mul(mul(r,sub(r,ONE)),curve))
            def half(vec):return [line(c,d,r) for c,d in zip(vec[::2],vec[1::2],strict=True)]
            x,y=half(x),half(y)
        end=[x[0],y[0]]
        # Independent verifier reconstructs the omitted endpoint and uses a
        # direct witness read in place of the future trace argument.
        def verify(messages,leaves):
            incoming=start
            ctx=seed+bytes([scalar])
            draws=[]
            for j,(m,q) in enumerate(messages):
                u,v=sub(ONE,point[j]),point[j]
                if j==7:u,v=scale(u,g),scale(v,h)
                if v!=ZERO:lo,hi=m,mul(sub(incoming,mul(u,m)),inv(v))
                else:lo,hi=mul(sub(incoming,mul(v,m)),inv(u)),m
                r=draw(ctx,[incoming,m,q])
                ctx=little([r])
                draws.append(r)
                incoming=add(add(mul(lo,sub(ONE,r)),mul(hi,r)),mul(q,sub(mul(r,r),r)))
            if incoming!=proj(gate(*leaves)):return False
            eta=draw(ctx,[*leaves[0],*leaves[1]])
            target=line(*leaves,eta)
            # 3 low bits, 5 pair bits, then the side of the pair.
            e=eq(draws+[eta])
            v=[e[j%n+(row//2)*n+(row%2)*32*n] for j,(row,*_) in enumerate(values)]
            assert len(v)==len(values)==len(e)
            den=dot(v,[scale(x[-1][1],pow(1<<address[x[0]][-1],-1,P)) for x in values])
            num=dot(v,[scale(x[-1][0],pow(1<<address[x[0]][-1],-1,P)) for x in values])
            expected=sub(dot(v,[x[4] for x in values]),dot(v,[(x[3]%P,0) for x in values]))
            return target==(num,den) and expected==den
        assert verify(tape,end)
        for j in [0,3,7]:
            bad=tape.copy()
            bad[j]=(add(bad[j][0],ONE),bad[j][1])
            assert not verify(bad,end)
        assert not verify(tape,[(end[0][0],add(end[0][1],ONE)),end[1]])
        counts['negative']+=4
        counts['rounds']+=len(tape)
        counts['terminal']+=1
    counts['active']+=sum(count.values())
for l in range(48):test(l)
assert all_cells==59265515520
print('live sites at full dimensions',all_cells,'ordered roles',sum(map(len,roles)))
print('controlled axes',coords)
print('cases',sorted(counts.items()))
print('last weight cases',12,'each of zero, one, vanishing total, general')
print('full suffix',5,'bits, 32 pairs, 64 scalar divisions per slot/layer implemented as public multiplications')
