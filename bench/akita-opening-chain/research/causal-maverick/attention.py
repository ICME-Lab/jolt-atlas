"""I0264. Q10 mirrored reads, hidden maximum, typed weights and CPU recipient."""
from typing import NamedTuple
from early import r,low,ONE,ZERO,eq,dot,little,read,H,add,sub,mul,scale
import binary as bt,gate as gt
from gate import N,total,Gate
if not __debug__:raise RuntimeError('assertions required')
MASS=60<<20
TREE=gt.SIZE
SIZE=TREE+16*(3+48+52+52+204)
DIGEST=bytes.fromhex('a1539f55e8ea2b7a47a53120fa167a8fe8a3e20b715f2757033d9b4bc18cdea0')
import math,struct,functools,hashlib
EX=[round(4096*math.exp(-x/256)) for x in range(2308)]
assert EX[-1]==0 and EX[-2]==1 and EX[0]==4096
positive=sorted(set(EX)-{0})
assert len(positive)==966
rows=[(0,i,0,0) for i in range(32768)]
rows.extend((0,i,e,0) for e in positive for i in range(16))
rows.extend((1,16*i,EX[i//8],0) for i in range(18456))
rows.extend((1,min(1072660737,295296+32768*i),0,0) for i in range(32727))
rows.extend((2,i,0,0) for i in range(256))
assert len(rows)==99663
rows+=[rows[0]]*((1<<17)-len(rows))
raw=b''.join(struct.pack('<4i',*v) for v in rows)
assert hashlib.sha256(raw).digest()==DIGEST
def scope(root):return H(b'I0264/attention'+DIGEST+root)
def tags(root):return r.elements(scope(root)+b'tag',4)
def begin(root,s):
    seed=H(scope(root)+bytes([s]))
    return seed,r.elements(seed,2)
def active(p):return sub(ONE,mul(p[22],mul(p[23],p[24])))
def key(coeff,i):return total(scale(a,b) for a,b in zip(coeff,rows[i],strict=True) if b)
@functools.lru_cache(maxsize=96)
def lookup(u,t):
    # Evaluate the four public integer columns first. Only their tags depend on the layer.
    f,y=eq(u),eq(t)
    assert len(f)==1024 and len(y)==128
    result=[]
    for col in range(4):
        tmp=[]
        for j in range(128):
            a=b=0
            for i,(x0,x1) in enumerate(f):
                z=rows[1024*j+i][col]
                if z:a+=x0*z;b+=x1*z
            tmp.append((a%low.P,b%low.P))
        result.append(dot(y,tmp))
    return result

def point(t,x):
    return H(t+little(x))
def intent(root,s,g):
    return H(b'virtual terms'+scope(root)+bytes([s])+gt.link(bytes(32),g))
def fresh(st,domain,n):return r.elements(st+domain,n)
def roles(p):
    role=eq(p[20:26])
    parity=eq(p[19:20])
    group=eq(p[7:10])
    delta=[];lam=[];rho=[]
    for h in range(40):
        delta.append(mul(role[h//2],parity[h%2]))
        a=mul(role[40+h//8],group[h%8])
        b=mul(role[45+h//8],group[h%8])
        lam.append(scale(sub(a,b),2))
        rho.append(add(a,b))
    return delta,lam,rho
def times(x,y):return [mul(a,b) for a,b in zip(x,y,strict=True)]
def high(x):return [ZERO]*512+x[512:]
def stretch(x):return x+x[::-1]
def prefix(b,a,u):
    # F0691 and F0692. The low diagonal participates. The high diagonal does not.
    assert len(b)==len(u)==1024 and len(a)==512
    mass=[]
    lo=hi=ZERO
    for i in range(1024):
        lo=add(lo,b[i])
        mass.append(mul(a[i],lo) if i<512 else mul(a[1023-i],hi))
        hi=add(hi,b[1023-i])
    lo=hi=ZERO
    push=[ZERO]*1024
    for i in reversed(range(1024)):
        if i<512:lo=add(lo,mul(a[i],u[i]))
        push[i]=add(mul(b[i],lo),mul(b[1023-i],hi))
        if i>=512:hi=add(hi,mul(a[1023-i],u[i]))
    return mass,push
def equations(p,g,v,coins):
    # Two columns on the original axes plus the transposed scans. No T by T matrix.
    q,k,d,w=coins
    delta,lam,rho=roles(p)
    hg=eq(g[17:])[:40]
    hv=eq(v[19:])[:40]
    F=eq(g[7:17])
    T=eq(p[10:20])
    s,b=eq(p[10:19]),eq(p[:10])
    a,c=eq(v[10:19]),eq(v[:10])
    mg,kg=prefix(b,s,F)
    mv,kv=prefix(c,a,T)
    fields=[F,high(T),times(F,mg),high(times(F,stretch(s))),times(T,mv),high(times(T,stretch(a))),
            kg,kv,b[::-1],c[::-1]]
    heads=[[mul(q,x) for x in hg],[mul(k,x) for x in times(hg,delta)],
           [mul(d,x) for x in times(hv,lam)],[mul(scale(w,4096),x) for x in lam]]
    constant=add(mul(mul(d,dot(hv,rho)),total(fields[4])),mul(scale(w,4096),mul(total(rho),total(fields[1]))))
    return fields,heads,constant
def key_end(equ,pt,ends):
    f,h,_=equ
    time,head=eq(pt[:10]),eq(pt[10:])[:40]
    q,k,v,w=[dot(head,a) for a in h]
    t0,t1,t4,t6,t7,b,c=[dot(time,f[i]) for i in (0,1,4,6,7,8,9)]
    coeff=[sub(ZERO,mul(k,t6)),mul(v,t7),mul(q,t0),sub(ZERO,add(mul(v,t4),mul(w,t1)))]
    # K,V,Q,o followed by reversed score/value weights.
    return dot(ends,coeff),ends[:2]+[b,c]
def guard(st):return fresh(st,b'address',16+12)
def address(bits,index,head_pad,point_key,checks,guard_at):
    seen=ZERO
    chosen=ONE
    for b,x,z in zip(bits,index,point_key,strict=True):
        seen=add(mul(b,sub(ONE,x)),mul(seen,sub(add(ONE,scale(mul(b,x),2)),add(b,x))))
        chosen=mul(chosen,sub(add(ONE,scale(mul(b,z),2)),add(b,z)))
    change=dot(checks[:10],[mul(d,sub(d,ONE)) for d in bits])
    penalty=total([change,mul(checks[10],seen),mul(mul(checks[11],head_pad),total(bits))])
    return chosen,mul(guard_at,penalty)
def row_end(equ,kpt,carried,random,pt,ends):
    f,h,_=equ
    k,v,b,c=carried
    time,head=eq(pt[:10]),eq(pt[10:])
    khead=eq(kpt[10:])
    both=times(head[:40],khead[:40])
    kg,vg,wg=[dot(both,t) for t in h[1:]]
    R=mul(kg,dot(time,f[2]))
    S=mul(kg,dot(time,f[3]))
    W=mul(wg,dot(time,f[1]))
    T=scale(mul(vg,dot(time,f[5])),-1)
    sel,extra=address(ends[2:],pt[:10],total(head[40:]),kpt[:10],random[16:],bt.overlap(random[:16],pt))
    z=total([mul(R,k),mul(mul(S,b),sub(k,ends[0])),mul(W,v),mul(mul(T,c),sub(v,ends[1]))])
    return add(mul(sel,z),extra)
class Proof(NamedTuple):
    tree:Gate
    st:bytes
    amounts:list
    g:list
    v:list
    k:list
    i:list
    linear:list
def link(cap,arg):return H(b'attention result'+cap+arg.st)
def advance(st,words):
    h=point(st,words)
    return h,r.elements(h,1)[0]
def verify(root,s,packet):
    import queries as q
    assert len(packet)==SIZE
    tree=gt.verify(root,s,packet[:TREE],begin,active)
    data=q.Reader(packet[TREE:])
    def take(n):return read(data.take(n*16))
    sums=take(3)
    st=point(intent(root,s,tree),sums)
    def part(length,degree,left,out):
        nonlocal st
        p=[]
        for _ in range(length):
            raw=take(degree)
            st,y=advance(st,raw)
            left=q.interp([raw[0],sub(left,raw[0])]+raw[1:],y)
            p.append(y)
        ends=take(out)
        st=point(st,ends)
        return p,left,ends
    g,x,gb=part(23,2,sums[0],2)
    assert x==mul(*gb),'score endpoint'
    v,y,vu=part(25,2,sums[1],2)
    assert y==mul(*vu),'slack endpoint'
    coins=fresh(st,b'key mix',4)
    equations0=equations(tree.p,g,v,coins)
    target=sub(dot(coins,gb+[vu[1],sums[2]]),equations0[2])
    k,z,ends=part(16,3,target,4)
    direct,carried=key_end(equations0,k,ends)
    random=guard(st)
    i,result,last=part(16,12,sub(z,direct),12)
    assert result==row_end(equations0,k,carried,random,i,last),'selected maximum'
    return Proof(tree,st,sums,g,v,k,i,ends+last+[vu[0]])
def kv(head):
    z=eq(head)
    return [total(z[j:j+5]) for j in range(0,40,5)]
def broadcast(channel,head,weight):
    return [mul(mul(weight,y),x) for y in kv(head) for x in eq(channel)]
def weights(st,root,arg):
    g=arg.tree
    a=eq(g.p[20:26])
    tag,A,C,_=tags(root)
    v,*rnd=r.elements(st+b'att mix',27)
    kind=add(total(a[:20]),scale(total(a[50:60]),2))
    left=sub(g.claim,add(mul(total(a[:60]),g.z),total(a[60:])))
    virtual=sub(total(arg.amounts),total(a[45:50]))
    goal=mul(v,total([left,mul(kind,tag),mul(A,virtual)]))
    c=g.c
    goal=add(goal,add(mul(rnd[0],sub(c.value,ONE)),scale(rnd[1],MASS)))
    av=scale(mul(A,v),-1)
    cv=scale(mul(C,v),-1)
    ctrl=[mul(av,sub(y,x)) for x,y in zip(a[:20],a[20:40])]
    ctrl+=[mul(cv,add(x,y)) for x,y in zip(a[:20],a[20:40])]
    ctrl+=[mul(av,sub(y,scale(x,32768))) for x,y in zip(a[40:50],a[50:60])]
    ctrl+=bt.factors(0,c,rnd)[1]
    mix=r.elements(st+b'att linear',17)
    goal=add(goal,dot(mix,arg.linear))
    ctrl+=[mul(x,y) for x in mix[2:4] for y in eq(arg.k[13:16])[:5]]
    ctrl+=[mul(mix[-1],x) for x in eq(arg.v[20:])[:20]]
    stimes=[arg.k[:10],arg.i[:10],arg.v[10:20]]
    bq=arg.g[:7]
    bo=g.p[:7]
    bands=[eq(b+arg.k[10:13]) for b in (bq,bo)]
    for h,x,y in ((arg.k[10:],0,1),(arg.i[10:],4,5)):
        bands.extend((broadcast(bq,h,mix[x]),broadcast(bo,h,mix[y])))
    bands.append([mul(x,y) for x in mix[6:16] for y in eq(arg.i[10:])]+[ZERO]*384)
    bands.append(eq(arg.v[:10]))
    return goal,ctrl,[g.p[:10],g.p[10:20],*bt.public(c,rnd),*stimes],bands
def terminal(root,weights,u,t,w):
    _,a,(p,q,x,y,b,d,tk,ti,tv),bands=weights
    z=mul(mul(bt.overlap(p,u),bt.overlap(q,t)),dot(a[:50],w[228:278]))
    c=w[278:282]
    k=dot(tags(root),lookup(tuple(u),tuple(t[:7])))
    read0=mul(mul(bt.overlap(x,u),bt.overlap(y,t)),sub(a[50],k))
    mass=dot(eq(t[7:]),[(1<<i,0) for i in range(8)])
    bit=mul(bt.overlap(b,u),bt.overlap(d,t))
    F=[dot(eq(u),v) for v in bands]
    key=dot(F[:4],[dot(a[63:68],w[179:184]),dot(a[68:73],w[96:101]),w[184],w[185]])
    row=dot(F[4:7],[w[184],w[185],w[193]])
    value=mul(F[7],dot(a[73:93],w[248:268]))
    return total([z,mul(read0,dot(a[51:55],c)),mul(mass,dot(a[55:59],c)),
        mul(bit,dot(a[59:63],[mul(v,sub(v,ONE)) for v in c])),
        mul(bt.overlap(tk,t),key),mul(bt.overlap(ti,t),row),mul(bt.overlap(tv,t),value)])
