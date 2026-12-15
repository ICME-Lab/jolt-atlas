"""Public binding and separable head coefficients for one recipient."""
from typing import NamedTuple
import struct
from early import H,ONE,ZERO,low,r,eq,dot,scale,mul,add,sub
if not __debug__:raise RuntimeError('assertions required')
V,D,CAP=202048,5120,5120*4096*2047
class Head(NamedTuple):
    choice:tuple
    spec:list
    claim:tuple
    query:list
    value:tuple
def bind(cap,choice):
    w,v=choice
    assert 0<=w<V and -CAP<=v<=CAP
    return H(b'I0257/decision'+cap+struct.pack('<Iq',w,v))
def total(a):
    x=ZERO
    for y in a:x=add(x,y)
    return x
def weights(h,st):
    w,value=h.choice
    assert 0<=w<V and -CAP<=value<=CAP
    m,k=divmod(w,1024)
    assert len(h.spec)==208 and len(h.query)==13
    row=eq(h.spec[:10])
    tag=h.spec[10:]
    cut=row[:320]+[ZERO]*704
    single=[ZERO]*1024
    single[k]=row[k]
    valid=add(total(tag[:197]),mul(tag[197],total(cut)))
    earlier=add(total(tag[:m]),mul(tag[m],total(row[:k])))
    c=scale(valid,value)
    rnd=r.elements(st+b'vocabulary',32)
    aim=add(mul(rnd[0],sub(sub(c,earlier),h.claim)),mul(rnd[1],h.value))
    # f, f on the partial block, f at the winner, input feature, bit test.
    rows=[row,cut,single,eq(h.query[:10]),eq(rnd[12:22])]
    # full, partial and winner block on the first 36 digits, then digit 36.
    cols=[[ZERO]*1024 for i in range(8)]
    for i,v in enumerate(tag):
        b=mul(rnd[0],v)
        for j in range(4):
            q=i+j*256
            a=scale(b,1<<j)
            cols[int(i==197)][q]=a
            if m==i:cols[2][q]=a
            if not j:
                cols[3+int(i==197)][q]=scale(a,1<<36)
                if m==i:cols[5][q]=scale(a,1<<36)
    for g,v in enumerate(eq(h.query[10:])[:5]):
        for j in range(22):
            cols[6][256+8*j+g]=scale(mul(rnd[1],v),(1 if j<11 else -1)*(1<<(j%11)))
    cols[7]=eq(rnd[22:])
    return aim,rows+cols,rnd[2:12]
def cell(a,coeff,values):
    assert len(values)==len(coeff)==10 and len(a)==13
    def term(at):
        return sub(add(mul(a[0],a[at]),mul(a[1],a[at+1])),mul(a[2],a[at+2]))
    digits=total(scale(v,1<<(4*j)) for j,v in enumerate(values[:9]))
    x=mul(term(5),digits)
    y=mul(add(term(8),mul(a[3],a[11])),values[9])
    z=dot(coeff,[mul(v,sub(v,ONE)) for v in values])
    return add(add(x,y),mul(mul(a[4],a[12]),z))
def terminal(data,u,t,values):
    fu,ft=eq(u),eq(t)
    _,pub,coeff=data
    p=[dot(row,fu if i<5 else ft) for i,row in enumerate(pub)]
    return cell(p,coeff,values)
