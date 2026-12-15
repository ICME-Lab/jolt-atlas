"""Run selected CUDA thread bodies as ordinary functions. No GPU or downloads."""
import ctypes as ct
from pathlib import Path
import sys,numpy as np,torch
import h100,trace,sweep,worker,reunite as z,low,merge as m
from low import f,add,sub,mul,ONE,ZERO,P,scale,line,eq,dot,little
lib=ct.CDLL(sys.argv[1])
def ptr(x):return ct.c_void_p(x.ctypes.data) if x is not None else ct.c_void_p()
def args(*xs):return [ptr(x) if x is None or isinstance(x,np.ndarray) else x for x in xs]
def vec(v):return np.asarray(v,dtype='<u8')
def pair(x):return tuple(map(int,x))
def rnd(label,n):return f.elements(label.encode(),n)
p=h100.Parameters.read('policy.txt')
store=h100.Store(p)
ref=trace.IntegerModel(p,None,'cpu')
direct,which=z.layout(store)
assert len(trace.inputs()[1])==24
ptx=Path('model.ptx').read_text()
entries=Path('dense.py').read_text().split('for name in "')[1].split('"')[0].split()
assert len(entries)==42==ptx.count('.visible .entry') and all('.visible .entry '+n+'(' in ptx for n in entries)
n=0
for l in range(48):
    for name,group in z.reads.items():
        if (name,l) not in direct:continue
        steps=direct[name,l]
        first=z.where[worker.tags[name]]
        for i,x in enumerate(steps):
            assert which[x//1024]==l*8+(2+i if name=='Wd' else 0)
            assert first+i in z.semantic(l)
            n+=1
assert n+24*16==48*49+24
print('42 entry points, assigned singleton pieces before head',n,'and 504 routed pieces including 120 combined down pieces, spare slabs',sum(which<0))

co,si=map(lambda x:np.array(x,dtype='<i8'),m.j.trig())
pole=rnd('pole',1)[0]
rng=np.random.default_rng(252)
sites=cells=0
for l in range(48):
    meta=z.shape(p,l)
    for c,h,k,e,mode in meta:
        if not h:continue
        x=rng.integers(-(1<<32),1<<32,h,dtype='<i8')
        t=(l*9+13*c)%1024
        half=1<<(k-1)
        x[:6]=[-half-1,-half,half-1,half,0,-1]
        inv=pow(1<<e,-1,P)
        a=vec([pole,(inv,0)])
        y=ref._rotary(torch.from_numpy(x[None,:]),l,t)[0].tolist() if mode else x.tolist()
        out=np.zeros((h+1,2),dtype='<u8')
        lib.hostCorrection(*args(x,h,k,e,mode,t,co,si,a,a[1:],out))
        rem=[((v+half)*(1<<e))%(1<<17) for v in y]
        assert all(pair(g)==add(scale(sub(pole,(w,0)),inv),(v%P,0)) for g,w,v in zip(out[:-1],rem,y,strict=True))
        assert pair(out[-1])==(inv,0)
        sites+=1
        cells+=h
print('C - D = raw integer sites',sites,'cells',cells)

def permute(x):return (x&7)|((x>>7)&248)|((x<<5)&32512)|(x&~32767)
def tensors(n):return np.zeros((n,2),dtype='<u8')
# One slot, sparse accesses on the real strides.
raw=np.zeros((50,1024,1024),dtype='<i8')
short=np.zeros((4,1024,5120),dtype='<i2')
wide=np.zeros((1024,16384),dtype='<i8')
out=tensors(52<<20)
a0,a1=rnd('a0',1024),rnd('a1',1024)
weights=vec(a0+[ZERO]*1024+a1+[ZERO]*1024)
tags=vec(rnd('tags',50))
x=np.array([-7,3,9,19],dtype='<i8')
idx=np.array([0]+[4]*24+[0,127,512,1023],dtype='<i4')
for j,t in enumerate(idx[25:]):
    xx=np.zeros((4,5120),dtype='<i8')
    xx[:,17]=x
    rz=np.zeros((4,8192),dtype='<i8')
    rz[:,1023]=-x
    for k in (17,1023):
        lib.choose(j*8192+k,0)
        lib.packZ(*args(xx,rz,4,5120,8192,5120,0,idx,3,20,short,wide,raw))
    assert raw[20,t,1023]==-x[j] and short[3,t,17]==x[j]
    wide[t,8192+17]=x[j]
routes=np.full((24,1024),19,dtype='u1')
routes[:,idx[25:]]=116
routed=np.stack([np.r_[0,np.bincount(row,minlength=128).cumsum(),row.argsort(kind='stable')] for row in routes]).astype('<i4')
for mode,k,group in [(3,5120,3),(4,8192,5)]:
    lib.choose(116*k+17,0)
    lib.inputZ(*args(short,wide,weights,mode,group,routed,47,k,0,None,None,out))
    at=permute((0 if mode==3 else 15<<20)+(23*128+116)*k+17)
    assert pair(out[at])==dot([a0[i] for i in idx[25:]],[(int(t)%P,0) for t in x])
short[0,:,35]=rng.integers(-2047,2048,1024)
for mode in (1,2,0):
    addr=np.array(direct['Wq',12],dtype='<i4')
    lib.choose(35,0)
    lib.inputZ(*args(short,wide,weights,mode,0,None,12,5120,len(addr),addr,tags,out))
    q=dot(a1 if mode==1 else a0,[(int(t)%P,0) for t in short[0,:,35]])
    for i,a in enumerate(addr):
        assert pair(out[permute(int(a)+35)])==mul(pair(tags[i]),scale(q,4096 if mode==2 else 1))
print('separate masked gate and down indices at expert 116, Q/K time vectors and column addresses')

row=rnd('row',10)
t=931
public=vec(eq(row[:7])+a0)
factor=vec([mul(pair(tag),a) for tag in tags for a in eq(row[7:])])
planes=tensors(4<<17)
rows=tensors(50*1024)
held=tensors(22*1024)
raw[:,t,:]=rng.integers(-(1<<32),1<<32,(50,1024))
raw[49,t,128:]=0
for c in range(50):
    lib.choose(1024*c+33,0)
    lib.rowZ(*args(raw,weights,1,rows))
    assert pair(rows[1024*c+33])==scale((a1 if c<6 else a0)[t],int(raw[c,t,33]))
lib.choose(33,0)
lib.retainZ(*args(rows,tags,1,held))
pieces=list(range(20,28))+list(range(36,44))+list(range(44,49))
assert all(pair(held[(i+1)*1024+33])==pair(rows[c*1024+33]) for i,c in enumerate(pieces))
directs=[i for i in range(50) if i not in pieces]
assert pair(held[33])==dot([pair(tags[c]) for c in directs],[pair(rows[c*1024+33]) for c in directs])
for rp in (0,1):
    for i in [0,1,33,126,127]:
        h=t*128+i
        lib.choose(h,0)
        lib.localZ(*args(raw,co,si,public,factor,rp,planes))
        a,b,c,d=(pair(planes[h+j*(1<<17)]) for j in range(4))
        expected=ZERO
        for role in range(50):
            for j in range(8):
                pos=j*128+i
                value=int(raw[role,t,pos])
                if role<6:
                    k=64*t+i//2
                    value=(value*int(co[k])+int(raw[role,t,pos^1])*int(si[k])*(1 if i&1 else -1)) if rp else 4096*value
                coeff=mul(mul(pair(public[i]),a0[t]),pair(factor[role*8+j]))
                expected=add(expected,scale(coeff,value))
        if rp:
            # The transpose sends the sine contribution to the adjacent raw row.
            expected=ZERO
            for role in range(50):
                for j in range(8):
                    k=64*t+i//2
                    q=pair(public[i])
                    if role<6:q=add(scale(q,int(co[k])),scale(pair(public[i^1]),int(si[k])*(-1 if i&1 else 1)))
                    expected=add(expected,scale(mul(mul(q,a0[t]),pair(factor[role*8+j])),int(raw[role,t,j*128+i])))
        assert add(mul(a,b),mul(c,d))==expected
print('50 raw roles, routed retention and parity-dependent transpose matched')
# Common contribution with the role-zero marker and five padded down roles.
common=tensors(49*6*16384)
q=vec(rnd('join',1045))
tot=ZERO
for i in range(16):
    offset=i*1024+33
    lib.choose(offset,0)
    lib.expandZ(*args(held,q,common))
    for k in range(3):
        tot=add(tot,mul(pair(common[offset+2*k*16384]),pair(common[offset+(2*k+1)*16384])))
v=add(pair(held[33]),dot(list(map(pair,q[1024:])),[pair(held[(i+1)*1024+33]) for i in range(21)]))
assert tot==mul(pair(q[33]),v)
print('common marker, two shared role axes and zero padding matched')
