"""Read only the archived 21-cell Q10 gate panels. Check the translated product."""
import csv,hashlib,struct,sys
from pathlib import Path
import numpy as np
if not __debug__:raise RuntimeError('assertions required')
base,out=map(Path,sys.argv[1:])
low=np.array([0,2,4,7,11,36,46,59,82,4096],dtype='i4')
corr=np.array([0,1,2,3,4,3,2,1,0,0],dtype='i4')
width=np.array([1,1,2,3,24,9,12,22,0,0],dtype='i4')
def act(g):
    return np.maximum(g,0)-corr[np.searchsorted(low[1:],abs(g),side='right')]
def unpack(raw):
    p=np.frombuffer(raw,dtype=np.uint8).reshape(-1,3)
    z=(p[:,0].astype('u4') | p[:,1].astype('u4')<<8 | p[:,2].astype('u4')<<16)
    a=np.empty((len(p),8),dtype='u1')
    for j in range(8):a[:,j]=(z>>(3*j))&7
    return a.reshape(64,256,1024)
def reconstruct(d):
    s,t,j=d[:3]
    k=2*t+j
    assert s.max()<=1 and t.max()<=4 and j.max()<=1
    a=d[3]+8*d[4]
    b=d[5]+8*d[6]
    assert ((t==4)|(a+b==width[k])).all()
    mag=low[k]+a+(t==4)*(64*b+j*s)
    g=(1-2*s)*mag
    u=sum(d[7+i]<<(3*i) for i in range(7))-524288
    assert g.min()>=-8192 and g.max()<=8191 and u.min()>=-524288 and u.max()<=524287
    f=(1-s)*mag-corr[k]
    z=d[14]+8*d[15]-8
    carry=d[16]+8*d[17]+64*d[18]-64
    assert np.array_equal(carry*16+z,((1-s)*(low[k]%16+a)-corr[k])*(u%64))
    assert -8<=z.min() and z.max()<=7
    assert np.array_equal(f,act(g))
    return g,u,f,z
def translated(g,u,f,z):
    y=np.where(g>=2032,2032+g%16,np.where(g< -2032,-2048+g%16,g))
    side=np.where(y>=2032,1,np.where(y< -2032,-1,0))
    t=abs(g-y)//16
    assert t.max()<=384 and np.array_equal(g,y+side*16*t)
    assert np.array_equal(f-16*t*(side==1),act(y))
    assert y.min()>=-2048 and y.max()<=2047
    b=u//16
    c=u%16
    assert b.min()>=-32768 and b.max()<=32767
    assert np.array_equal((act(y)*c+8)%16-8,z)
    prod=f.astype('i8')*u
    assert np.array_equal(prod-z,16*((prod+8)//16))
    w=(prod+8)//16
    assert w.min()>=-2**29 and w.max()<2**29
    return side
def layers(rows,heads,archive):
    for tile in range(3):
        buf=archive.read(3<<21)
        heads.update(buf)
        d=unpack(buf)
        n=28*rows
        for i in range(0,n,256):
            p=(i//256)*21
            data=d[p:p+19,:min(256,n-i)].astype('i4')
            g,u,f,z=reconstruct(data)
            side=translated(g,u,f,z)
            yield g,u,side
def run(label,capacity,answers):
    p=base/label
    data=p/'input.bin'
    req=(p/'request').read_bytes()
    P,R=struct.unpack_from('<II',req)
    assert len(req)==8+4*(P+R)
    time=P+R-1
    assert time<=capacity and R<=answers
    model=(p/'model').read_bytes()
    table=np.frombuffer(model[-1026:],'<i2')
    x=np.arange(-8192,8192,dtype='i4')
    assert np.array_equal(act(x),table[np.clip(x,-256,256)+256]+np.maximum(0,x-256))
    low_count=(28*42*capacity+149*9*answers+16383)//16384
    panels=(capacity+26)//27
    start=low_count*(3<<21)
    assert data.stat().st_size>=start+panels*3*(3<<21)
    counts=np.zeros(12,dtype='i8')
    gmin,umin,gmax,umax=8192,524288,-8192,-524288
    digest=hashlib.sha256()
    with data.open('rb') as fp:
        fp.seek(start)
        for j in range(panels):
            rows=max(0,min(27,time-27*j))
            for g,u,side in layers(rows,digest,fp):
                counts+=np.array([g.size,(side<0).sum(),(side>0).sum(),(g==0).sum(),
                   (abs(g)>=82).sum(),(abs(g)>=256).sum(),(abs(g)>=512).sum(),(abs(g)>=1024).sum(),
                   (abs(g)>=2048).sum(),(abs(u)>=32768).sum(),(u< -32768).sum()+(u>=32768).sum(),
                   (abs(u)>=16384).sum()],dtype='i8')
                gmin=min(gmin,g.min());gmax=max(gmax,g.max())
                umin=min(umin,u.min());umax=max(umax,u.max())
        assert fp.tell()==start+panels*3*(3<<21)
    assert counts[0]==time*28*3072
    return [label,P,R,time,gmin,gmax,umin,umax,*counts,hashlib.sha256(req).hexdigest(),
            hashlib.sha256(model[-1026:]).hexdigest(),digest.hexdigest()]
with (out/'qwen.csv').open('w') as f:
    log=csv.writer(f,lineterminator='\n')
    log.writerow('request prompt answers time gate_min gate_max up_min up_max sites negative positive zeros g82 g256 g512 g1024 g2048 u32768 u_outside_i16 u16384 request_sha256 silu_sha256 gate_stream_sha256'.split())
    for label,cap,n in [('p54-jp',54,24),('p54-en',54,24),('p54',54,24),('p216',216,96),('p1024',1024,128),('p1001',1024,1001)]:
        row=run(label,cap,n)
        print(*row[:-3],flush=True)
        log.writerow(row)
        f.flush()
