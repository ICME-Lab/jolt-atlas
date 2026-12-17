"""I0622. Exact reference for little-endian 32-lane Gate gaps."""
from pathlib import Path
import hashlib,csv,struct,sys
import numpy as np
from disclosure import cases,read,out,save,sha
if not __debug__:raise RuntimeError('enable checks')
M=1<<30
def ranks(x,c):
    assert 0<c<M and np.all(abs(x)<=M) and np.all((x< -c)|(x>=c))
    y=x+M-2*c*(x>=c)
    assert np.all(y[1:]>y[:-1]) and np.all((0<=y)&(y<=2*(M-c)))
    return y
def gaps(x,c):
    return np.diff(ranks(x,c),prepend=-1)-1
def widths(g,w):
    peak=np.bitwise_or.reduce(np.pad(g,(0,-len(g)%w)).reshape(-1,w),axis=1)
    return np.frexp(peak)[1].astype(int)
def pack(x,c):
    g=gaps(x,c)
    b=widths(g,32)
    assert np.all((0<=b)&(b<=31))
    q=np.pad(g,(0,-len(g)%32)).reshape(-1,32)
    starts=np.cumsum(1+4*b)-(1+4*b)
    a=np.empty(int(np.sum(1+4*b)),dtype='u1')
    a[starts]=b
    for bit in range(31):
        active=np.flatnonzero(b>bit)
        p=starts[active]+1+4*bit
        a[p[:,None]+np.arange(4)]=np.packbits(((q[active]>>bit)&1).astype('u1'),axis=1,bitorder='little')
    return struct.pack('<I',len(g))+a.tobytes()
def decode(buf,c):
    n=struct.unpack_from('<I',buf)[0]
    assert n<=2**21
    b=[];pos=[]
    off=4
    for start in range(0,n,32):
        w=buf[off]
        assert w<=31 and off+1+4*w<=len(buf)
        pos.append(off+1);b.append(w)
        off+=1+4*w
        assert not w or buf[off-4:off]!=bytes(4)
    assert off==len(buf)
    q=np.zeros((len(pos),32),dtype='<i8')
    for bit in range(30,-1,-1):
        active=np.flatnonzero(np.array(b)>bit)
        if not len(active):continue
        p=np.array(pos)[active,None]+4*bit+np.arange(4)
        raw=np.frombuffer(buf,'u1')[p]
        q[active]=2*q[active]+np.unpackbits(raw,axis=1,bitorder='little')
    assert np.all(q.ravel()[n:]==0)
    rank=np.cumsum(q.ravel()[:n]+1)-1
    assert np.all(rank<=2*(M-c))
    return rank-M+2*c*(rank>=M-c)
if __name__=='__main__':
    for c in (1<<17,1<<21):
        for n in (0,1,2,31,32,33,63,64,65,257):
            samples=[np.arange(n)-M,np.arange(n)+c,np.arange(n)+M-n+1,
                np.unique(np.r_[[-M,-c-1,c,M],np.arange(n)-M])]
            for x in samples:assert np.array_equal(decode(pack(x,c),c),x)
    ref={r['case']:r for r in read(out/'sizes.csv')}
    rows=[];bins=[];dense=[]
    for key,packet,req,r in cases(*map(Path,sys.argv[1:])):
        info=ref[key]
        live=int(info['live'])
        c=1<<min(21,max(4,(live-1).bit_length())+13)
        off=r['profile'][0]['bytes']-int(info['gate_tail'])+16*packet.startswith(b'Q3pair02')
        n=struct.unpack_from('<I',packet,off)[0]
        assert 4+4*n==int(info['gate_tail']) and n<=min(1<<21,84*1024*live)
        x=np.frombuffer(packet,'<i4',n,off+4).astype('<i8')
        code=pack(x,c)
        assert np.array_equal(x,decode(code,c))
        g=gaps(x,c)
        bw=widths(g,32)
        assert len(code)==4+len(bw)+4*sum(map(int,bw))
        for bit,f in enumerate(np.bincount(bw,minlength=32)):
            if f:bins.append(dict(case=key,bits=bit,blocks=f))
        costs={f'group{w}':4+sum(1+w//8*int(v) for v in widths(g,w)) for w in (8,16,32,64,128)}
        gamma=4+(np.sum(2*np.frexp(g+1)[1].astype(int)-1)+7)//8
        rows.append(dict(case=key,live=live,core=c,entries=n,zeros=np.sum(g==0),max_gap=int(g.max(initial=0)),
           old_B=4+4*n,**costs,gamma_B=gamma,saved_B=4+4*n-len(code),sha256=sha(code)))
        for a in sorted({c,1<<21,5<<19,11<<18,3<<20}):
            extra=x[(x< -a)|(x>=a)]
            cells=131072+2*a+len(extra)
            dense.append(dict(case=key,core=a,entries=len(extra),cells=cells,fit=int(cells<=25*2**18),
                 bytes=4+4*len(extra),packed=len(pack(extra,a))))
    save('gate-gaps',rows)
    save('gate-widths',bins)
    save('gate-core',dense)
    print(len(rows),sum(x['entries'] for x in rows),rows[1])
