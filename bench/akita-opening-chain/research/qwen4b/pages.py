"""I0653. Pack only legal Gate keys, including all unused slots."""
from pathlib import Path
import csv,hashlib,struct,sys
import numpy as np
from single import save,out
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'qwen3-packet'))
import disclosure as packet
home,raw,inputs,verify=map(Path,sys.argv[1:])
D=16384;S=16*D;A=2224128;B=4198400
def digest(y):return hashlib.sha256(np.ascontiguousarray(y)).hexdigest()
def lists():
    sizes={r['case']:r for r in packet.read(packet.out/'sizes.csv')}
    rows=[]
    for name,buf,_,report in packet.cases(raw,inputs,verify):
        start=report['profile'][0]['bytes']-int(sizes[name]['gate_tail'])+16*buf.startswith(b'Q3pair02')
        c=struct.unpack_from('<I',buf,start)[0]
        z=np.frombuffer(buf,'<i4',c,start+4)
        rows.append(('old',name,z[(z< -A)|(z>=B)].copy()))
    assert len(rows)==18
    yield rows,(26,)
    rows=[]
    for tag in ('full','row','head'):
        for r in packet.read(out/(tag+'addresses4.csv')):
            name=r['history'];arm=r['arm']
            z=np.load(home/f'{tag}keys4-{name}-{arm}.npy')
            assert z.dtype==np.dtype('<i4') and digest(z)==r['tail_sha256']
            rows.append((arm,name,z))
    assert len(rows)==24
    yield rows,(31,32)
def split(z):
    assert (np.diff(z.astype('<i8'))>0).all() and (abs(z.astype('<i8'))<=2**30).all()
    i=np.searchsorted(z,0)
    assert (z[:i]< -A).all() and (z[i:]>=B).all()
    return -A-1-z[:i][::-1],z[i:]
def options(items,n):
    rows=[]
    for arm,name,z in items:
        a,b=split(z)
        pieces=(n-25)*16-1
        groups=(int(a.max(initial=0))//65536+1)*4
        p=np.searchsorted(a,np.arange(groups+pieces+5)*D)
        assert p[groups]==len(a)
        needed=[]
        s=(1<<np.arange(15))[:,None]
        for j in range(pieces):
            count=np.diff(p[j:j+groups+1:4])
            assert count.sum()==len(a)-p[j]
            needed.append((((count+s-1)//s)*s).sum(1))
        assert not len(b)>D
        rows.append(np.stack(needed))
    demand=np.stack(rows)
    cap=(np.arange(pieces,0,-1)*D)[:,None]
    stride=(1<<np.arange(15))[None,:]
    positive=(4 if n==26 else 3)*D
    virtual=(3 if n==26 else 1)*D
    fee=cap+cap//stride+positive
    for mode in (('old',) if n==26 else ('g26','all')):
        mask=np.array([mode=='all' or a==mode for a,_,_ in items])
        top=np.max(demand[mask],axis=0)
        for e in range(15):
            j=np.flatnonzero(top[:,e]<=cap[:,0])
            if not len(j):continue
            i=j[-1]
            frontier.append(dict(blocks=n,fit=mode,page=2**e,added=i,capacity=cap[i,0],
                peak=top[i,e],over=np.sum(demand[:,i,e]>cap[i,0]),worst=demand[:,i,e].max(),
                early=fee[i,e],queries=fee[i,e]+virtual))
        for label,test in [('paired',stride==1),('shared',stride>=1)]:
            cost=np.where((top<=cap)&test,fee,1<<60)
            i,e=np.unravel_index(cost.argmin(),cost.shape)
            assert cost[i,e]<1<<60
            for j,(arm,name,z) in enumerate(items):
                amount=demand[j,i,e]
                fit=amount<=cap[i,0]
                a,b=split(z)
                old=arm=='old'
                lost=np.searchsorted(a,i*D)
                x=a[lost:]-i*D
                s=1<<e
                keyhash='';wordhash=''
                if fit:
                    cnt=np.bincount(x>>16)
                    live=(cnt+s-1)//s
                    assert s*live.sum()==amount
                    # Place each distinct x once. The spare lows in a page are all zero.
                    hi=np.zeros(cap[i,0]//s,dtype='<u2')
                    hi[:live.sum()]=np.repeat(np.arange(len(cnt)),live)
                    low=np.zeros(cap[i,0],dtype='<u2')
                    index=np.arange(len(x))+(np.cumsum(live*s-cnt)-(live*s-cnt))[x>>16]
                    low[index]=(x%65536).astype('<u2')
                    restored=np.repeat(hi.astype('<i8'),s)*65536+low
                    assert np.array_equal(restored[index],x)
                    assert np.array_equal(a[:lost],a[:lost]%max(1,i*D))
                    expected=-A-1-i*D-restored
                    assert (expected< -A).all() and (expected>=-2**33).all()
                    keyhash=digest(expected)
                    wordhash=digest(np.r_[low,hi])
                    if not old:
                        t=np.full(D,B,dtype='<i8');t[:len(b)]=b
                        v=(t+512)//1024;f=v-4100;r=t+512-1024*v
                        proposal=np.r_[f%65536,f//65536,r,1023-r]
                        assert proposal.min()>=0 and proposal.max()<65536
                        l,h,rem,comp=np.split(proposal.astype('<u2').astype('<i8'),4)
                        assert np.array_equal(1024*(4100+l+65536*h)+rem-512,t)
                        assert (rem+comp==1023).all()
                audit.append(dict(blocks=n,fit=mode,policy=label,arm=arm,history=name,page=s,added=i,
                   neg=len(a),pos=len(b),dense=lost,groups=len(np.unique(x>>16)),live=amount,
                   padded=amount-len(x),free=cap[i,0]-amount,fits=int(fit),early=fee[i,e],queries=fee[i,e]+virtual,
                   key_sha256=keyhash,word_sha256=wordhash))
            print(n,mode,label,'added',i,'page',2**e,'cap',cap[i,0],'bound',top[i,e],
                'worst',demand[:,i,e].max(),'words',cost[i,e],flush=True)
audit=[];frontier=[]
for items,sizes in lists():
    for k in sizes:options(items,k)
save('pages',audit);save('page-plans',frontier)
