"""Screen triangular certificates on actual last queries. No proof timings."""
import csv
import hashlib
from pathlib import Path
import sys
import tarfile
import numpy as np

fields="tokens rule cover width total explicit eligible feasible selected omitted center_wide slack_wide words gain16".split()


def margin(n,s,q,c):
    return 1-q+c*(s+1)-(n-1)*(c*(c+1)//2)


def combine(v):
    return v[...,::2]+v[...,1::2]


def run(n,raw,exclude,rule,holes,writer):
    x=raw-(17230 if rule=="odd" else 17231)
    d=np.where(exclude,0,x)
    z=(~exclude).astype(np.int64)
    s=d
    q=d*(d-1)//2
    total=z.size
    available=int(z.sum())
    best=np.zeros((6,*z.shape),dtype=np.int64)
    constant=[n,rule,"holes" if holes else "aligned"]
    def emit(width,count,ok,values):
        passed,omitted,cw,sw,words,gain=values.sum(axis=(1,2)).tolist()
        writer.writerow([*constant,width,total,total-available,count,ok,passed,omitted,cw,sw,words,gain])
    for k in range(1,n.bit_length()):
        w=1<<k
        z,s,q=map(combine,(z,s,q))
        best=combine(best)
        cand=(z>=2) if holes else (z==w)
        top=(s+1)//np.maximum(1,z-1)
        mask=cand & (margin(z,s,q,top)>0)
        u,v,y=z[mask],s[mask],q[mask]
        hi=top[mask]
        lo=np.full_like(hi,-1)
        assert np.all(hi<1<<18)
        for _ in range(18):
            mid=(lo+hi)//2
            ok=(mid>=0)&(margin(u,v,y,mid)>0)
            hi=np.where(ok,mid,hi)
            lo=np.where(ok,lo,mid)
        slack=margin(u,v,y,hi)-1
        assert np.all((hi==lo+1)&(slack>=0)&(slack<=v))
        assert np.all((hi==0)|(margin(u,v,y,hi-1)<=0))
        assert np.all(slack<1<<32)
        if w<=64 or mask.any():
            # Direct evaluation on a deterministic sample of each width.
            ri,bi=np.where(mask)
            for j in range(0,len(ri),max(1,len(ri)//80)):
                r=int(ri[j]); a=int(bi[j])*w; c=int(hi[j])
                e=x[r,a:a+w][~exclude[r,a:a+w]]
                rem=e-c
                assert e.min()>=0 and e.size==u[j]
                assert slack[j]==(c+1)*(c+2)//2-int(np.sum(rem*(rem-1)//2))-1
        wide_c=(hi>=65536).astype(np.int64)
        wide_s=(slack>=65536).astype(np.int64)
        words=2+wide_c+wide_s
        price=u-words
        here=np.zeros_like(best)
        here[:,mask]=np.stack([np.ones_like(u),u,wide_c,wide_s,words,price])
        emit(w,int(cand.sum()),int(mask.sum()),here)
        choose=(here[5]>best[5])|((here[5]==best[5])&(here[5]>0)&(here[0]<best[0]))
        best[:,choose]=here[:,choose]
    emit("dyadic",0,0,best)
    print(*constant,available,*best.sum(axis=(1,2)).tolist())


def main():
    path,reg,dest=map(Path,sys.argv[1:])
    data=reg.read_bytes()
    assert hashlib.sha256(data).hexdigest()=="7d186eb754fc37d88da405c70c0f9340747ab92f0e16c21c861bc5348563b153"
    table=np.frombuffer(data,"<u2",131072,287472)
    assert table[17229]==1 and table[17230:].max()==0
    with tarfile.open(path/"run103/rows.tar.xz","r:xz") as tar,dest.open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(fields)
        for n in [1024,4096,8192,16384]:
            gaps=np.frombuffer(tar.extractfile(f"{n}-4096.gaps").read(),"<i4").reshape(144,n).astype(np.int64)
            assert gaps.min()>=0 and gaps.max()<len(table)
            prev=np.where(gaps,table[gaps-1],4097).astype(np.int64)
            positive=gaps<17230
            extra=np.maximum(0,4097-(positive*prev).sum(axis=1))
            edge=gaps==17230
            assert np.all(edge.sum(axis=1)>=extra)
            odd=positive|(edge & (edge.cumsum(axis=1)<=extra[:,None]))
            for kind,exclude in [("both",gaps<17231),("odd",odd)]:
                for holes in [False,True]:
                    run(n,gaps,exclude,kind,holes,writer)


if __name__=="__main__":
    main()
