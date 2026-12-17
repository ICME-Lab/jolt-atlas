"""I0638. Derive the actual slab addresses, wire sizes and workspace lower bounds."""
import csv
from pathlib import Path
if not __debug__:raise RuntimeError('enable checks')
dest=Path(__file__).resolve().parents[2]/'results/qwen3-row-cost'
def read(name):return list(csv.DictReader((dest/'run83'/(name+'.csv')).open()))
def save(name,data):
    with (dest/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,data[0],lineterminator='\n')
        w.writeheader()
        w.writerows(data)
def lg(n):return (n-1).bit_length()
def blocks(x,k):return [lg(min(1<<k,x-i)) for i in range(0,x,1<<k)]
def fields(r,f):
    return 16*sum(2+d*(3*d+7)//2 for d in r),16*sum(4+d*(3*d+11)//2 for d in f)
est=[];splits=[];plans={}
for b in range(4,11):
    n=1<<b;m=1024*n
    units=[('gate',84,m),('triangle',448,n*n//2),('diag',448,n//2)]
    rr=blocks(959*m,27);ff=sum((blocks(count*size,26) for kind,count,size in units),[])
    A,B=fields(rr,ff)
    for name,r,f in [('packed',29,27),('joined',30,28)]:
        R=blocks(959*m,r)
        length=sum(k*d for _,k,d in units)
        F=blocks(length,f)
        assert sum(2**i for i in R)==1024*m
        z=0;seen=set()
        for j,depth in enumerate(F):
            start=z
            for kind,count,step in units:
                base=sum(a*d for _,a,d in units if d>step)
                lo=max(base,start);hi=min(base+count*step,start+(1<<depth))
                if lo>=hi:continue
                assert lo==z and (lo-start)%step==(lo-base)%step==(hi-lo)%step==0
                offset=(lo-start)//step
                index=(lo-base)//step
                size=(hi-lo)//step
                assert kind!='diag' or (offset%512==0 and index==0 and size==448)
                assert (offset+size)*step<=1<<depth
                for t in range(size):
                    assert (kind,index+t) not in seen
                    seen.add((kind,index+t))
                    for e in (0,1,step//2-1,step-1):
                        assert start+(offset+t)*step+e==base+(index+t)*step+e
                splits.append(dict(arm=name,n=n,slab=j,depth=depth,kind=kind,step=step,first=index,used=size,offset=offset))
                z=hi
            if j+1<len(F):assert z-start==1<<depth
        assert z==length and len(seen)==980
        C,D=fields(R,F)
        plans[name,n]=C-A,D-B
        est.append(dict(arm=name,n=n,range_old=' '.join(map(str,rr)),range_new=' '.join(map(str,R)),
            sites_old=' '.join(map(str,ff)),sites_new=' '.join(map(str,F)),
            old_sites=sum(1<<i for i in ff),new_sites=sum(1<<i for i in F),occupied_domain=length,
            range_zeros=1024*m-sum(1<<i for i in rr),
            range_temp=16<<max(R),fraction_temp=96<<max(F),range_B=C-A,lookup_B=D-B,
            per_lane=C+D-A-B))
out=[]
for r in read('stride-layout'):
    size=int(r['new']);n=int(r['padded']);lanes=int(r['lanes'])
    for name in ('packed','joined'):
        a,b=plans[name,n]
        out.append(dict(case=r['case'],arm=name,n=n,lanes=lanes,original=size,range_B=a,lookup_B=b,
                        predicted=size+lanes*(a+b)))
assert sum(plans['packed',1024])==-167120
assert sum(plans['joined',1024])==-206016
save('slab-plan',est)
save('slab-splits',splits)
save('slab-forecast',out)
print(len(out),len(splits),plans['packed',1024],plans['joined',1024])
