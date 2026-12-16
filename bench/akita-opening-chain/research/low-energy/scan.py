"""I0492. Exception and transmission counts on unchanged Q10 trajectories."""
import csv,sys,struct
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/"research/attention"))
from measure import tensor
root=Path(sys.argv[1])
out=base/"results/low-energy"
read=lambda p:list(csv.DictReader((out.parent/p).open()))
ref={(r['case'],int(r['step'])):r for r in read("guarded-norm/steps.csv")}
price=read("short-rectangle/summary.csv")
def save(name,rows):
    with (out/(name+".csv")).open("w") as f:
        w=csv.DictWriter(f,rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
B=65536
steps=[]
costs=[]
for name in dict.fromkeys(k[0] for k in ref):
    here=root/name if name.startswith("p") else root/"pnext"/name
    p,r=struct.unpack_from("<II",(here/"request").read_bytes())
    t=p+r-1
    data=np.memmap(here/"hints",mode="r",dtype="<i2")
    x=data[:t*1024].astype(np.int64).reshape(t,1024)
    data=data[t*1024:]
    masks=[]
    rows=[]
    for i in range(57):
        high=(x+32768)//B
        lo=x-B*high
        assert -32768<=lo.min() and lo.max()<32768
        info=ref[name,i]
        S=(x*x).sum(axis=1)
        T=(lo*lo).sum(axis=1)
        assert abs(high).max()<=127 and T.max()<=2**40 and S.max()<=2**56
        assert abs(x).max()==int(info["Xmax"]) and np.count_nonzero(high)==int(info["Xhigh"])
        assert int(info["Gmax"])<=196608 and int(info["Ymax"])<=7864320
        a,j=np.nonzero(high)
        change=np.zeros(t,"i8")
        np.add.at(change,a,(2*B*high[a,j]*lo[a,j]+B**2*(high[a,j]**2)))
        assert np.array_equal(T+change,S)
        large=abs(high)>=112
        mark=large.copy()
        edges=0
        if i:
            gap=abs(high-prev)
            assert gap.max()<=127
            far=gap>=96
            masks[-1]|=far
            mark|=far
            edges=int(far.sum())
        masks.append(mark)
        rows.append(dict(case=name,step=i,sites=x.size,nonzero=len(a),maxh=int(abs(high).max()),
            high_rows=len(np.unique(a)),large=int(large.sum()),edges=edges,peak=int(T.max()),
            energy=int(S.max()),gmax=int(info["Gmax"])))
        prev=high
        if i<56:
            for _ in range(5 if i%2==0 else 1):
                w,data,_=tensor(data,t*1024)
            x+=w
    assert len(data)==r*(1 if name=="pmax" else 2)
    for mask,entry in zip(masks,rows):
        entry.update(special=int(mask.sum()),live_rows=int(np.any(mask,axis=1).sum()))
    steps.extend(rows)
    def total(k):return sum(r[k] for r in rows)
    for prior in price:
        if prior["case"]!=name or prior["family"]!="both":continue
        assert int(prior["sites"])==2*total("sites")
        unfiltered=int(prior["sites"])-int(prior["saved"])
        tight=total("special")
        extra=41*total("high_rows")+16*tight
        output=int(prior["bytes"])
        old=4*total("sites")
        costs.append(dict(case=name,b=prior["b"],old=old,highs=total("nonzero"),high_rows=total("high_rows"),
            extreme=total("large"),edges=total("edges"),special=tight,special_rows=total("live_rows"),
            fallback_low=unfiltered,range_upper=2*total("sites")+unfiltered+tight,
            relative=(2*total("sites")+unfiltered+tight)/old,
            extra_bits=extra,coeff_bytes=output,full_payload_increment=output+(extra+7)//8,
            two_digit_coeff=output//2,three_digit_energy=total("high_rows")*3))
    print(name,total("high_rows"),total("large"),total("edges"),total("special"),flush=True)
save("steps",steps)
save("costs",costs)
