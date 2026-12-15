"""Independent accounting for the two opening schedules at each block size."""
from pathlib import Path
import csv,sys
root=Path(sys.argv[1])
def read(name):return list(csv.DictReader((root/f"{name}.csv").open()))
def integer(r):return {f:(int(v) if v.isdigit() else v) for f,v in r.items()}
plans={(r["k"],r["n"],r["group"]):r for r in map(integer,read("plans"))}
choices=[integer(x) for x in read("choices")]
assert not read("refused") and len(choices)==75 and len(plans)==110
out=csv.writer((root/"screen.csv").open("w",newline=""),lineterminator="\n")
out.writerow("pairs n schedule peak_partial_B max_coeff i32 raw_plus_weights_plus_dense_B model_B deferred_B trace_rounds_B".split())
seen=set()
for r in choices:
    k,n,c,s=r["k"],r["n"],r["groups"],r["mode"]
    assert (k,n,s) not in seen and k*c==24 and 26<=n<=30
    seen.add((k,n,s))
    rows=[plans[k,n,t] for t in (["all"] if s=="grouped" else ["base"]*(c-1)+["head"])]
    assert len(rows)==r["proofs"] and sum(a["count"] for a in rows)==c
    lim=0
    for a in rows:
        parts=[list(map(int,u.split("/"))) for u in a["geometry"].split()]
        if a["count"]>1:parts=parts[:1]*(c-1)+parts[1:]
        assert len(parts)==a["count"]
        wgt=part=img=response=0
        for w,D,S,P,b,d,B,l,p1,p2 in parts:
            assert D*P*b==2**n and D%S==0 and (d,B) in [(1,13),(2,7)]
            wgt+=w*d*(1<<n)
            part+=w*b*S
            img+=w*b*D*l
            response+=d*P*D
            # Charge each response digit separately. No sum over independent groups.
            lim=max(lim,(4095 if d==1 else 127)*w*b*(p1+2*p2))
        assert (wgt,part,img,response)==tuple(a[x] for x in ("digits","partials","images","responses"))
    assert sum(a["responses"]*4 for a in rows)==r["response_B"]
    assert sum(a["partials"]*16 for a in rows)==r["partial_B"]
    assert sum(a["images"]*8 for a in rows)==r["image_B"]
    assert r["per_slot_B"]==r["messages_B"]+sum(a["payload_B"] for a in rows)
    # Retain the initial peer-digest row for any prior trace checkpoint.
    reduced=r["per_slot_B"]-16*c*(1+n-10)
    raw=sum(r[x] for x in ("max_raw_B","max_weights_B","simultaneous_B"))
    out.writerow([k,n,s,max(16*a["partials"] for a in rows),lim,int(lim<2**31),raw,
                  r["per_slot_B"],reduced,16*c*(3*10+10*10)])
print(len(plans),"catalog rows,",len(choices),"opening choices checked")
