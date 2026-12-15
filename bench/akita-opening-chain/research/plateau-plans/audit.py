"""Check I0293 counts and preserve independent minima and their catalog identifiers."""
import csv
from pathlib import Path
from collections import defaultdict

here = Path(__file__).resolve().parents[2]/"results/plateau-plans"
def read(name):
    with (here/(name+".csv")).open() as f:
        return [{k:(int(v) if v.isdigit() else v) for k,v in r.items()}
                for r in csv.DictReader(f)]
def save(name,rows):
    with (here/(name+".csv")).open("w") as f:
        w=csv.DictWriter(f,rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
def key(r):return tuple(r[x] for x in ("case","T","slots","width"))

assert __debug__ and not read('declined')
summary={r["case"]:r for r in read("summary")}
head=read("heads")
assert len({(r["case"],r["layer"],r["head"]) for r in head})==len(head)==4032
for c,s in summary.items():
    h=[r for r in head if r["case"]==c]
    assert len(h)==448 and s["marks"]==s["T"]*448
    for k in h[0].keys()-{"case","layer","head"}:
        assert s[k]==(max if k in ("max_gap","den_max") else sum)(r[k] for r in h)
assert sum(s["pairs"] for s in summary.values())==1656937408
assert sum(s["zeros"]-s["marks"] for s in summary.values())==1
caps=defaultdict(list)
for r in read("windows"):
    caps[r["case"],r["source_bits"]].append(r)
    assert r["negative256"]==r["neg_binary"]==r["cutoff8b_bins"]==0
assert len(caps)==27
for (c,w),rs in caps.items():
    assert [r["window"] for r in rs]==list(range(1<<(10-w)))
    assert sum(r["mass"] for r in rs)==summary[c]["pairs"]-summary[c]["marks"]
clips={r["width"]:r for r in read("clipped")}
for w,r in clips.items():
    assert r["tested_endpoints"]==16760837
    assert r["residual"]==r["K"]*128+1 and r["union"]==r["residual"]-1+(1<<w)
shapes=read("shapes")
plans=read("plans")
assert len(set(map(key,shapes)))==len(shapes)==37 and len(plans)==233
minima=[]
short=[]
for s in shapes:
    name,t,b,w=key(s)
    H=448 if name=="Q10" else 40
    n,A=s["N"],s["K"]*s["L"]
    assert n==H*t*(t+1)//2
    u=1<<(t-1).bit_length()
    mirror=H*u*(u+1)//2
    assert s["pairs_only"]==b*mirror
    if H==448:
        tile=2*mirror//128 if w<10 else 0
    else:
        assert s["K"]==clips[w]["K"]
        tile=0
    count=A*((n.bit_length()+w-1)//w)
    v=b*(mirror+tile+count)
    assert count==s["count_words"] and v==s["total"]
    candidates=[r for r in plans if key(r)==key(s)]
    assert [r["vars"] for r in candidates]==list(range(min(20,(v-1).bit_length()),(v-1).bit_length()+1))
    for r in candidates:
        g=[int(j) for j in r["geometry"].split("/")]
        unit=1<<r["vars"]
        vol=r["polys"]*unit
        assert g[0]==r["polys"] and g[1]*g[3]*g[4]==unit
        assert r["padded"]==vol-v and 0<=vol-v<unit
        assert r["source_B"]==vol*(1 if w<=8 else 2) and r["digits"]==vol*g[5]
        r["first_recursive"]=r["first"]+r["recursive"]
        r["recipient_B"]=r["commitment_B"]+r["payload_B"]+s["bytes_b"]
    best=dict(zip(("case","T","slots","width"),key(s)))
    for k in ("source_B","digits","first_recursive","recipient_B"):
        r=min(candidates,key=lambda x:x[k])
        best[k]=r[k]
        best[k+"_vars"]=r["vars"]
    minima.append(best)
    if H==448 and w<=10:
        for c,r in summary.items():
            if r["T"]!=t:continue
            m=caps[c,w]
            # Both widths can use a single signed source digit after shifting.
            # Charge a public 32-bit cap per window. No assumption on other inputs.
            raw=mirror+tile+A
            stored=((raw+(1<<20)-1)>>20)<<20
            short.append(dict(case=c,T=t,width=w,windows=len(m),cap_B=4*len(m),
                positive256=sum(v["positive256"] for v in m),max_count=max(v["max"] for v in m),
                full_entries=v,capped_entries=raw,storage20_B=stored*(1 if w<=8 else 2)))
save("minima",minima)
save("capped",short)
print("ok",len(head),len(clips),len(shapes),len(plans),len(short))
