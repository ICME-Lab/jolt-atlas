"""Check O0414 samples, O0415 controls and unpadded address counts."""
from collections import defaultdict
import csv
import math
from pathlib import Path
import struct
import sys
import tarfile

from odd_sites import names


def write(path,records):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def read(path):
    return list(csv.DictReader(path.open()))


def tail(gaps):
    out=[0]*13
    out[6]=int(gaps[0]<17230)
    out[7]=sum(g<=17230 for g in gaps)
    group=[(x-17231,(x-17231)*(x-17232)//2) for x in gaps]
    for k in range(1,6):
        w=1<<k
        group=[(a+c,b+d) for (a,b),(c,d) in zip(group[::2],group[1::2])]
        if w==2: continue
        for ix,(s,q) in enumerate(group):
            h=w-1
            m=(s+1)//h
            if m<0 or s<0 or m*(s+1)-h*m*(m+1)//2<q:continue
            out[k-2]+=1
            if w==8:
                b=2*(s+1)-h
                c=(b-math.isqrt(b*b-8*h*q)+2*h-1)//(2*h)
                z=c*(s+1)-h*c*(c+1)//2-q
                assert 0<=z<=s and (not c or z<s+1-h*c)
                out[4]+=int(c>=65536)
                out[5]+=int(z>=65536)
                if ix+1<len(group):
                    out[10]+=1
                    out[11]+=int(c<=56919 and z<65536)
                    out[12]+=int(c<32768 and z<65536)
    return out


def expected(root):
    odd={(int(r["n"]),int(r["head"])):[int(r[t]) for t in names]
         for r in read(root/"odd/last.csv")}
    margins=read(root/"odd/margin.csv")
    cuts={}
    with tarfile.open(root/"run103/rows.tar.xz","r:xz") as t:
        for n in [1024,4096,8192,16384]:
            data=t.extractfile(f"{n}-4096.gaps").read()
            for i,raw in enumerate(struct.iter_unpack(f"<{n}i",data)):
                h=odd[n,8*i][4]
                cuts[n,8*i]=x=tail(raw)
                x[8:10]=[h.bit_count(),(h+1).bit_count()]
                assert x[7]==sum(odd[n,8*i][:2])
            assert i==143
            u=list(zip(*(v for (k,i),v in cuts.items() if k==n)))
            refs={int(r["width"]):r for r in margins if r["width"]!="dyadic" and
                  int(r["tokens"])==n and r["rule"]=="both" and r["cover"]=="aligned"}
            for k in range(4):
                assert sum(u[k])==int(refs[4<<k]["selected"])
            assert sum(u[4])==int(refs[8]["center_wide"])
            assert sum(u[5])==int(refs[8]["slack_wide"])
            row=next(r for r in read(root/"odd/switched.csv") if int(r["tokens"])==n and r["width"]=="8")
            for j,name in enumerate(("passing","covered","narrow")):
                assert sum(u[10+j])==int(row[name])
    return odd,cuts


def main():
    root=Path(sys.argv[1])
    odd,cuts=expected(root)
    print("checked archived odd and triangular samples",len(odd),len(cuts))
    if len(sys.argv)==2:return
    dest=Path(sys.argv[2])
    def hashes(name):
        return {x.split()[1]:x.split()[0] for x in (root/name/"paired.sha256").read_text().splitlines()}
    ref=hashes("run122")
    new=hashes(dest.name)
    assert ref.keys()==new.keys() and len(new)==24
    assert all(new[key]==v for key,v in ref.items() if key.endswith(".bin"))
    assert all(new[key]!=v for key,v in ref.items() if key.endswith(".ref"))
    for name in ("full-rows.csv","rowcounts.csv"):
        assert (root/"run122"/name).read_bytes()==(dest/name).read_bytes()
    checks=defaultdict(dict)
    for line in (dest/"paired.log").read_text().splitlines():
        parts=line.split()
        if not parts or parts[0] not in ("oddsample","tailsample","oddcounts","tailcounts"):continue
        n,i,*v=map(int,parts[1:])
        group=checks[parts[0]]
        assert (n,i) not in group
        group[n,i]=v
    assert checks["oddsample"]==odd and checks["tailsample"]==cuts
    print("matched all sampled tapes, block tests and row counts, unchanged 12 proof payloads")
    tailnames=["pass4","pass8","pass16","pass32","wide_center8","wide_slack8","first","all","fill_bits","joint_chunks","prior8","available8","narrow8"]
    rows=[]
    for r in read(dest/"rowcounts.csv"):
        n,i=int(r["n"]),int(r["group"])
        o=checks["oddcounts"].pop((n,i))
        t=checks["tailcounts"].pop((n,i))
        assert len(o)==len(names) and len(t)==len(tailnames)
        h=min(65536//n,(1<<29)//(n*n))
        d=dict(n=n,group=i,rows=h*n,causal=h*n*(n+1)//2,pairs=int(r["active"]),
               pair_runs=int(r["runs"]),pair_chunks=int(r["chunks"]))
        d.update(zip(names,o))
        d.update(zip(tailnames,t))
        a=d["rows"]
        assert d["positive"]+d["boundary"]==d["all"]==d["pairs"]
        assert d["positive"]+d["extra"]==d["active"]<=d["pairs"]
        assert d["needed"]<=d["extra"]<=d["boundary"]
        assert d["needed"]<=a and d["first"]<=a
        assert d["plain"]<=d["runs"]<=d["pair_runs"]+2*a
        assert d["plain_bits"]<=d["chunks"]<=d["pair_chunks"]+12*a
        assert a<=d["selected"]<=d["fill"]+a
        assert d["positive"]+d["fill"]<=4096*a
        assert a<=d["joint_chunks"]<=a+d["fill_bits"]<=a+d["fill"]
        assert 2*d["joint_chunks"]<=2*a+d["fill"]
        assert d["max_active"]<=4097 and d["max_runs"]<=128 and d["max_chunks"]<=174
        assert d["max_fill"]<=4096
        for width in (4,8,16,32):assert width*d["pass"+str(width)]<=d["causal"]-d["pairs"]
        rows.append(d)
    assert not checks["oddcounts"] and not checks["tailcounts"]
    write(dest/"odd-groups.csv",rows)
    out=[]
    for n in [1024,4096,8192,16384]:
        group=[r for r in rows if r["n"]==n]
        d={"n":n}
        for name in list(rows[0].keys())[2:]:
            d[name]=(max if name.startswith("max_") else sum)(r[name] for r in group)
        assert d["rows"]==1152*n and d["causal"]==1152*n*(n+1)//2
        a=d["rows"]
        p=d["positive"]
        copies=d["fill"]+a
        mirrors=d["joint_chunks"]
        base=p+d["plain_bits"]+copies+mirrors
        # Keep the first current key for the chunk estimate, preserving its exact run sizes.
        d.update(pair_words=d["pairs"]+3*d["pair_chunks"],odd_words=d["active"]+3*d["chunks"],
                 split_words=p+2*d["plain_bits"]+2*copies,split_sites=p+copies,
                 split_without_first=p+copies-d["first"],copies=copies,
                 split_chunk_words=p+2*d["plain_bits"]+copies+mirrors,
                 typed_axis=2*a,typed_heads=65536//(2*n),typed_reads=base+4*a,
                 mirror_axis=a,mirror_heads=65536//n,mirror_reads=base+mirrors+2*a,
                 covered8=8*d["pass8"],nominal8=6*d["pass8"]-d["wide_center8"]-d["wide_slack8"])
        out.append(d)
        print(n,"copies/row",round(copies/a,4),"saved words %",round(100*(1-d["split_words"]/d["pair_words"]),3),
              "coverage8 %",round(100*d["covered8"]/d["causal"],3),"net %",round(100*d["nominal8"]/d["causal"],3))
    write(dest/"odd-rows.csv",out)
    bands=[]
    for line in (dest/"paired.log").read_text().splitlines():
        if not line.startswith("cover8 "):continue
        n,b,h,eligible,passing,covered,narrow,active,gain,winners=map(int,line.split()[1:])
        groups=1152//h
        causal=1152*sum(range(256*b+1,256*b+257))
        assert eligible==1152*sum(t//8 for t in range(256*b,256*b+256))
        assert 0<=narrow<=covered<=passing<=eligible and 8*passing+active<=causal
        assert 0<=winners<=groups and eligible%groups==0
        fixed=168*covered-64*eligible
        assert max(0,fixed)<=gain<=104*winners*(eligible//groups)
        bands.append(dict(n=n,start=b*256,heads=h,groups=groups,causal=causal,blocks=eligible,
                          passed=passing,covered=covered,narrow=narrow,pairs=active,fixed=fixed,
                          by_group=gain,winners=winners,reference_bits=17*causal))
    sizes=[]
    for row in out:
        n=row["n"]
        data=[r for r in bands if r["n"]==n]
        assert [r["start"] for r in data]==list(range(0,n,256))
        total=lambda k:sum(r[k] for r in data)
        for k,v in zip(("passed","covered","narrow","pairs","causal"),
                       ("prior8","available8","narrow8","pairs","causal")):
            assert total(k)==row[v]
        fixed=total("fixed")
        prefix=sum(max(0,r["fixed"]) for r in data)
        adaptive=total("by_group")
        assert max(0,fixed)<=prefix<=adaptive
        bits=total("reference_bits")
        sizes.append(dict(n=n,blocks=total("blocks"),passed=total("passed"),covered=total("covered"),
                          narrow=total("narrow"),reference_bits=bits,fixed=fixed,by_window=prefix,
                          by_group=adaptive,tiles=total("groups"),winners=total("winners")))
        print(n,"bits saved, fixed / window / group %",*[round(100*x/bits,3) for x in (fixed,prefix,adaptive)])
    assert len(bands)==sum(r["n"]//256 for r in out)
    write(dest/"bands.csv",bands)
    write(dest/"cover.csv",sizes)


if __name__=="__main__":
    main()
