"""Replay I0767 on run103 final rows and cross-check a grouped walk."""
from collections import Counter
from pathlib import Path
import csv
import hashlib
import json
import struct
import subprocess
import sys
import tarfile

from odd_capacity import select

names = "positive boundary extra needed fill slack selected active runs chunks plain plain_bits max_active max_runs max_chunks max_fill".split()


def labels(counts):
    return len(counts), sum(n.bit_count() for n in counts.values())


def reference(gaps, lut):
    row = [(lut[g], lut[g-1] if g else 4097) for g in sorted(gaps) if g<=17230]
    w = select(row,4096)
    use = Counter((e,x) for (e,f),x in zip(row,w) if x>0)
    plain = Counter(e for e,f in row if e>0)
    positive = sum(plain.values())
    extra = sum(x>0 and e==0 for (e,f),x in zip(row,w))
    selected = sum(x>2*e for (e,f),x in zip(row,w))
    runs,bits = labels(use)
    orig = labels(Counter(row))
    fill = 4096-sum(e for e,f in row)
    slack = sum(f for e,f in row)-4097
    assert runs<=orig[0]+2 and bits<=orig[1]+12
    return [positive,len(row)-positive,extra,int(extra>0),fill,slack,selected,
            positive+extra,runs,bits,*labels(plain),positive+extra,runs,bits,fill],orig


def main():
    reg,root,host,out = map(Path,sys.argv[1:5])
    raw = reg.read_bytes()
    assert hashlib.sha256(raw).hexdigest()=="7d186eb754fc37d88da405c70c0f9340747ab92f0e16c21c861bc5348563b153"
    lut = struct.unpack_from("<131072H",raw,287472)
    assert all(x==0 for x in lut[17230:])
    stream=bytearray()
    expected=[]
    examples={}
    rows=[]
    cases=json.loads((root/"odd/capacity.json").read_bytes())["4096"]["cases"]
    def push(gaps):
        stream.extend(struct.pack(f"<{1+len(gaps)}i",len(gaps),*gaps))
        got,before=reference(gaps,lut)
        expected.append(got)
        return got,before
    for c in cases.values():
        gaps=[g for g,w,n in c["gap_w_count"] for _ in range(n)]
        push(gaps)
    with tarfile.open(root/"run103/rows.tar.xz","r:xz") as tar:
        for n in [1024,4096,8192,16384]:
            data=tar.extractfile(f"{n}-4096.gaps").read()
            for h,g in enumerate(struct.iter_unpack(f"<{n}i",data)):
                cur,prev=push(g)
                examples[n,h*8]=cur
                rows.append([n,h*8,*cur,*prev])
            assert h==143
            a=list(zip(*rows[-144:]))
            print(n,"pairs",sum(a[2])+sum(a[3]),sum(a[-2]),sum(a[-1]),
                  "odd",sum(a[9]),sum(a[10]),sum(a[11]),"needed",sum(a[5]),"shifted",sum(a[8]))
    check=subprocess.run([host,reg],input=stream,stdout=subprocess.PIPE,check=True)
    actual=[list(map(int,s.split())) for s in check.stdout.splitlines()]
    assert actual==expected
    if len(sys.argv)==6:
        device={}
        for line in Path(sys.argv[5]).read_text().splitlines():
            if line.startswith("oddsample "):
                n,h,*values=map(int,line.split()[1:])
                assert (n,h) not in device
                device[n,h]=values
        assert device==examples
    with out.open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["n","head",*names,"pair_runs","pair_chunks"])
        writer.writerows(rows)
    print("matched",len(expected))


if __name__=="__main__":
    main()
