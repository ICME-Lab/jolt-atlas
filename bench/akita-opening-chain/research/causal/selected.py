"""Account for the two selected-key sumchecks and the witness in the state opening."""
import csv
from pathlib import Path
import re
import struct
import sys

from portable import FILES

base, work, out = map(Path, sys.argv[1:4])


def split(d,t,public):
    data=(d/"qa").read_bytes()
    pos=(5 if t == 1024 else 2)*4*65536
    kept=bytearray(data[:pos])
    for _ in range(28):
        if public:
            pos+=32*t
        start=pos
        for _ in range(120):
            pos+=4+4*struct.unpack_from("<I",data,pos)[0]
        kept.extend(data[start:pos])
    assert len(data)-pos == 256
    return kept+data[pos:]


def size(d):
    return sum((d/p).stat().st_size for p in FILES)


def costs(f):
    x=f.read_text()
    return [int(re.search("^"+name+r" (\d+)",x,re.M)[1]) for name in ("qa selection","qa opening","state opening")]


with (out/"compare.csv").open() as src, (out/"sizes.csv").open("x") as dst:
    w=csv.writer(dst,lineterminator="\n")
    w.writerow(("case height bits planes selectors_B bit_words_B new_QA_B new_state_B "
                "older_B packet_B saved_B request_B fixed_B total_B "
                "prove_selection_ns prove_qa_open_ns prove_state_open_ns check_selection_ns").split())
    for r in csv.DictReader(src):
        c=r["case"]
        t={"54":64,"216":256}.get(r["panel"],1024)
        d=t.bit_length()-1
        a,b=[p/c/"public" for p in (base,work)]
        for name in ("model","request","registered","joint.akita","hints","bits",f"qa-{d+9}.akita"):
            assert (a/name).read_bytes() == (b/name).read_bytes(), (c,name)
        assert (a/"state").read_bytes()[:-256] == (b/"state").read_bytes()[:-256]
        assert split(a,t,True) == split(b,t,False)
        def delta(name):
            return (b/name).stat().st_size-(a/name).stat().st_size
        new = 16*(1+3*(d+9)+2+(d+2)*(d+9)+2+d)
        assert delta("qa-products") == new
        assert delta("products") == 16*(d//2)
        assert delta("qa") == -28*32*t
        prev,now=size(a),size(b)
        assert now == int(r["packet_B"])
        req=(b/"request").stat().st_size
        total=sum(f.stat().st_size for f in b.iterdir())
        assert len(list(b.iterdir())) == 16
        check=int(re.search(r"^qa selection (\d+)",(work/c/"verify.log").read_text(),re.M)[1])
        w.writerow([c,t,d,d//2,28*32*t,d*1024*t,new,16*(d//2),prev,now,prev-now,
                    req,total-req-now,total,*costs(work/c/"infer.log"),check])
