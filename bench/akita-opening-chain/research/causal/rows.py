"""Account for the Q/K label removal on matching public request directories."""
import csv
from pathlib import Path
import struct
import sys

from portable import FILES

before, after, out = map(Path, sys.argv[1:4])


def read(folder):
    with (folder/"compare.csv").open() as f:
        return {r["case"]: r for r in csv.DictReader(f)}


def outside_labels(data, t, old):
    blocks = 4 if t == 1024 else 1
    pos = 4*65536*blocks
    base = (28//blocks)*(200*128*t + 8*t*t)
    for j in range(blocks):
        extra = 2*1024*t//blocks if old else 12*1024*t*int(j == 0)
        assert sum(struct.unpack_from("<65536I", data, 4*65536*j)) == base + extra
    # Keep the quotient histogram, selectors, correction lists and QA commitment.
    body = bytearray(data[pos:pos+4*65536])
    pos += 4*65536
    for _ in range(28):
        if old:
            for _ in range(24*t):
                pos += 8 if data[pos:pos+3] == b"\xff"*3 else 3
        start = pos
        pos += 16*t*2
        for _ in range(120):
            pos += 4 + 4*struct.unpack_from("<I", data, pos)[0]
        body.extend(data[start:pos])
    assert len(data)-pos == 256
    body.extend(data[pos:])
    return body


def sizes(d):
    packet = sum((d/f).stat().st_size for f in FILES)
    fixed = sum(p.stat().st_size for p in d.iterdir() if p.name not in FILES and p.name != "request")
    return packet, fixed


new = read(out)
with (out/"sizes.csv").open("x") as dst:
    writer = csv.writer(dst, lineterminator="\n")
    writer.writerow(("case height rows labels_B word_planes_B extra_R16 old_B new_B saved_B extra_other_B "
                     "request_B old_fixed_B new_fixed_B new_all_B old_products_B new_products_B").split())
    for case, r in new.items():
        t = {"54": 64, "216": 256}.get(r["panel"], 1024)
        a,b = [d/case/"public" for d in (before,after)]
        assert len(list(a.iterdir())) == len(list(b.iterdir())) == 16
        for f in ["model","registered","joint.akita","request","bits","hints", f"qa-{(512*t).bit_length()-1}.akita"]:
            assert (a/f).read_bytes() == (b/f).read_bytes()
        assert (a/"state").read_bytes()[:-256] == (b/"state").read_bytes()[:-256]
        qa,qb = [(d/"qa").read_bytes() for d in (a,b)]
        assert outside_labels(qa,t,True) == outside_labels(qb,t,False)
        old, fixed = sizes(a)
        now, new_fixed = sizes(b)
        req = (b/"request").stat().st_size
        assert now == int(r["packet_B"])
        labels = len(qa)-len(qb)
        assert labels >= 3*28*24*t and (labels-3*28*24*t)%5 == 0
        red = [sum((d/f).stat().st_size for f in ("products","qa-products")) for d in (a,b)]
        writer.writerow([case,t,28*24*t,labels,16*1024*t,10*1024*t,old,now,old-now,
                         now-old+labels,req,fixed,new_fixed,now+new_fixed+req,*red])
