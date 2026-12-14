"""Charge the table forests and check the exact bitmap against the selected-key packet."""
import csv
from pathlib import Path
import re
import struct
import sys

from portable import FILES

base, work, out = map(Path, sys.argv[1:4])
B = 65536
FOREST = 16 * (32 + 21*21 - 5*5)


def size(d):
    return sum((d / p).stat().st_size for p in FILES)


def components(log, blocks):
    text = log.read_text()
    records = {int(x): int(y) for x,y in re.findall(r"^count forest (\d+) (\d+)$", text, re.M)}
    assert sorted(records) == [3100, *[9700+32*i for i in range(blocks)], 9900]
    a,b = re.search(r"^state trees (\d+) sumcheck (\d+)", text, re.M).groups()
    return [sum(records.values()), int(a), int(b)]


with (out / "compare.csv").open() as src, (out / "sizes.csv").open("x") as dst:
    w = csv.writer(dst,lineterminator="\n")
    w.writerow(("case height tables occupied old_counts_B bitmap_B forests_B new_planes "
                "terminal_B private_words_B other_change_B older_B packet_B saved_B "
                "request_B fixed_B total_B prove_forests_ns state_trees_ns state_sumcheck_ns "
                "check_forests_ns check_trees_ns check_sumcheck_ns").split())
    for r in csv.DictReader(src):
        case = r["case"]
        t = {"54":64,"216":256}.get(r["panel"],1024)
        blocks = 4 if t == 1024 else 1
        tables = blocks + 2
        planes = tables*32*B//(1024*t)
        a,b = [d/case/"public" for d in (base,work)]
        for name in ("model","request","registered","joint.akita","hints","bits",f"qa-{t.bit_length()+8}.akita"):
            assert (a/name).read_bytes() == (b/name).read_bytes(), (case,name)
        old_state,new_state = [(d/"state").read_bytes() for d in (a,b)]
        old_qa,new_qa = [(d/"qa").read_bytes() for d in (a,b)]
        assert old_state[4*B:-256] == new_state[:-256]
        assert old_qa[(blocks+1)*4*B:] == new_qa[8192:]
        get = lambda data,k: struct.unpack_from("<65536I",data,4*B*k)
        assert sum(get(old_state,0)) == 4*57*t*1024
        for i in range(blocks):
            n = (28//blocks)*(200*t*128 + 8*t*t) + int(i == 0)*12*t*1024
            assert n == sum(get(old_qa,i)) < 2**28
        m = get(old_qa,blocks)
        assert sum(m) == 28*8*t*t < 2**28
        mask = new_qa[:8192]
        assert all(bool(x) == bool(mask[i//8] & (1<<(i%8))) for i,x in enumerate(m))
        occupied = sum(x != 0 for x in m)
        assert occupied == int(r["nonempty_bins"]) == int(r["checked_bins"])
        def diff(name):
            return (b/name).stat().st_size - (a/name).stat().st_size
        assert diff("qa-products") == FOREST*(tables-1)
        assert diff("products") == FOREST+planes*16
        prev,now = size(a),size(b)
        extra = sum(diff(name) for name in ("reduction","opening","state-opening","qa-opening"))
        assert now == int(r["packet_B"]) == prev - 4*B*tables + 8192 + FOREST*tables + planes*16 + extra
        req=(b/"request").stat().st_size
        total=sum(f.stat().st_size for f in b.iterdir())
        assert len(list(b.iterdir())) == 16
        times = [x for name in ("infer","verify") for x in components(work/case/(name+".log"),blocks)]
        w.writerow([case,t,tables,occupied,4*B*tables,8192,FOREST*tables,planes,planes*16,2*tables*32*B,
                    extra,prev,now,prev-now,req,total-now-req,total,*times])
