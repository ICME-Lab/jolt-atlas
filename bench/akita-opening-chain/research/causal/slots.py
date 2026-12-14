"""Count occupied channels and concurrent residual neighbors from verified selected packets."""
import csv
from pathlib import Path
import struct
import sys
import numpy as np

root,out = map(Path,sys.argv[1:3])
source = Path(__file__).resolve().parents[2]/"results"/"selected-keys"


def read(d,t,state):
    p = d/("state" if state else "qa")
    b = p.read_bytes()
    k = (1 if state else (5 if t == 1024 else 2))*4*65536
    width = 1024 if state else 128
    total = active = nonempty = links = peak = 0
    prev = None
    for layer in range(57 if state else 28):
        if state:
            k += 8*t
        for plane in range(2 if state else 120):
            n, = struct.unpack_from("<I",b,k)
            k += 4
            if n:
                assert state or not 48 <= plane < 72
                v = np.frombuffer(b,dtype="<u4",count=n,offset=k)
                i = v >> 8
                assert i[-1] < t*width and (i[1:]>i[:-1]).all()
                values = (v & 255).astype(np.int16)-128
                assert np.min(values) >= -127 and np.max(values) <= 127 and (values != 0).all()
                grid = np.zeros(t*width,dtype=np.int16)
                grid[i] = values
                grid = grid.reshape(t,width)
                take = np.any(grid,axis=0)
                if state and plane == 0:
                    assert prev is not None
                    links += int(np.sum(take & np.any(prev,axis=0)))
                    peak = max(peak,int(np.max(np.abs(grid-prev))))
                    assert peak <= 127
                nonempty += 1
                active += int(np.sum(take))
            elif state and plane == 0:
                grid = np.zeros((t,width),dtype=np.int16)
            if state and plane == 0:
                prev = grid
            k += n*4
            total += n
    assert len(b)-k == (256+(4*1024*t if state and d.parent.name == "pmax" else 0))
    return total,active,nonempty,links,peak


with (source/"planes.csv").open() as f:
    checks = {(r["case"],r["part"]):r for r in csv.DictReader(f) if r["variant"]=="zero"}

with (source/"compare.csv").open() as f, out.open("x") as dst:
    w = csv.writer(dst,lineterminator="\n")
    w.writerow(("case height state_entries qa_entries state_channels qa_channels state_planes qa_planes "
                "linked_channels max_delta slots virtual_slots directory_B reads_B old_lists_B").split())
    for r in csv.DictReader(f):
        case = r["case"]
        t = {"54":64,"216":256}.get(r["panel"],1024)
        d=root/case/"public"
        if not d.is_dir():
            continue
        a,b = read(d,t,True),read(d,t,False)
        for label,v in (("state",a),("qa",b)):
            row = checks[case,label]
            assert v[:2] == (int(row["original_entries"]),int(row["active_channels"]))
        slots = a[1]+b[1]
        direct = 4*(a[0]+b[0]+57*2+28*120)
        w.writerow([case,t,a[0],b[0],a[1],b[1],a[2],b[2],a[3],a[4],slots,slots+a[3],
                    57*2*128+28*120*16,2*16*(a[2]+b[2]),direct])
