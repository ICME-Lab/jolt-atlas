"""Count the removed energy stream, check both encodings, and isolate wire and transport changes."""
import csv
import math
from pathlib import Path
import struct
import sys
import tempfile

import blosc

from portable import FILES
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"attention"))
from traffic import trial


def check(row):
    case = row["case"]
    t = {"54":64,"216":256}.get(row["panel"],1024)
    old, new = (v/case/"public" for v in (before,after))
    assert len(list(old.iterdir()))==len(list(new.iterdir()))==16
    changed = {"state","qa-products","products","state-opening","qa-opening","opening","reduction"}
    for f in old.iterdir():
        if f.name not in changed:
            assert f.read_bytes()==(new/f.name).read_bytes(),(case,f.name)
    before_state = (old/"state").read_bytes()
    after_state = (new/"state").read_bytes()
    n = 57*t
    assert len(before_state)==len(after_state)+8*n
    assert before_state[8*n:-512]==after_state[:-512]
    assert before_state[-512:-256]!=after_state[-512:-256]
    assert before_state[-256:]!=after_state[-256:]
    head = len(after_state)-68352-255*4-512
    assert head == (4*1024*t if row["panel"]=="cover" else 0)
    slots = int.from_bytes(after_state[head:head+68352],"little").bit_count()
    free = {64:8,256:12,1024:20}[t]*1024-slots-171
    assert free >= 0
    energy = struct.unpack_from(f"<{n}Q",before_state)
    qmin,qmax,largest,off,diff_q = 1<<30,0,0,0,0
    for s in energy:
        assert s <= 1<<56
        h = math.isqrt(4*s+4295)
        q = (2**31+h)//(2*h)
        assert h*h <= 4*s+4295 < (h+1)**2 and 0<=2**31+h-2*q*h<2*h
        digits = [q//(255**i)%255-127 for i in range(3)]
        assert q == 8290687+sum(v*255**i for i,v in enumerate(digits))
        assert q == q%256+256*(q//256) and q//256<65536
        qmin,qmax=min(qmin,q),max(qmax,q)
        largest=max(largest,*map(abs,digits))
        early = math.isqrt(32*(s//8)+4295)
        off+=int(h!=early)
        diff_q+=int(q!=(2**31+early)//(2*early))
    def diff(name):
        return (old/name).stat().st_size-(new/name).stat().st_size
    assert diff("products")==diff("qa-products")==0
    def packet(p):
        return sum((p/f).stat().st_size for f in FILES)
    remainder = sum(diff(f) for f in changed-{"state"})
    wire = packet(new)
    assert int(row["packet_B"])==wire==packet(old)-8*n-remainder
    total = sum(p.stat().st_size for p in new.iterdir())
    request = (new/"request").stat().st_size
    transport = wire
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)/"decoded"
        for k in ("hints","state","qa"):
            size,_,_,digest=trial(new/k,"shuffle",p)
            assert digest == row[k+"_sha256"] and p.read_bytes()==(new/k).read_bytes()
            transport += size - p.stat().st_size
    return [case,t,n,8*n,remainder,qmin,qmax,largest,off,diff_q,slots,free,head,packet(old),wire,
            packet(old)-wire,request,total-wire-request,total,transport]


before, after, out = map(Path,sys.argv[1:4])
blosc.set_nthreads(4)
with (out/"compare.csv").open() as data,(out/"sizes.csv").open("x") as dst:
    w=csv.writer(dst,lineterminator="\n")
    w.writerow(("case height sqrt_div_pairs energy_saved_B other_saved_B min_q max_q max_abs_digit "
                "wrong_if_floor wrong_q_if_floor slots unoccupied cover_state_B previous_B packet_B saved_B request_B "
                "fixed_B total_B transport_B").split())
    for row in csv.DictReader(data):
        w.writerow(check(row))
