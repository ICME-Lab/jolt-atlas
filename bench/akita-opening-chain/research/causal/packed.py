"""Predict packed forest savings from call lengths and check the actual public files."""
import csv
from pathlib import Path
import sys
import tempfile

import blosc

from portable import FILES
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"attention"))
from traffic import trial


def depths(length,limit):
    while length:
        k = min(length,limit).bit_length()-1
        yield k
        length -= 1<<k


def savings(t):
    def scalar(bits):
        return bits*bits+2
    def frac(bits):
        return bits*bits+2*bits+3
    n = t.bit_length()-1
    blocks = 4 if t==1024 else 1
    full = 128*128*t
    gaps = 8*t*t
    layers = 28//blocks
    old = [n+14,n+14] if gaps==full//2 else [n+14,n+13,2*n+3]
    old = old*layers+list(depths(8*128*t*layers,full))
    new = list(depths((200*128*t+gaps)*layers,4*full))
    qa = 16*blocks*(sum(map(scalar,old))-sum(map(scalar,new)))
    state = 16*(14*scalar(n+14)-3*scalar(n+16)-scalar(n+15))
    fraction = 16*(14*frac(2*n+4)-7*frac(2*n+5))
    assert qa+state+fraction == {64:454176,256:593104,1024:498992}[t]
    return blocks*len(new),qa,fraction,state


def check(row):
    case = row["case"]
    t = {"54":64,"216":256}.get(row["panel"],1024)
    old, new = (v/case/"public" for v in (before,after))
    assert len(list(old.iterdir()))==len(list(new.iterdir()))==16
    changed = {"qa-products","products","state-opening","qa-opening","opening","reduction"}
    for f in old.iterdir():
        if f.name not in changed:
            assert f.read_bytes()==(new/f.name).read_bytes(),(case,f.name)
    trees,qa,frac,state = savings(t)
    def diff(name):
        return (old/name).stat().st_size-(new/name).stat().st_size
    assert diff("products")==state and diff("qa-products")==qa+frac
    def packet(p):
        return sum((p/f).stat().st_size for f in FILES)
    remainder = sum(diff(f) for f in changed-{"qa-products","products"})
    wire = packet(new)
    assert int(row["packet_B"])==wire==packet(old)-qa-frac-state-remainder
    total = sum(p.stat().st_size for p in new.iterdir())
    request = (new/"request").stat().st_size
    transport = wire
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)/"decoded"
        for k in ("hints","state","qa"):
            size,_,_,digest=trial(new/k,"shuffle",p)
            assert digest == row[k+"_sha256"] and p.read_bytes()==(new/k).read_bytes()
            transport += size - p.stat().st_size
    return [case,t,trees,qa,frac,state,remainder,28*8*t*t,16*8*t*t,16*28*8*t*t,
            packet(old),wire,packet(old)-wire,request,total-wire-request,total,transport]


before, after, out = map(Path,sys.argv[1:4])
blosc.set_nthreads(4)
with (out/"compare.csv").open() as data,(out/"sizes.csv").open("x") as dst:
    w=csv.writer(dst,lineterminator="\n")
    w.writerow(("case height qa_trees qa_saved_B fraction_saved_B state_saved_B other_saved_B "
                "skipped_words skipped_layer_buffer_B skipped_initial_writes_B previous_B packet_B "
                "saved_B request_B fixed_B total_B transport_B").split())
    for row in csv.DictReader(data):
        w.writerow(check(row))
