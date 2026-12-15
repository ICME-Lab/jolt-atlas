"""Control for coding just the mask on unmodified proofs. Also audit the new directory."""
import csv
import hashlib
from pathlib import Path
import re
import sys
import tempfile

import blosc

from quarter import MASK,pack,unpack,windows
from portable import verify
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"attention"))
from traffic import trial

exe,old,orig,new,out = [Path(x).resolve() for x in sys.argv[1:6]]
blosc.set_nthreads(4)


def compressed(buf,tmp):
    src = tmp/"raw"
    src.write_bytes(buf)
    restored = tmp/"restored"
    length,_,_,sha = trial(src,"shuffle",restored)
    assert sha==hashlib.sha256(buf).hexdigest() and restored.read_bytes()==buf
    return length


def read(path):
    return {r["case"]:r for r in csv.DictReader(path.open())}


def run(tmp):
    a,b = (read(d/"sizes.csv") for d in (orig,out))
    claims = read(orig/"compare.csv")
    saved = Path(__file__).resolve().parents[2]/"results/slot-windows/windows.csv"
    scan = {r["case"]:r for r in csv.DictReader(saved.open()) if r["windows"]=="4"}
    with (out/"windows.csv").open("x") as log:
        dst = csv.writer(log,lineterminator="\n")
        dst.writerow(("case height old_B hierarchy_B new_B old_transport_B hierarchy_transport_B new_transport_B "
                      "map_B windows_B slots links width coefficients projected_pairs "
                      "old_high_commit_ns high_commit_ns old_high_range_ns high_range_ns old_high_reduction_ns "
                      "high_reduction_ns old_verify_range_ns verify_range_ns old_verify_reduction_ns verify_reduction_ns").split())
        for case,u in b.items():
            t = int(u["height"])
            offset = 4*1024*t if claims[case]["panel"]=="cover" else 0
            left,right = (x/case/"public" for x in (old,new))
            x,y = ((p/"state").read_bytes() for p in (left,right))
            assert x[:offset]==y[:offset]
            m = x[offset:offset+MASK]
            encoded = x[:offset]+pack(m)+x[offset+MASK:]
            dec,n = unpack(encoded[offset:])
            restored = encoded[:offset]+dec+encoded[offset+n:]
            assert restored==x
            # Use only this reconstructed state and the public packet.
            d = tmp/case
            d.mkdir()
            for p in left.iterdir():
                (d/p.name).write_bytes(restored if p.name=="state" else p.read_bytes())
            verify(exe,d,claims[case],old.name)
            copy = int(a[case]["packet_B"])+n-MASK
            wire = int(a[case]["transport_B"])+compressed(encoded,tmp)-compressed(x,tmp)
            q,start,end,slots,links,carries = windows(y[offset:],t)
            assert q==m and n==start and carries==0
            assert len(y)==offset+end+1532
            assert [start,end,slots,links]==[int(scan[case][k]) for k in ["channel_map_B","directory_B","slots","links"]]
            assert int(u["packet_B"])==copy+(end-start)+(int(u["openings_B"])-int(a[case]["openings_B"]))-16*({64:39+4,256:43+6,1024:49+8}[t])
            s,r,sv,rv = [(z/case/(name+".log")).read_text() for name in ("infer","verify") for z in (old,new)]
            l,count,width,coeff = map(int,re.search(r"^quarter lanes (\d+) parts (\d+) width (\d+) coefficients (\d+)",r,re.M).groups())
            assert t==4*l
            assert f"slots {slots} links {links} projected {l*count}" in r
            assert f"slots {slots} links {links} projected 0" in rv
            phases = [int(re.search(pattern,text,re.M)[1]) for pattern,data in [
                (r"^high prepare_commit (\d+)",[s,r]),
                (r"^high range (\d+)",[s,r]),(r"^high range \d+ sumcheck (\d+)",[s,r]),
                (r"^high range (\d+)",[sv,rv]),(r"^high range \d+ sumcheck (\d+)",[sv,rv])] for text in data]
            dst.writerow([case,t,a[case]["packet_B"],copy,u["packet_B"],a[case]["transport_B"],wire,u["transport_B"],
                          start,end-start,slots,links,width,coeff,l*count,*phases])


with tempfile.TemporaryDirectory() as temp:
    run(Path(temp))
