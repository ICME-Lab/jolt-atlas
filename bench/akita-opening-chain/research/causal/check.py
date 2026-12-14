"""Exercise modified public packets, tree encodings and the separate cheap parser."""
import csv
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

exe, root, out = map(lambda v: Path(v).resolve(), sys.argv[1:4])
mode = sys.argv[4]
assert mode in ("1", "interval", "weighted", "linked")
first, other = (root / name / "public" for name in ("p54","p54-jp"))
env = {k: v for k, v in os.environ.items() if not k.startswith("AKITA_")}
env.update(AKITA_STATE="1", AKITA_PANELS="54", AKITA_BASIS="shared", AKITA_ATTN="host",
           RAYON_NUM_THREADS="4", RUST_MIN_STACK="67108864")
files = {f.name: f.read_bytes() for f in first.iterdir()}
tests = []


def add(name, kind, buf):
    if buf is not None:
        assert bytes(buf) != files[name]
    tests.append((name,kind,buf))


def flip(name, kind, off):
    b = bytearray(files[name])
    b[off] ^= 1
    add(name,kind,b)


def replace(label, off, data):
    u = bytearray(files["qa"])
    u[off:off+len(data)] = data
    add("qa",label,u)


for name in ("qa", "qa-products", "qa-opening", "state", "products", "state-opening", "opening", "reduction"):
    v = files[name]
    for off in (0,len(v)//2,len(v)-1):
        flip(name,"flip_"+str(off),off)
    add(name,"short",v[:-1])
    add(name,"long",v+b"\0")
    add(name,"swap",(other/name).read_bytes())
    add(name,"absent",None)
for name in ("model","hints","registered","request","bits","joint.akita","state-16.akita","qa-15.akita"):
    flip(name,"bit",-1)
for start,role in ((0,"range"), (4*65536,"quotient")):
    buf = bytearray(files["qa"])
    idx = next(k for k in range(65536) if struct.unpack_from("<I",buf,start+4*k)[0]>0)
    for k,delta in ((idx,-1),((idx+1)%65536,1)):
        off = start+4*k
        struct.pack_into("<I",buf,off,struct.unpack_from("<I",buf,off)[0]+delta)
    add("qa",role+"_count_unchanged",buf)

if mode == "linked":
    # The first 16 bytes are the shared scalar, followed by row-first samples.
    assert len(files["hints"]) == 17*4
    for off in [7, 15, 16]:
        flip("reduction", "input_link_" + str(off), off)
    add("reduction", "missing_input", files["reduction"][16:])
    add("reduction", "swapped_input", (other/"reduction").read_bytes()[:16] + files["reduction"][16:])
    add("hints", "extra_embedding", bytes(54*2048)+files["hints"])
    add("hints", "short_scores", files["hints"][:-4])
src = files["qa"]
pos = 8*65536
if mode == "1":
    replace("energy_cap",pos,(2**53+1).to_bytes(8,"little"))
else:
    replace("label_too_small",pos,b"\0"*3)
    replace("sentinel_wrong",pos,b"\xff"*3+bytes([65,0,0,0,0]))
    replace("label_overflow",pos,b"\xff"*8)
    # At a multiple of 65536 both h and k can change. Find a skipped label.
    import math
    for k in range(1,10000):
        v = k<<16
        ha,hb = [math.isqrt(32*x+4295) for x in (v-1,v)]
        if ha != hb:
            break
    assert ha < hb
    replace("empty_interval",pos,(ha+k).to_bytes(3,"little"))
flip("qa","root_or_energy",pos)
start = pos + 24*64*(8 if mode=="1" else 3)
replace("future_key",start,bytes([1,0]))
replace("nonzero_padding_index",start+54*2,bytes([1,0]))
flip("qa","other_causal_key",start+2)
pos = start + 16*64*2
orig = []
for j in range(120):
    n, = struct.unpack_from("<I",src,pos)
    if n>=2:
        orig.append(pos+4)
    if j==48:
        replace("remainder_high",pos,struct.pack("<I",1))
    pos += 4+4*n
change = orig[0]
replace("zero_correction", change,bytes([128]))
replace("correction_limit", change,bytes([0]))
replace("outside",change,struct.pack("<I",(8192<<8)+129))
replace("duplicate",change+4,src[change:change+4])
flip("qa","commitment",-256)
flip("qa-products","first_packed_plane",-16*868*4)
flip("qa-products","last_packed_plane",-16)


def check(d,name,label,opt,expected=False,state="1"):
    x=subprocess.run([exe,"verify","six","request"],env=dict(env,AKITA_QA=opt,AKITA_STATE=state),
                     cwd=d,capture_output=True,text=True)
    if expected:
        assert x.returncode==0 and "verified 448 attention heads" in x.stderr and "accepted 17 greedy" in x.stdout
        return [name,label,"accepted",""]
    assert x.returncode==1 and "accepted " not in x.stdout and "panicked" not in x.stderr, (name,label,x)
    error=next(s[7:180] for s in x.stderr.splitlines() if s.startswith("Error: "))
    return [name,label,"rejected",error]


with tempfile.TemporaryDirectory() as tmp,(out/"rejections.csv").open("x") as dst:
    d=shutil.copytree(first,Path(tmp)/"packet")
    tbl=csv.writer(dst,lineterminator="\n")
    tbl.writerow(["name","case","result","reason"])
    tbl.writerow(check(d,"original","control",mode,True))
    tbl.writerow(check(d,"encoding","no_qa","0"))
    tbl.writerow(check(d,"encoding","no_state",mode,state="0"))
    tbl.writerow(check(d,"encoding","different_qa","interval" if mode=="1" else "1"))
    if mode in ("weighted", "linked"):
        tbl.writerow(check(d,"encoding","cubic","interval"))
    if mode == "linked":
        tbl.writerow(check(d,"encoding","public_input","weighted"))
    for name,label,alt in tests:
        if alt is None:
            (d/name).unlink()
        else:
            (d/name).write_bytes(alt)
        tbl.writerow(check(d,name,label,mode))
        (d/name).write_bytes(files[name])
    tbl.writerow(check(d,"restored","control",mode,True))
    print(mode,"two accepted and",len(tests)+3+int(mode in ("weighted","linked"))+int(mode=="linked"),"rejected")
