"""Check closed experiment files against the earlier public replay and reference layout."""
from pathlib import Path
import csv,hashlib,json,struct,sys
import numpy as np
import boundary as b
if not __debug__:raise RuntimeError("checks require assertions")
root=Path(sys.argv[1])
prior=root.parent/"maverick-routes"
ref=root.parent/"single-root"
pub=root/("h100" if len(sys.argv)==2 else sys.argv[2])
read=lambda n:json.loads((pub/(n+".json")).read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
old=json.loads((prior/"h100/checked.json").read_text())
manifest=pub/"inputs.sha256" if (pub/"inputs.sha256").exists() else root/"inputs.sha256"
inp={name:h for h,name in (l.split() for l in manifest.read_text().splitlines())}
for key,name in [("KL","KL.bin"),("policy","policy.txt"),("inputs","requests.bin")]:
    assert old[key]==inp[name]
for p in (prior/"source.json",ref/"pieces.csv",ref/"model.akita"):
    assert sha(p)==inp[p.name]
src=read("source-audit")
restored="exponents_from" in src
source=root/"calibration" if restored else pub
key="exponents_from" if restored else "wsums"
assert src[key]==sha(source/"wsums.txt")==old["wsums"]
if restored:
    assert inp["wsums.txt"]==old["wsums"] and inp["reuse.json"]==sha(pub/"reuse.json")
assert src["shards"]==old["shards"] and src["compressed"]==231537697280 and src["runs"]==1069
a=["source.json","pieces.csv","policy.txt","KL.bin"]
identity=b.r.hash256(b"".join(bytes.fromhex(h) for h in [inp[x] for x in a]+old["shards"]+[old["wsums"]]))
assert b.TAG==b"I0234/GGUF/v1/"+identity.hex().encode()
lines=(source/"wsums.txt").read_text().splitlines()
assert lines.pop()=="END 434" and len(lines)==len(set(lines))==434 and lines==sorted(lines)
digits={key:(int(n),int(e),int(bits)) for key,n,e,bits,_ in map(str.split,lines)}
assert len(digits)==434
vals=list(csv.DictReader((source/"conversion.csv").open()))
assert len(vals)==434 and {r["key"] for r in vals}==set(digits)
for row in vals:
    key=row['key']
    n,e,bits=digits[key]
    lo,hi=int(row["minimum"]),int(row["maximum"])
    assert e==int(row["exponent"]) and bits==1+max(max(0,hi).bit_length(),max(0,~lo).bit_length())
    assert max(abs(lo),abs(hi))<=(2**30-1 if key=="token_embd.weight" else 4095)
if restored:
    hist=list(csv.DictReader((pub/"restore.csv").open()))
    assert len(hist)==434 and {r["key"]:int(r["exponent"]) for r in hist}=={k:v[1] for k,v in digits.items()}
    assert sum(int(r["bytes"]) for r in hist)==read("trace")["compressed_bytes"]
    assert abs(sum(float(r["seconds"]) for r in hist)-src["reorder_s"])<1e-6
    print("inherited exponents from the earlier calibration")
heights=[]
book={}
for row in csv.DictReader((ref/"pieces.csv").open()):
    assert len(heights)==int(row["first_slab"])
    h,size=int(row["rows"]),int(row["slabs"])
    book[row["tensor"]]=book.get(row["tensor"],0)+h*1024*size
    heights+=[h]*size
assert {k:v[0] for k,v in digits.items() if k!="token_embd.weight"}==book
assert len(heights)==381270 and sum(heights)*1024==399676866560
layout=struct.pack("<381952H",*(heights+[0]*682))
assert hashlib.sha256(layout).hexdigest()==inp["heights.bin"]
print("matched",len(src["shards"]),"shard digests",len(digits),"integer tensor digests",len(book),"product shapes")
if sys.argv[2:]==["calibration"]:sys.exit(0)
reg=read("registration")
pin=b.r.hash256(b.TAG+b.r.hash256((ref/"model.akita").read_bytes())+b.r.hash256(layout)+(pub/"registered.bin").read_bytes())
assert pin.hex()==(pub/"pin.txt").read_text().strip()
b.bind(pin)
print("verified pin",pin.hex())
trace=read("trace")
requests=list(csv.DictReader((root.parent/"omega/unseen/targets.csv").open()))[:24]
assert all(int(t["request"])==i and int(t["batch"])==0 for i,t in enumerate(requests))
assert b.r.hash256(b"".join(bytes.fromhex(t["request_sha256"]) for t in requests))==b.REQUESTS
assert trace["tokens"]==old["tokens"]==[int(t["token"]) for t in requests]
assert trace["outputs"]==62290263552
rp=prior/"h100/routes.npy"
assert sha(rp)==old["routes"]
routes=np.load(rp,allow_pickle=False)
assert routes.shape==(24,24,1024) and hashlib.sha256(routes.tobytes()).hexdigest()==trace["route_sha256"]
layers=list(csv.DictReader((pub/"layers.csv").open()))
assert [int(t["layer"]) for t in layers]==list(range(48))
for k in ["load_s","attention_s","feed_s"]:
    assert abs(trace[k]-sum(float(t[k]) for t in layers))<1e-6
print("matched",routes.size,"route entries by digest",len(trace["tokens"]),"tokens",trace["outputs"],"raw outputs by count")
proof=read("opening")
traffic=proof["compressed_by_pass"]
expected=dict(first=src["compressed"],second=src["compressed"]*len(proof["scans"]))
if not reg.get("reused",False):expected["register"]=src["compressed"]
assert traffic==expected
if (pub/"volume.json").exists():
    vol=read("volume")
    assert vol["bytes"]==232134674688 and vol["blocks"]==1155
    assert abs(vol["GB_s"]*vol["read_s"]*1e9-vol["bytes"])<0.001
    assert read("reuse")["pin"]==pin.hex()
    phases=read("traffic")
    for stage,size in expected.items():
        assert phases[stage]["bytes"]==size and phases[stage]["decodes"]*src["compressed"]==373*size
    assert reg["reused"]==restored and trace["compressed_bytes"]==phases["inference"]["bytes"]
    if restored:assert "prepare" not in phases
    else:assert phases["prepare"]["bytes"]==trace["compressed_bytes"]
    assert len(read("copies")["pairs"])==12
assert len(proof["scans"])>=1
assert proof["anchors"]==24 and proof["terminal"]==1248 and proof["checked_columns"]==373
assert sha(pub/"proof.bin")==proof["proof_sha256"] and (pub/"proof.bin").stat().st_size==proof["proof_bytes"]
assert b.audit(pub)==read("audit")
print("matched",proof["anchors"],"anchors",proof["terminal"],"trusted reads",proof["proof_bytes"],"proof bytes")
