"""I0233 public replay. The catalog and pin are independent verifier inputs."""
from pathlib import Path
import hashlib,json,os,struct,subprocess,sys,tempfile
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"single-root"))
import check as r
TAG=b"I0233/full-registered-root/v1"

def bind(pin):
    assert len(pin)==32
    r.domain=lambda t: TAG+pin+struct.pack("<I",t)
def rowpoint(t):
    return r.elements(r.domain(t)+b"row",10)
def statement(record):
    t=record["trial"]
    state=r.domain(t)
    q=[]
    for k,ds in enumerate(r.prepare(record)):
        state=r.bind(state,ds)
        if k:q.append(r.draw(state))
    point=q[:3]+q[8:15]+rowpoint(t)+q[3:8]+q[15:]
    assert len(point)==30
    return r.hash256(r.domain(t)+state)+r.little(point)+r.little(record["model"])
def run(exe,pub,root,pin,output=None):
    cat=(root/"model.akita").read_bytes()
    heights=(root/"heights.bin").read_bytes()
    reg=(pub/"registered.bin").read_bytes()
    assert len(reg)==256 and pin==r.hash256(TAG+r.hash256(cat)+r.hash256(heights)+reg)
    bind(pin)
    req=[]
    rounds=sorted(pub.glob("rounds*.json"))
    assert rounds
    for i,path in enumerate(rounds):
        record=json.loads(path.read_text())
        assert record["trial"]==i and len(record["anchors"])==24
        assert len(record["rounds"])==20 and all(len(g)==24 and all(len(v)==3 for v in g) for g in record["rounds"])
        assert r.audit(record)==(24,96)
        proof=(pub/f"proof{i}.bin").read_bytes()
        assert 0<len(proof)<2**20
        req.extend([b"O",statement(record),struct.pack("<Q",len(proof)),proof])
        print("local checks",i,24,96,len(proof),hashlib.sha256(proof).hexdigest(),flush=True)
    subprocess.run([str(exe.resolve()),"check",pin.hex()],cwd=root,input=b"".join(req)+b"Q",stderr=output,check=True)

if __name__=="__main__":
    # The driver has no device dependency. Derive the shape from public row pieces.
    import csv,shutil
    exe,ref,pub=map(lambda q:Path(q).resolve(),sys.argv[1:4])
    pin=bytes.fromhex(sys.argv[4])
    with tempfile.TemporaryDirectory() as name:
        base=Path(name)
        shutil.copyfile(ref/"model.akita",base/"model.akita")
        (base/"results").mkdir()
        shutil.copyfile(pub/"registered.bin",base/"results"/"registered.bin")
        h=[]
        for row in csv.DictReader((ref/"pieces.csv").open()):
            assert len(h)==int(row["first_slab"])
            h+=[int(row["rows"])]*int(row["slabs"])
        assert len(h)==381270 and sum(h)*1024==399676866560
        (base/"heights.bin").write_bytes(struct.pack("<381952H",*(h+[0]*682)))
        run(exe,pub,base,pin)
