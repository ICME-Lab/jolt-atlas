"""Cache the two CPU inputs to an accepted registration, pin them off the volume."""
from pathlib import Path
import hashlib,json,time
import cache

sizes={"residues":586678272,"direct":536870912}
def sha(b):return hashlib.sha256(b).hexdigest()

def save(key_hash,pin,residues,direct):
    start=time.perf_counter()
    dest=cache.root/"registration"
    dest.mkdir(exist_ok=True)
    assert not dest.is_symlink()
    meta=dict(key=key_hash,pin=pin.hex())
    for name,b in zip(sizes,[residues,direct]):
        assert len(b)==sizes[name]
        meta[name]=sha(b)
        cache.put(dest/(name+".bin"),b)
    data=(json.dumps(meta,indent=2)+"\n").encode()
    cache.put(dest/"reuse.json",data)
    Path("results/reuse.json").write_bytes(data)
    return time.perf_counter()-start

def replay(fixed,ref):
    start=time.perf_counter()
    dest=cache.root/"registration"
    assert ref.read_bytes()==(dest/"reuse.json").read_bytes()
    meta=json.loads(ref.read_text())
    assert fixed.rx(1)==b"K" and sha(fixed.rx(2*fixed.P*fixed.D*8))==meta["key"]
    before=time.perf_counter()
    for name,n in sizes.items():
        p=dest/(name+".bin")
        assert not p.is_symlink() and p.stat().st_size==n
        data=p.read_bytes()
        assert len(data)==n and sha(data)==meta[name]
        fixed.tx(data)
        del data
    end=time.perf_counter()
    assert fixed.rx(1)==b"R"
    reg,pin=fixed.rx(256),fixed.rx(32)
    assert pin.hex()==meta["pin"]
    h=fixed.r.hash256
    assert h(fixed.verify.TAG+h(Path("model.akita").read_bytes())+h(fixed.layout)+reg)==pin
    (fixed.out/"registered.bin").write_bytes(reg)
    (fixed.out/"pin.txt").write_text(pin.hex()+"\n")
    (fixed.out/"reuse.json").write_bytes(ref.read_bytes())
    fixed.save("registration.json",dict(reused=True,residues=sizes["residues"],direct_bytes=sizes["direct"],
             key_s=before-start,checked_replay_s=end-before,complete_s=time.perf_counter()-start,**fixed.memory()))
    fixed.log("cached registration accepted",pin.hex())
    return pin
