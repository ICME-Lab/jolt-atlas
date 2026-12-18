"""Reconstruct every outer Q4Head38 draw. Compare the frozen reader and a logging copy."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
from collections import Counter, defaultdict

if not __debug__:
    raise RuntimeError("checks disabled")
root = Path("qwen3-4b-proof").resolve()
demo = root / "demo"
pin = hashlib.sha256((demo/"device.reg").read_bytes()).digest()
assert pin.hex()=="7d186eb754fc37d88da405c70c0f9340747ab92f0e16c21c861bc5348563b153"
P = 2**64-59
H = lambda s: hashlib.sha3_256(s).digest()
X = lambda s,n: hashlib.shake_256(s).digest(n)
word = lambda x: struct.pack("<Q",x)
un32 = lambda b: int.from_bytes(b,"little")
u32 = lambda x: struct.pack("<I",x)

def compile_audit(at):
    # Instrument only the two places where sampled values are returned.
    app = at/"reader"
    app.mkdir()
    (at/"qwen3-proof").symlink_to(root.parent/"qwen3-proof",target_is_directory=True)
    for file in ("Cargo.toml","Cargo.lock"):
        shutil.copy(root/file,app/file)
    shutil.copytree(root/"src",app/"src")
    (app/"src/bin/reader.rs").rename(app/"src/bin/audit38.rs")
    wire = app/"src/wire.rs"
    assert hashlib.sha256(wire.read_bytes()).hexdigest()=="98d99ccfe108fce229e54d7872e098d14a5744760bb7ecf9e3b2b4b7bad13755"
    s = wire.read_text()
    for tag,at in [("g","        Ok(out)\n    }\n    pub fn draw"),("s","        out\n    }\n    pub fn coin")]:
        assert s.count(at)==1
        s = s.replace(at,'''
        let mut event = Sha3_256::new();
        event.update(self.chain);
        for v in &out {
            for a in v.coeffs {
                event.update(a.to_canonical_u64().to_le_bytes());
            }
        }
        let digest: String = event.finalize().iter().map(|b|format!("{b:02x}")).collect();
        eprintln!("tape TAG {} {} {digest}",self.off,out.len());
'''.replace("TAG",tag)+at)
    wire.write_text(s)
    env = dict(os.environ,RAYON_NUM_THREADS="3")
    target = Path(env.get("CARGO_TARGET_DIR",root/"target")).resolve()
    env["CARGO_TARGET_DIR"]=str(target)
    subprocess.run([root/"demo.sh","build"],env=env,check=True)
    subprocess.run(["cargo","+1.99.1","build","--locked","--release","--manifest-path",
                    app/"Cargo.toml","--bin","audit38"],env=env,check=True)
    return target/"release/reader",target/"release/audit38",env

def bind(req):
    a,b = req["prompt"],req["response"]
    opts = req["policy"]
    policy = [0,0,0] if opts=="greedy" else [1,opts["sample"]["seed"],opts["sample"]["key"]]
    data = [len(a),len(b),req["limit"]]+policy+a+b
    assert len(data)<=1031
    return b"".join(map(u32,data)).ljust(4128,b"\0")

def seal(data):
    width = 8*((len(data)+8191)//8192)
    leaves = b"".join(H(b"Q4Leaf01"+data[j*width:(j+1)*width]) for j in range(1024))
    return H(b"Q4Lead01"+word(len(data))+leaves)

def sample(addr,offset,n):
    need = n*16
    size = need+offset
    while True:
        raw = X(addr,size)[offset:]
        items = [a for a in struct.iter_unpack("<Q",raw) if a[0]<P]
        if len(items)>=2*n:
            return b"".join(word(a[0]) for a in items[:2*n])
        size += 32

class Tape:
    def __init__(self,req,src,twin):
        dom = b"Q4Twin38" if twin else b"Q4Head38"
        assert src[:8]==b"Q4Head38"
        self.chain = H(dom+pin+bind(req))
        self.src = src
        self.off = 0
        self.digest = hashlib.sha256()
        self.events = []
        self.counts = defaultdict(Counter)
        self.addr = set()
        self.nonces = []
    def draw(self,label,n,fields=0,raw=0,work=0):
        start = self.off
        self.off += fields*16+raw+16*bool(work)
        msg = self.src[start:self.off]
        assert len(msg)==self.off-start
        c = self.counts[label]
        c["fields"]+=fields
        c["bytes"]+=len(msg)
        c["elements"]+=n
        if work:
            dom = {24:b"Q4Bits24",22:b"Q4Hist22"}[work]
            assert len(msg)==16 and un32(msg)<2**32-1
            addr = dom+self.chain+msg[:8]
            b = X(addr,40)
            assert un32(b[:8])%(1<<work)==0
            self.nonces.append(un32(msg))
            self.chain = b[8:]
            data = sample(addr,40,n)
            c["guard"]+=1
        else:
            c["steps"]+=1
            if not start:
                msg = seal(msg)
            addr = b"Q4Step01"+self.chain+word(n)+word(len(msg))+msg
            self.chain = X(addr,32)
            if n<=6:
                data = sample(addr,32,n)
            else:
                data = b""
                for j in range(0,n,8):
                    key = b"Q4Bulk01"+self.chain+word(1+j//8)
                    assert key not in self.addr
                    self.addr.add(key)
                    data += sample(key,0,min(n-j,8))
                    c["bulk"]+=1
        assert addr not in self.addr
        self.addr.add(addr)
        line = f"tape {'g' if work else 's'} {self.off} {n} {H(self.chain+data).hex()}"
        self.events.append(line)
        self.digest.update((line+"\n").encode())
    def reduce(self,label,m,d,extra=0):
        for j in range(m):
            self.draw(label,1,d+(extra if not j else 0))
    def weighted(self,label,depth,width):
        self.draw(label,1,1)
        for _ in range(depth-1):
            self.draw(label,1,2)
        self.draw(label,1,2*width)
    def product(self,label,bits,count=False):
        self.draw(label,6 if count else 1,64 if count else 2)
        for j in range(6,6+bits) if count else range(1,bits):
            self.weighted(label,j,1)
    def fraction(self,label,bits,prior):
        self.draw(label,1,2+prior)
        self.draw(label,1,4)
        for j in range(1,bits-1):
            self.draw(label,1)
            self.weighted(label,j,2)
        self.draw(label,1,2)
        self.weighted(label,bits-1,1)
    def run(self):
        d = self.draw
        lead = un32(self.src[8:12])
        assert 12<=lead<=64<<20
        d("lead",0,raw=lead)
        d("bits24",2,work=24)
        for _ in range(2):
            self.product("words30",30)
        for m in (16,20):
            self.product("count"+str(m),m,True)
        d("ranges",4)
        d("prefix",20)
        self.reduce("prefix",29,2,1)
        d("prefix",1,2)
        for n in (1536,1024,1):
            d("screen",n)
        d("screen",1,1)
        self.reduce("screen",22,2)
        d("screen",2,2)
        d("lookup",3328)
        d("lookup",1,3)
        d("lookup",0,1,256)
        d("hist22",1,work=22)
        d("column",1)
        self.reduce("column",18,2)
        for i,m in enumerate((28,28,28,27,25)):
            self.fraction("fraction"+str(m),m,256 if not i else 0)
        for _ in range(7):
            d("lookup_end",1)
        d("moments",10080)
        d("moments",1024)
        d("moments",1,3)
        self.reduce("moments",28,2)
        d("moments",2,2)
        self.reduce("matrix",9,3,1)
        self.reduce("matrix",10,2)
        d("matrix",1,1)
        self.reduce("matrix",21,2)
        d("matrix",1,4)
        d("rows",41)
        self.reduce("rows",17,3,1)
        d("rows",32,32)
        self.reduce("trace",30,2)
        d("high",10,1)
        d("binding",2)
        native = un32(self.src[self.off:self.off+4])
        assert self.off+4+native==len(self.src)
        counts = sum(self.counts.values(),Counter())
        assert len(self.addr)==counts["steps"]+counts["bulk"]+2
        return dict(length=len(self.src),lead=lead,native=native,external_bytes=self.off-lead,
                    requests=len(self.addr),tape_sha256=self.digest.hexdigest(),nonces=self.nonces,
                    last_event_sha3_256=self.events[-1].split()[-1]),counts
    def check(self,events):
        for a,b in zip(events,self.events,strict=True):
            assert a==b,(a,b)

def split(data,pair):
    if not pair:
        return [data]
    assert data[:8]==b"Q4Pair38"
    lead,m=struct.unpack_from("<II",data,8)
    assert lead==un32(data[24:28]) and 12<=lead<m<len(data)-16
    return [data[16:16+m],data[16:16+lead]+data[16+m:]]

def main():
    reports = {}
    shared = None
    with tempfile.TemporaryDirectory() as tmp:
        plain,logged,env = compile_audit(Path(tmp))
        for name in ["history","sum","space","sample","history-pair"]:
            pair=name.endswith("-pair")
            request=demo/(name.split("-")[0]+".json")
            proof=demo/(name+".proof")
            args=[demo/"device.reg",request,proof]
            mode="-pair" if pair else ""
            def call(exe,cmd):
                p=subprocess.run([exe,cmd+mode,*args],stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env,text=True)
                assert p.returncode==0,p.stderr[-400:]
                return p
            call(plain,"check")
            standard=call(plain,"report")
            audit=call(logged,"report")
            assert audit.stdout==standard.stdout and json.loads(audit.stdout)["generated"]
            events=[x for x in audit.stderr.splitlines() if x.startswith("tape ")]
            req=json.loads(request.read_bytes())
            lanes=[]
            for twin,src in enumerate(split(proof.read_bytes(),pair)):
                t=Tape(req,src,twin)
                info,stat=t.run()
                t.check(events[:len(t.events)])
                events=events[len(t.events):]
                lanes.append(info)
                o=dict(t.counts)
                o.pop("lead")
                if shared is None:
                    shared=o
                assert o==shared
            assert not events
            reports[name]=dict(file_bytes=proof.stat().st_size,statement_bytes=len(bind(req)),
                live=len(req["prompt"])+len(req["response"])-1,predictions=len(req["response"]),lanes=lanes)
    print(json.dumps(dict(pin=pin.hex(),source_sha256={p.relative_to(root).as_posix():
        hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/"src").rglob("*.rs"))},
        total_after_lead=sum(shared.values(),Counter()),after_lead=shared,reports=reports),indent=2))

if __name__=="__main__":
    main()
