"""Check a projected-product statement with trusted trace reads and a registered W13 model."""
from pathlib import Path
import csv,hashlib,json,shutil,struct,subprocess,sys,tempfile
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"single-root"))
import check as r
if not __debug__:raise RuntimeError("checks require Python assertions")
TAG=b"I0234/GGUF/v1/8eb2316c2e8b1566df6e50d11052113ba232f777aa0dd1b6c59969b0a9ffc392"
REQUESTS=bytes.fromhex("de6c61f1258eedd3fc390a3ba3a49d8d6e39c11d2aa7384ab989b748cf395802")
def bind(pin):
    assert len(pin)==32
    r.domain=lambda t:TAG+pin+REQUESTS+struct.pack("<I",t)
def rowpoint():
    return r.elements(r.domain(0)+b"row",10)
def point(ds):
    state=r.domain(0)
    q=[]
    for k,h in enumerate(ds):
        state=r.bind(state,h)
        if k:q.append(r.draw(state))
    assert len(q)==20
    return state,q
def to_statement(state,q,model):
    p=q[:3]+q[8:15]+rowpoint()+q[3:8]+q[15:]
    assert len(p)==30 and len(model)==373
    return r.hash256(r.domain(0)+state)+r.little(p)+r.little(model)
def packet(record,s,proof):
    local=[record["anchors"][s]]+[v for m in record["rounds"] for v in m[s]]
    peer=b"".join(h for ds in r.prepare(record) for j,h in enumerate(ds) if j!=s)
    return r.little(local)+peer+r.little(record["model"])+proof
def fields(raw):
    v=list(struct.iter_unpack("<QQ",raw))
    assert all(max(x)<r.P for x in v)
    return v
def parse(s,raw,expected):
    assert 0<=s<24 and 22400<len(raw)<=22400+2**20 and len(expected)==53*16
    values=fields(raw[16432:22400])
    anchor,*reads=fields(expected)
    cells=fields(raw[:976])
    assert cells[0]==anchor
    state=r.domain(0)
    v=anchor
    q=[]
    for k in range(21):
        item=cells[:1] if k==0 else cells[3*k-2:3*k+1]
        base=976+736*k
        ds=[raw[i:i+32] for i in range(base,base+736,32)]
        ds.insert(s,r.digest(s,item))
        state=r.bind(state,ds)
        if k:
            assert r.add(item[0],item[1])==v
            q.append(r.draw(state))
            v=r.evaluate(item,q[-1])
    assert v==r.dot(r.combine(0,values),reads)
    return to_statement(state,q,values),raw[22400:]

def audit(pub):
    record=json.loads((pub/"rounds.json").read_text())
    proof=(pub/"proof.bin").read_bytes()
    expected=(pub/"boundaries.bin").read_bytes()
    state,q=point(r.prepare(record))
    common=to_statement(state,q,record["model"])
    assert len(expected)==24*848
    hashes=[]
    for s in range(24):
        raw=packet(record,s,proof)
        e=expected[s*848:(s+1)*848]
        assert parse(s,raw,e)==(common,proof)
        def changed(who=s,b=raw,u=e):
            try:parse(who,b,u)
            except AssertionError:return
            raise ValueError(("accepted changed boundary",s,who))
        changed((s+1)%24)
        for at in (0,16,976,16432,22384):
            b=bytearray(raw)
            b[at]^=1
            changed(b=bytes(b))
        for at in (0,16,832):
            b=bytearray(e)
            b[at]^=1
            changed(u=bytes(b))
        hashes.append(r.hash256(raw).hex())
    return dict(slots=24,negative=216,packet_bytes=len(raw),external_bytes=len(e),digests=hashes)
def check(exe,root,pin,stmt,proof):
    subprocess.run([str(exe.resolve()),"check",pin.hex()],cwd=root,
                   input=b"O"+stmt+struct.pack("<Q",len(proof))+proof+b"Q",check=True)
if __name__=="__main__":
    if sys.argv[1]=="audit":
        pub=Path(sys.argv[2])
        bind(bytes.fromhex(sys.argv[3]))
        result=audit(pub)
        assert result==json.loads((pub/"audit.json").read_text())
        sample=Path(sys.argv[4])
        sample.mkdir(exist_ok=True)
        s=23
        (sample/"packet.bin").write_bytes(packet(json.loads((pub/"rounds.json").read_text()),s,(pub/"proof.bin").read_bytes()))
        (sample/"expected.bin").write_bytes((pub/"boundaries.bin").read_bytes()[-848:])
        print("slots",result["slots"],"negative",result["negative"],"bytes",result["packet_bytes"])
    else:
        exe,ref,reg,pin,s,packet_path,expected=sys.argv[1:]
        pin=bytes.fromhex(pin)
        bind(pin)
        stmt,proof=parse(int(s),Path(packet_path).read_bytes(),Path(expected).read_bytes())
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            (root/"results").mkdir()
            shutil.copyfile(reg,root/"results/registered.bin")
            shutil.copyfile(Path(ref)/"model.akita",root/"model.akita")
            h=[]
            for row in csv.DictReader((Path(ref)/"pieces.csv").open()):
                assert len(h)==int(row["first_slab"])
                h+=[int(row["rows"])]*int(row["slabs"])
            assert len(h)==381270 and sum(h)*1024==399676866560
            (root/"heights.bin").write_bytes(struct.pack("<381952H",*(h+[0]*682)))
            check(Path(exe),root,pin,stmt,proof)
        print("accepted conditional product statement for slot",s)
