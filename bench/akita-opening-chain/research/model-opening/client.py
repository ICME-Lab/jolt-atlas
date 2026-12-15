"""A public single-slot packet. The verifier has no peer records or model coefficients."""
from pathlib import Path
import csv,json,shutil,struct,subprocess,sys,tempfile
from verify import bind,rowpoint,r,statement

if not __debug__:raise RuntimeError("checks require Python assertions")
def pack(record,proof,s):
    local=[record["anchors"][s]]+[x for msg in record["rounds"] for x in msg[s]]
    peers=b"".join(x for row in r.prepare(record) for j,x in enumerate(row) if j!=s)
    return r.little(local)+peers+r.little(record["model"])+proof

def parse(raw,t,s,expected):
    assert 0<=s<r.L and len(expected)==16
    assert 22400<len(raw)<=22400+2**20 and raw[:16]==expected
    def field(buf):
        xs=list(struct.iter_unpack("<QQ",buf))
        assert all(max(x)<r.P for x in xs)
        return xs
    cells=field(raw[:976])
    rounds=[cells[1+3*j:4+3*j] for j in range(20)]
    pos=976
    digests=[]
    q=[]
    state=r.domain(t)
    for k,v in enumerate([[cells[0]],*rounds]):
        ds=[raw[j:j+32] for j in range(pos,pos+23*32,32)]
        pos+=23*32
        ds.insert(s,r.digest(s,v))
        digests.append(ds)
        state=r.bind(state,ds)
        if k:q.append(r.draw(state))
    values=field(raw[pos:pos+16*r.M])
    pos+=16*r.M
    assert pos==22400 and r.accepts(t,s,cells[0],rounds,digests,values)
    point=q[:3]+q[8:15]+rowpoint(t)+q[3:8]+q[15:]
    return r.hash256(r.domain(t)+state)+r.little(point)+r.little(values),raw[pos:]

def audit(pub,root):
    pin=bytes.fromhex((pub/"pin.txt").read_text())
    bind(pin)
    records=sorted(pub.glob("rounds*.json"))
    assert records
    with (root/"clients.csv").open("w",newline="") as f:
        out=csv.writer(f,lineterminator="\n")
        out.writerow("trial slot anchor_hex packet_bytes sha3_256 proof_bytes local_rejections".split())
        for t,path in enumerate(records):
            record=json.loads(path.read_text())
            assert record["trial"]==t
            common=statement(record)
            proof=(pub/f"proof{t}.bin").read_bytes()
            for s,v in enumerate(record["anchors"]):
                expected=r.little([v])
                raw=pack(record,proof,s)
                assert parse(raw,t,s,expected)==(common,proof)
                def reject(who,b):
                    try:parse(b,t,who,expected)
                    except AssertionError:return
                    raise ValueError(("accepted mutation",who))
                reject((s+1)%24,raw)
                for at in [0,16,976,16432,22384]:
                    b=bytearray(raw)
                    b[at]^=1
                    reject(s,bytes(b))
                out.writerow([t,s,expected.hex(),len(raw),r.hash256(raw).hex(),len(proof),6])
                if t==0 and s==23:(root/"client.bin").write_bytes(raw)
    print("separate packets",24*len(records),"rejected",144*len(records),"packet",len(raw))

def verify(exe,ref,reg,pin,t,s,expected,path):
    bind(pin)
    stmt,proof=parse(path.read_bytes(),t,s,expected)
    with tempfile.TemporaryDirectory() as d:
        base=Path(d)
        (base/"results").mkdir()
        shutil.copyfile(reg,base/"results"/"registered.bin")
        shutil.copyfile(ref/"model.akita",base/"model.akita")
        h=[]
        for row in csv.DictReader((ref/"pieces.csv").open()):
            assert int(row["first_slab"])==len(h)
            h+=[int(row["rows"])]*int(row["slabs"])
        assert len(h)==381270 and sum(h)*1024==399676866560
        (base/"heights.bin").write_bytes(struct.pack("<381952H",*(h+[0]*682)))
        subprocess.run([str(exe.resolve()),"check",pin.hex()],cwd=base,
                       input=b"O"+stmt+struct.pack("<Q",len(proof))+proof+b"Q",check=True)
    print("verified slot",s,"trial",t)

if __name__=="__main__":
    if sys.argv[1]=="pack":
        audit(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        exe,ref,reg,pin,t,s,expected,path=sys.argv[1:]
        verify(Path(exe),Path(ref),Path(reg),bytes.fromhex(pin),int(t),int(s),bytes.fromhex(expected),Path(path))
