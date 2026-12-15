"""Local control from an extracted worker. No device, mount or public downloads."""
import contextlib,hashlib,io,os,sys,tempfile
from pathlib import Path
sys.path.insert(0,os.getcwd())
import cache,receive,registration as reg

with tempfile.TemporaryDirectory() as d:
    cache.root=Path(d)
    cache.mounted=lambda:None
    cache.STEP=153
    cache.LENGTH[:]=[324,543,215,61,153]
    called=[]
    def get(i,a,target):
        called.append((i,a))
        target[:]=bytes([i])*len(target)
    cache.get=get
    Path("results").mkdir(exist_ok=True)
    def fill():
        with contextlib.redirect_stdout(io.StringIO()):cache.fill()
    fill()
    assert len(called)==len(list(cache.chunks()))
    files=cache.index()
    for p in files.values():assert p.name.endswith(hashlib.sha256(p.read_bytes()).hexdigest())
    files[1,153].unlink()
    (cache.root/'gguf/1-153-dummy.part').write_bytes(b'unfinished')
    called.clear()
    fill()
    fill()
    assert called==[(1,153)]
    print("11 ranges, 1 missing range fetched once, no fetch on complete volume")
    cache.get=lambda *_:sys.exit("unexpected fetch")
    # Work in a private copy of the worker files.
    for n in ["source.json","weights.sha256","pieces.csv","heights.bin","policy.txt","KL.bin","wsums.txt","model.akita"]:
        (cache.root/n).write_bytes(Path(n).read_bytes())
    os.chdir(d)
    Path("results").mkdir()
    def read():
        f,q,finish=receive.start()
        prev=[0]*5
        for _ in files:
            i,b=q.get(timeout=2)
            assert b>prev[i]
            f[i][prev[i]:b]=255
            prev[i]=b
        assert prev==cache.LENGTH
        with contextlib.redirect_stdout(io.StringIO()):return finish()
    expected=[reg.sha(bytes([i])*n) for i,n in enumerate(cache.LENGTH)]
    assert read()==expected
    files[2,0].write_bytes(bytes(153))
    assert read()!=expected
    print("in-memory overwrite after prefix hash passed, changed source detected by shard digest")
    reg.sizes={"residues":61,"direct":23}
    class Model:
        out=Path("results")
        P=D=1
        layout=b'test'
        class verify:TAG=b'test'
        class r:hash256=lambda b:hashlib.sha3_256(b).digest()
        memory=lambda:{}
        log=save=lambda *args:None
        tx=lambda data:received.append(data)
    h=Model.r.hash256
    pin=h(b'test'+h(Path("model.akita").read_bytes())+h(b'test')+bytes(256))
    msg=[bytes(61),bytes(23)]
    reg.save(reg.sha(bytes(16)),pin,*msg)
    ref=Path("results/reuse.json")
    def replay():
        Model.rx=io.BytesIO(b'K'+bytes(16)+b'R'+bytes(256)+pin).read
        return reg.replay(Model,ref)
    received=[]
    assert replay()==pin and received==msg
    Path("registration/residues.bin").write_bytes(b'x'*61)
    try:replay()
    except AssertionError:pass
    else:raise AssertionError("changed residue accepted")
    print("small replay transport passed, changed residue rejected")
