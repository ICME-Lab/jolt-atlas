"""I0238. One writable worker per attached volume. Only fill() uses the Internet."""
import concurrent.futures as cf
import hashlib,json,os,re,time
from pathlib import Path
from parts import LENGTH,get

root=Path("/workspace/akita-maverick-v1")
STEP=192<<20
clock=time.perf_counter

def mounted():
    mounts=Path("/proc/self/mountinfo").read_text().splitlines()
    assert any(m.split()[4]=="/workspace" for m in mounts)
    assert root.resolve()==root and root.is_dir()

def put(path,data):
    tmp=path.with_suffix(".part")
    assert not tmp.is_symlink()
    with tmp.open("wb",buffering=0) as f:
        assert f.write(data)==len(data)
        os.fsync(f.fileno())
    tmp.replace(path)

def chunks():
    for a in range(0,max(LENGTH),STEP):
        for i,n in enumerate(LENGTH):
            if a<n:yield i,a,min(STEP,n-a)

def index():
    seen={}
    for p in (root/"gguf").iterdir():
        if p.name.endswith(".part"):continue
        m=re.fullmatch(r"(\d+)-(\d+)-([0-9a-f]{64})",p.name)
        assert m and not p.is_symlink()
        i,a=map(int,m.groups()[:2])
        assert (i,a) not in seen and 0<=a<LENGTH[i] and a%STEP==0
        assert p.stat().st_size==min(STEP,LENGTH[i]-a)
        seen[i,a]=p
    return seen

def fill():
    begin=clock()
    dest=root/"gguf"
    dest.mkdir(exist_ok=True)
    assert not dest.is_symlink()
    meta=root/"layout"
    meta.mkdir(exist_ok=True)
    assert not meta.is_symlink()
    for n in ["source.json","weights.sha256","pieces.csv","heights.bin","policy.txt","KL.bin","wsums.txt"]:
        p=meta/n
        data=Path(n).read_bytes()
        if p.exists():assert not p.is_symlink() and p.read_bytes()==data
        else:put(p,data)
    prior=index()
    jobs=[x for x in chunks() if x[:2] not in prior]
    old=sum(LENGTH)-sum(x[2] for x in jobs)
    print("resume",len(prior),old,"remaining",len(jobs),flush=True)
    def store(x):
        i,a,n=x
        data=memoryview(bytearray(n))
        get(i,a,data)
        digest=hashlib.sha256(data).hexdigest()
        t=clock()
        put(dest/f"{i}-{a}-{digest}",data)
        return n,clock()-t
    size=0
    errors=[]
    writes=[]
    with cf.ThreadPoolExecutor(50) as pool:
        for j,f in enumerate(cf.as_completed([pool.submit(store,x) for x in jobs]),1):
            try:
                n,seconds=f.result()
                size+=n
                writes.append(seconds)
            except Exception as e:
                errors.append(type(e).__name__)
                if len(errors)<=3:print("range error",type(e).__name__,str(e)[:100],flush=True)
            if j%40==0 or j==len(jobs):
                print("ranges",j,"stored",size,"seconds",round(clock()-begin,3),"errors",len(errors),flush=True)
    sec=clock()-begin
    files=index()
    row=dict(before_B=old,written_B=size,stored_B=old+size,seconds=sec,workers=50,
             blocks=len(files),errors=len(errors),range_B=STEP,layout_B=sum(p.stat().st_size for p in meta.iterdir()),
             serial_write_time_sum_s=sum(writes))
    Path("results/fill.json").write_text(json.dumps(row,indent=2)+"\n")
    assert not errors and len(files)==len(list(chunks())) and row["stored_B"]==sum(LENGTH)
    catalog="".join(f"{files[i,a].name} {n}\n" for i,a,n in chunks()).encode()
    put(root/"ranges.txt",catalog)
    Path("results/ranges.txt").write_bytes(catalog)
    print("complete",row,flush=True)

if __name__=="__main__":
    assert __debug__ and os.geteuid()!=0
    mounted()
    Path("results").mkdir(exist_ok=True)
    for line in Path("inputs.sha256").read_text().splitlines():
        h,n=line.split()
        assert hashlib.sha256(Path(n).read_bytes()).hexdigest()==h
    fill()
