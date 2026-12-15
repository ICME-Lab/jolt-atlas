"""Disjoint unvisited ranges. Read into a bounded buffer or retain complete slices."""
import concurrent.futures as cf
import hashlib,json,mmap,os,time
from pathlib import Path
from cache import mounted,root
import numpy as np
mounted()
clock=time.perf_counter
files=Path("ranges.txt").read_text().splitlines()
step=192<<20
def test(begin,threads,mb,kind):
    paths=[root/"gguf"/s.split()[0] for s in files[begin:begin+threads]]
    assert all(p.stat().st_size==step for p in paths)
    size=step*threads
    if kind=="shmem":buf=mmap.mmap(-1,size)
    elif kind=="numpy":buf=np.empty(size,dtype="u1")
    else:buf=bytearray(size)
    start=clock()
    def read(j):
        p=paths[j]
        base=j*step
        data=memoryview(buf)[base:base+step]
        with p.open("rb",buffering=0) as f:
            a=0
            while a<step:
                n=f.readinto(data[a:a+(mb<<20)])
                if not n:raise EOFError()
                a+=n
            end=clock()
            os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
        assert p.name.endswith(hashlib.sha256(data).hexdigest())
        return end
    with cf.ThreadPoolExecutor(threads) as pool:
        end=max(pool.map(read,range(threads)))
    t=end-start
    print(json.dumps(dict(first=begin,workers=threads,MiB=mb,storage=kind,bytes=size,seconds=t,
                          GB_s=size/1e9/t,checked_s=clock()-start)),flush=True)
for j,(n,mb,kind) in enumerate([(12,1,"shmem"),(12,1,"numpy"),(12,4,"shmem"),(12,192,"numpy"),
                                (12,192,"shmem"),(12,1,"allocated"),(16,1,"shmem"),(4,1,"shmem")]):
    test(620+16*j,n,mb,kind)
