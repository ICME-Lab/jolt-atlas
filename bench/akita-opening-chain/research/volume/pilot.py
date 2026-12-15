"""Concurrent diagnostic on the first twelve already-requested ranges."""
import concurrent.futures as cf
import json,time,os,hashlib
from pathlib import Path
from cache import mounted,root
mounted()
clock=time.perf_counter
catalog=Path("ranges.txt").read_text().splitlines()[:12]
assert len(catalog)==12
paths=[root/"gguf"/row.split()[0] for row in catalog]
step=192<<20
assert all(p.stat().st_size==step for p in paths)
def read(p,block):
    buf=memoryview(bytearray(block))
    pos=0
    with p.open('rb',buffering=0) as f:
        while pos<step:
            n=f.readinto(buf)
            if not n:raise EOFError()
            pos+=n
    assert pos==step
    return pos
typ=next(m.split(" - ")[1].split()[0] for m in Path("/proc/self/mountinfo").read_text().splitlines()
         if m.split()[4]=="/workspace")
print(json.dumps(dict(fs=typ,concurrent=True,subset="first12")),flush=True)
for i,(workers,mb) in enumerate([(1,4),(4,4),(12,4),(12,192),(12,1),(4,4),(1,4)]):
    start=clock()
    with cf.ThreadPoolExecutor(workers) as pool:
        size=sum(pool.map(lambda p:read(p,mb<<20),paths[:workers]))
    sec=clock()-start
    print(json.dumps(dict(i=i,workers=workers,MiB=mb,bytes=size,seconds=sec,GB_s=size/1e9/sec)),flush=True)
