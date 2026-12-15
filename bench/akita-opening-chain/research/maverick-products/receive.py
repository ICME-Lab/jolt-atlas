"""Receive one pinned public shard and authorize overwrites only behind its digest."""
from parts import get,LENGTH
import concurrent.futures as cf
import hashlib,mmap,sys

fd,i=map(int,sys.argv[1:3])
n=LENGTH[i]
step=192<<20
with mmap.mmap(fd,n) as buf, cf.ThreadPoolExecutor(10) as pool:
    jobs=[(a,pool.submit(get,i,a,memoryview(buf)[a:a+step])) for a in range(0,n,step)]
    h=hashlib.sha256()
    for a,f in jobs:
        f.result()
        b=min(a+step,n)
        h.update(memoryview(buf)[a:b])
        print(b,flush=True)
    print(h.hexdigest(),flush=True)
