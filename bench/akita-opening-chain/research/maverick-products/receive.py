"""Read only from the attached volume. Release each extent after ordered SHA-256."""
import concurrent.futures as cf
import hashlib,json,mmap,os,queue,time
from pathlib import Path
import numpy as np
import cache
from parts import LENGTH

clock=time.perf_counter

def start():
    cache.mounted()
    init=clock()
    meta=cache.root/"layout"
    for n in ["source.json","weights.sha256","pieces.csv","heights.bin","policy.txt","KL.bin","wsums.txt"]:
        assert (meta/n).read_bytes()==Path(n).read_bytes()
    files=cache.index()
    chunks=list(cache.chunks())
    assert len(files)==len(chunks)
    text="".join(f"{files[i,a].name} {n}\n" for i,a,n in chunks)
    assert text==(cache.root/"ranges.txt").read_text()==Path("ranges.txt").read_text()
    data=[np.frombuffer(mmap.mmap(-1,n),dtype="u1") for n in LENGTH]
    events=queue.Queue()
    threads=12
    io=cf.ThreadPoolExecutor(threads)
    sha=cf.ThreadPoolExecutor(len(data))
    def read(i,a,n):
        view=memoryview(data[i])[a:a+n]
        with files[i,a].open("rb",buffering=0) as f:
            while view:
                count=f.readinto(view[:4<<20])
                if not count:raise EOFError((i,a,n))
                view=view[count:]
            end=clock()
            if hasattr(os,"posix_fadvise"):
                try:os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
                except OSError:pass
        return end
    tick=clock()
    reads={(i,a):io.submit(read,i,a,n) for i,a,n in chunks}
    def digest(i):
        try:
            h=hashlib.sha256()
            for j,a,n in chunks:
                if i!=j:continue
                reads[i,a].result()
                h.update(data[i][a:a+n])
                events.put((i,a+n))
            return h.hexdigest(),clock()
        except BaseException as e:
            events.put(e)
            raise
    hashes=[sha.submit(digest,i) for i in range(len(data))]
    def finish():
        end=max(f.result() for f in reads.values())
        completed=[f.result() for f in hashes]
        io.shutdown()
        sha.shutdown()
        metrics=dict(bytes=sum(LENGTH),range_B=cache.STEP,read_block_B=4<<20,shared=True,workers=threads,blocks=len(reads),
                     index_s=tick-init,read_s=end-tick,GB_s=sum(LENGTH)/(end-tick)/1e9,
                     hash_s=max(t for h,t in completed)-tick,
                     shard_s=[max(f.result() for (j,a),f in reads.items() if j==i)-tick
                              for i in range(len(data))])
        Path("results/volume.json").write_text(json.dumps(metrics,indent=2)+"\n")
        print("network volume",metrics,flush=True)
        return [h for h,t in completed]
    return data,events,finish
