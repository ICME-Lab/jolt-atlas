"""I0233. Generate a fixed commitment, open it twice and verify in another process."""
import ctypes as ct,hashlib,json,os,resource,struct,subprocess,threading,time
from pathlib import Path
import numpy as np
import torch
import dense as d
import check as r
import verify
from dense import launch,log,save,byte,upload,alloc,ptr
from check import M,L,T,N
P=32768
D=1024
PRIMES=[(1073692673,295993548,898357112,1072644145),(1073668097,409813024,823179741,1072619593)]
clock=time.perf_counter
out=Path("results")
cg=Path("/sys/fs/cgroup")
def start_monitor():
    peak=[0,0]
    def sample():
        while True:
            peak[0]=max(peak[0],int((cg/"memory.current").read_text()))
            inst=[int(l.split()[1]) for l in (cg/"memory.stat").read_text().splitlines() if l.startswith("anon ")]
            peak[1]=max(peak[1],inst[0])
            time.sleep(0.05)
    threading.Thread(target=sample,daemon=True).start()
    return peak
def roots(m,r):
    rows=np.zeros((1024,2),dtype="<u4")
    x=1
    for i in range(1024):
        rows[int(f"{i:010b}"[::-1],2)]=[x,(x<<32)//m]
        x=x*r%m
    assert x==m-1
    return torch.from_numpy(rows.view("<i4")).cuda()
def rx(n):
    b=proc.stdout.read(n)
    if len(b)!=n:raise RuntimeError(("prover stream",n,len(b),proc.poll()))
    return b
def tx(*buffers):
    for b in buffers:
        assert proc.stdin.write(b)==len(b)
    proc.stdin.flush()
def memory():
    return dict(allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),
                python_rss=1024*resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                cgroup=peak[0],anonymous=peak[1])
def register(w):
    assert rx(1)==b"K"
    start=clock()
    key=upload(rx(2*P*D*8),"<i8")
    tw=[(roots(m,r0),roots(m,u)) for m,r0,u,scale in PRIMES]
    def ints(*dims):
        return torch.empty(dims,dtype=torch.int32,device="cuda")
    a=ints(2,6,P,D,2)
    x=ints(32,P,D)
    buf=ints(32,6,256,D)
    result=ints(2,M,32,6,D)
    for j,(m,_,_,_) in enumerate(PRIMES):
        launch("key_transform",6*P,1,key,tw[j][0],a[j],m)
    torch.cuda.synchronize()
    begin=clock()
    log("keys ready",round(begin-start,3))
    for i in range(M):
        d.generate(w,i)
        for j,(m,_,_,scale) in enumerate(PRIMES):
            launch("weight_transform",32*P,1,w,tw[j][0],x,m)
            launch("dot_tiles",8192,1,x,a[j],buf,m)
            launch("finish_image",32*6,1,buf,tw[j][1],result[j,i],m,scale)
        if (i+1)%64==0:
            torch.cuda.synchronize()
            log("registered transforms",i+1,round(clock()-begin,3))
    torch.cuda.synchronize()
    end=clock()
    tx(memoryview(result.cpu().numpy()).cast("B"))
    done=clock()
    assert rx(1)==b"R"
    reg=rx(256)
    pin=rx(32)
    assert pin==r.hash256(verify.TAG+r.hash256(Path("model.akita").read_bytes())+r.hash256(layout)+reg)
    (out/"registered.bin").write_bytes(reg)
    (out/"pin.txt").write_text(pin.hex()+"\n")
    save("registration.json",dict(key_s=begin-start,transforms_s=end-begin,return_s=done-end,
             complete_s=clock()-start,key_bytes=key.nbytes,residues=result.nbytes,images=M*32*2*D*8,**memory()))
    log("registration accepted",pin.hex())
    return pin

def prove(t,w,z,one,two,tmp,msg):
    start=clock()
    rows=r.eq(verify.rowpoint(t))
    host=np.array([[*d.split(a),*d.split(b)] for a,b in rows],dtype=np.float64)
    d.call("MemcpyHtoD_v2",addr,ptr(host.ctypes.data),size)
    record,partials,samples,times=d.trial(t,w,z,one,two,tmp,msg,layout,rows)
    stmt=verify.statement(record)
    dense_end=clock()
    tx(b"O",stmt,partials)
    log("submitted",t,round(clock()-start,3))
    elapsed=[]
    while True:
        cmd=rx(1)
        if cmd==b"P":break
        assert cmd==b"Z"
        before=clock()
        offsets=rx(M*32*31)
        shifts=upload(offsets).view(M,-1)
        z.zero_()
        for i in range(M):
            d.generate(w,i)
            d.response(w,shifts[i],z)
        lo,hi=map(int,torch.aminmax(z))
        gpu_done=clock()
        raw=byte(z)
        tx(raw)
        elapsed.append([gpu_done-before,clock()-before,lo,hi,hashlib.sha3_256(offsets).hexdigest()])
        log("returned response",t,len(elapsed),lo,hi)
    n=struct.unpack("<Q",rx(8))[0]
    assert 0<n<1<<20 and elapsed
    proof=rx(n)
    end=clock()
    assert -76695844<=lo<0<hi<=57521883
    assert d.check_rows(samples,layout,rows)==M
    assert d.check_response(raw,offsets,layout)==49
    assert r.audit(record)==(24,96)
    save(f"rounds{t}.json",record)
    (out/f"proof{t}.bin").write_bytes(proof)
    save(f"timings{t}.json",dict(online_s=end-start,client_and_dense_s=dense_end-start,
        opening_s=end-dense_end,intervals=times,partial_bytes=len(partials),response_passes=elapsed,
        proof_bytes=n,proof_sha256=hashlib.sha256(proof).hexdigest(),**memory()))
    log("opening complete",t,n,round(end-start,3))

if __name__=="__main__":
    assert os.geteuid()!=0 and torch.cuda.device_count()==1
    for s in Path("inputs.sha256").read_text().splitlines():
        sha,name=s.split()
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha
    quota,period=(cg/"cpu.max").read_text().split()
    threads=20 if quota=="max" else max(1,min(24,int(quota)//int(period)))
    os.environ.update(RAYON_NUM_THREADS=str(threads),RUST_MIN_STACK=str(64<<20),MALLOC_ARENA_MAX="4")
    torch.set_num_threads(2)
    torch.cuda.init()
    assert torch.cuda.current_stream().cuda_stream==0
    peak=start_monitor()
    d.lib=ct.CDLL("libcuda.so.1")
    d.mod,d.kernels=d.module(Path("model.ptx").read_bytes())
    addr,size=ptr(),ct.c_size_t()
    d.call("ModuleGetGlobal_v2",ct.byref(addr),ct.byref(size),d.mod,b"rows")
    assert size.value==D*32
    layout=Path("heights.bin").read_bytes()
    d.heights=upload(layout,"<i2")
    w=torch.empty(1<<30,device="cuda",dtype=torch.int16)
    save("machine.json",dict(gpu=torch.cuda.get_device_name(),memory=torch.cuda.get_device_properties(0).total_memory,
        torch=torch.__version__,cuda=torch.version.cuda,threads=threads,cpu=[quota,period],
        ram=(cg/"memory.max").read_text().strip()))
    log("start fixed model",threads)
    with subprocess.Popen(["./opening","prove"],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        try:
            pin=register(w)
            verify.bind(pin)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            z=torch.empty(1<<25,device="cuda",dtype=torch.int32)
            one,two=alloc(T*N),alloc(T*N//2)
            tmp,msg=alloc(L*3*2048),alloc(L*3)
            begin=clock()
            prove(0,w,z,one,two,tmp,msg)
            if clock()-d.start+1.25*(clock()-begin)<850:
                prove(1,w,z,one,two,tmp,msg)
            tx(b"Q")
            assert proc.wait(timeout=60)==0
        except BaseException:
            if proc.poll() is None:proc.terminate()
            raise
    del one,two,w,z,tmp,msg
    torch.cuda.empty_cache()
    verify.run(Path("opening"),out,Path("."),pin)
    save("completed.json",dict(elapsed_s=clock()-d.start,**memory()))
    log("all public replays passed")
