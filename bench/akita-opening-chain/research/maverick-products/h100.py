"""Register the exact Maverick linear source and compare conditional product claims."""
from pathlib import Path
import ctypes as ct,gc,hashlib,json,os,struct,subprocess,time
import numpy as np
import torch
from integer_model import Parameters
import boundary as verifier
from source import Store
import trace,transfer,registration
import dense as d
import fixed
from check import L,M,C,T,N
from dense import save,log,upload,elems,alloc,byte,ptr
from fixed import tx,rx,memory
clock=time.perf_counter
out=d.result
r=verifier.r

def independent_columns(samples,weights,rows):
    cols=weights.cpu().numpy()
    for i,(col,value) in enumerate(samples):
        assert col==int(column[i])
        assert tuple(sum(int(v)*h[j] for v,h in zip(cols[i],rows))%r.P for j in (0,1))==value
def independent_response(z,offsets,slab):
    x=slab.cpu().numpy().reshape(M*32,1024)
    shifts=np.frombuffer(offsets,dtype="u1").astype("i4").reshape(M*32,31)
    signs=np.where(shifts>=128,-1,1)
    k=(shifts&127)*8
    data=np.frombuffer(z,dtype="<i4").reshape(32768,1024)[3717]
    positions=[0,1,7,8,9,1016,1023]+list(range(11,1024,23))
    for a in positions:
        v=x[np.arange(M*32)[:,None],(a-k)%1024]
        assert np.sum(signs*np.where(a<k,-v.astype("i4"),v))==data[a]
    return len(positions)

def prove(weights,w,inputs,anchors,pin):
    start=clock()
    rows=r.eq(verifier.rowpoint())
    host=np.array([[*d.split(a),*d.split(b)] for a,b in rows],dtype=np.float64)
    d.call("MemcpyHtoD_v2",addr,ptr(host.ctypes.data),size)
    one,two=alloc(T*N),alloc(T*N//2)
    tmp,msg=alloc(L*3*2048),alloc(L*3)
    one[(M+C)*N:].copy_(inputs)
    z=torch.empty(1<<25,device="cuda",dtype=torch.int32)
    coefficients=torch.empty((M,1024),device="cuda",dtype=torch.int16)
    selected=torch.empty((M,32,1024),device="cuda",dtype=torch.int16)
    def generate(w,i):
        weights.polynomial(w,i)
        if weights.stage=="first":
            s,k=divmod(int(column[i]),1024)
            coefficients[i].copy_(w.view(1024,1024,1024)[s,:,k])
        else:
            selected[i].copy_(w.view(32,32768,1024)[:,3717,:])
    d.generate=generate
    weights.stage="first"
    record,parts,samples,terminal,events=d.trial(0,w,z,one,two,tmp,msg,layout,rows)
    assert weights.stage_bytes["first"]==weights.physical_bytes
    assert anchors==record["anchors"],("output disagreement",sum(a!=b for a,b in zip(anchors,record["anchors"])))
    log("all slot outputs agree")
    state,q=verifier.point(r.prepare(record))
    assert r.combine(0,record["model"])==terminal[M:M+C]
    assert T*N//4<=(M+C)*N
    direct=trace.collapse(one[(M+C)*N:],L*C,N,d.gpu_e(r.eq(q[:10])),d.gpu_e(r.eq(q[10:])))
    assert direct==terminal[M+C:]
    local=b"".join(r.little([a]+direct[i*C:(i+1)*C]) for i,a in enumerate(anchors))
    stmt=verifier.to_statement(state,q,record["model"])
    marker=clock()
    tx(b"O",stmt,parts)
    log("submitted real opening",round(marker-start,3))
    scans=[]
    weights.stage="second"
    while True:
        cmd=rx(1)
        if cmd==b"P":break
        assert cmd==b"Z"
        s=clock()
        offsets=rx(M*32*31)
        c=upload(offsets).view(M,-1)
        z.zero_()
        for i in range(M):
            generate(w,i)
            d.response(w,c[i],z)
        lo,hi=map(int,torch.aminmax(z))
        device=clock()
        raw=byte(z)
        tx(raw)
        scans.append(dict(device_s=device-s,reply_s=clock()-s,minimum=lo,maximum=hi,
                          shifts=hashlib.sha3_256(offsets).hexdigest()))
        log("real response",len(scans),lo,hi,round(clock()-s,3))
    n=struct.unpack("<Q",rx(8))[0]
    assert 0<n<1<<20 and len(scans)>=1
    proof=rx(n)
    end=clock()
    tx(b"Q")
    assert weights.stage_bytes["second"]==len(scans)*weights.physical_bytes
    assert -76695844<=lo<0<hi<=57521883
    log("proof received",n,round(end-start,3))
    save("rounds.json",record)
    (out/"proof.bin").write_bytes(proof)
    (out/"boundaries.bin").write_bytes(local)
    independent_columns(samples,coefficients,rows)
    signed=independent_response(raw,offsets,selected)
    audit=verifier.audit(out)
    save("audit.json",audit)
    save("opening.json",dict(elapsed_s=end-start,preparation_s=marker-start,proof_s=end-marker,
          events=events,scans=scans,proof_bytes=n,checked_columns=M,checked_response=signed,
          proof_sha256=hashlib.sha256(proof).hexdigest(),compressed_by_pass=weights.stage_bytes,
          anchors=len(anchors),terminal=len(direct),**memory()))
    return stmt,proof,end

if __name__=="__main__":
    assert os.geteuid()!=0 and torch.cuda.device_count()==1 and __debug__
    for line in Path("inputs.sha256").read_text().splitlines():
        sha,name=line.split()
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha
    cg=fixed.cg
    quota,period=(cg/"cpu.max").read_text().split()
    threads=20 if quota=="max" else max(1,min(24,int(quota)//int(period)))
    os.environ.update(RAYON_NUM_THREADS=str(threads),RUST_MIN_STACK=str(64<<20),MALLOC_ARENA_MAX="4")
    limit=(cg/"memory.max").read_text().strip()
    assert limit=="max" or int(limit)>=247_000_000_000,("host limit",limit)
    torch.set_num_threads(2)
    torch.cuda.init()
    assert torch.cuda.current_stream().cuda_stream==0
    fixed.peak=fixed.start_monitor()
    d.lib=ct.CDLL("libcuda.so.1")
    d.mod,d.kernels=d.module(Path("model.ptx").read_bytes())
    addr,size=ptr(),ct.c_size_t()
    d.call("ModuleGetGlobal_v2",ct.byref(addr),ct.byref(size),d.mod,b"rows")
    assert size.value==32768
    fixed.layout=layout=Path("heights.bin").read_bytes()
    save("machine.json",dict(gpu=torch.cuda.get_device_name(),memory=torch.cuda.get_device_properties(0).total_memory,
          torch=torch.__version__,cuda=torch.version.cuda,threads=threads,cpu=[quota,period],ram=limit))
    log("start compressed preparation",threads,limit)
    store=Store(Parameters.read("policy.txt"))
    if Path("reuse.json").exists():
        import restore
        prep=restore.prepare(store)
    else:prep=store.prepare()
    save("source-audit.json",dict(**prep,**memory()))
    save("copies.json",dict(pairs=transfer.compare(store)))
    save("traffic.json",store.reader.summary())
    log("paired transfer comparisons passed")
    torch.cuda.reset_peak_memory_stats()
    w=torch.empty(1<<30,device="cuda",dtype=torch.int16)
    column=(d.hashword(np.arange(M,dtype=np.uint32)+1023)%N).astype(np.int64)
    store.stage="register"
    d.generate=store.polynomial
    with subprocess.Popen(["./opening","prove"],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        fixed.proc=proc
        try:
            ref=Path("reuse.json")
            if ref.exists():
                pin=registration.replay(fixed,ref)
                assert "register" not in store.stage_bytes
            else:
                pin=fixed.register(w)
                assert store.stage_bytes["register"]==store.physical_bytes
            save("traffic.json",store.reader.summary())
            verifier.bind(pin)
            del w
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            start=clock()
            store.stage="inference"
            v,anchor=trace.capture(store)
            save("capture.json",memory())
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            w=torch.empty(1<<30,device="cuda",dtype=torch.int16)
            stmt,proof,end=prove(store,w,v,anchor,pin)
            assert proc.wait(timeout=60)==0
        except BaseException:
            if proc.poll() is None:proc.terminate()
            raise
    save("traffic.json",store.reader.summary())
    store.reader.pool.shutdown()
    d.generate=None
    del store,w,v
    gc.collect()
    torch.cuda.empty_cache()
    verifier.check(Path("opening"),Path("."),pin,stmt,proof)
    save("completed.json",dict(online_s=end-start,worker_s=clock()-d.start,**memory()))
    log("all real-data controls passed",round(end-start,3))
