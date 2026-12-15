"""I0232. Reproducible synthetic arithmetic. No model weights or private workloads."""
import csv,ctypes as ct,hashlib,json,math,os,resource,time
from pathlib import Path
import numpy as np
import torch
import check as ref
from check import M,N,C,L,T,P
D=1024
start=time.perf_counter()
result=Path("results")
result.mkdir(exist_ok=True)
def log(*args):
    print(round(time.perf_counter()-start,3),*args,flush=True)
def save(name,data):
    (result/name).write_text(json.dumps(data,separators=(",",":"))+"\n")
def digest(b):
    return hashlib.sha3_256(b).hexdigest()
def byte(v):
    return v.cpu().numpy().tobytes()
def elems(v):
    return list(__import__("struct").iter_unpack("<QQ",byte(v)))
def words(b):
    return list(__import__("struct").iter_unpack("<QQ",b))
def upload(data,dtype="u1"):
    return torch.from_numpy(np.frombuffer(data,dtype=dtype).copy()).cuda()
def gpu_e(v):
    return upload(ref.little(v),"<i8").view(-1,2)
def alloc(n):
    return torch.empty((n,2),device="cuda",dtype=torch.int64)
ptr=ct.c_void_p
def call(name,*args):
    rc=getattr(lib,"cu"+name)(*args)
    if rc:
        msg=ct.c_char_p()
        lib.cuGetErrorString(rc,ct.byref(msg))
        raise RuntimeError((name,rc,msg.value))
def module(ptx):
    mod=ptr()
    call("ModuleLoadData",ct.byref(mod),ct.c_char_p(ptx))
    functions={}
    for name in "generate project response mix local_inputs fold report0 report1 report2".split():
        f=ptr()
        call("ModuleGetFunction",ct.byref(f),mod,name.encode())
        functions[name]=f
    return mod,functions
def launch(name,blocks,groups,*args):
    def arg(x):
        if isinstance(x,torch.Tensor):
            assert x.is_cuda and x.is_contiguous()
            return ptr(x.data_ptr())
        if x is None:return ptr()
        if isinstance(x,tuple):return (ct.c_uint64*2)(*x)
        return ct.c_int(x)
    params=list(map(arg,args))
    pointers=(ptr*len(params))(*map(ct.addressof,params))
    call("LaunchKernel",kernels[name],blocks,groups,1,256,1,1,0,None,pointers,None)
def step(a,b,count,r):
    launch("fold",(count+255)//256,1,a,b,count,r)
    return b,a
def generate(w,id):
    launch("generate",1<<22,1,w,heights,id)
def read(w,y):
    launch("project",N//256,1,w,y)
def response(w,c,z):
    launch("response",32768,1,w,c,z)
def split(x):
    x=x if x<=P//2 else x-P
    h=(x+(1<<31))//(1<<32)
    l=x-h*(1<<32)
    assert -(1<<31)<=l<(1<<31) and abs(h)<=1<<31
    return l,h
def hashword(v):
    x=np.asarray(v,dtype=np.uint32)
    x=(x^(x>>16))*np.uint32(0x7feb352d)
    x=(x^(x>>15))*np.uint32(0x846ca68b)
    return x^(x>>16)

def check_response(z,offsets,layout):
    # Rebuild selected signed sums from the actual source address, without the CUDA windows.
    shifts=np.frombuffer(offsets,dtype=np.uint8).reshape(M,32,31)
    sign=np.where(shifts<128,1,-1).astype(np.int64)
    pos=(shifts.astype(np.int32)&127)*8
    base=np.arange(32,dtype=np.uint32)[None,:,None]*(1<<25)
    salt=hashword(np.arange(M,dtype=np.uint32))[:,None,None]^np.uint32(0x230aa55a)
    rows=np.frombuffer(layout,dtype="<i2").reshape(M,32,32)
    data=np.frombuffer(z,dtype="<i4")
    tests=[0,1,7,8,1016,1023,1024,1024*1024-1,(1<<25)-1]
    tests+=list(map(int,hashword(np.arange(40,dtype=np.uint32)+5075)%(1<<25)))
    for i in tests:
        j,k=divmod(i,1024)
        idx=base+np.uint32(1024*j)+((k-pos)&1023).astype(np.uint32)
        x=(hashword(idx^salt)%8191).astype(np.int64)-4095
        x*=((j%1024)<rows[:,:,j//1024])[:,:,None]
        assert int((np.where(k<pos,-x,x)*sign).sum())==int(data[i]),i
    return len(tests)
def check_rows(samples,layout,rows):
    h=np.frombuffer(layout,dtype="<i2").reshape(M,1024)
    for i,(col,(a,b)) in enumerate(samples):
        s,j=divmod(col,1024)
        index=(np.arange(1024,dtype=np.uint32)*1024+np.uint32(s*(1<<20)+j))
        x=(hashword(index^np.uint32(0x230aa55a)^hashword([i])[0])%8191).astype(np.int64)-4095
        x[int(h[i,s]):]=0
        assert tuple(sum(int(v)*r[t] for v,r in zip(x,rows))%P for t in (0,1))==(a,b)
    return len(samples)
def control(w,z,point,expected):
    a,b=alloc(N),alloc(N)
    generate(w,0)
    read(w,a)
    natural=a.view(32,128,32,8,2).permute(0,2,1,3,4).contiguous()
    assert digest(byte(natural))==expected["projected"]
    n=N
    for k,r in enumerate(point[10:]):
        n//=2
        a,b=step(a,b,n,r)
        if k==7: assert digest(byte(a[:n]))==expected["partials"]
    assert digest(byte(a[:1]))==expected["terminal"]
    offsets=Path("shifts.bin").read_bytes()
    assert digest(offsets)==expected["shifts"]
    z.zero_()
    c=upload(offsets[:32*31])
    response(w,c,z)
    assert digest(byte(z))==expected["response"]
    log("control passed, complete Y, E, terminal and response")
def products(a,n,direct,tmp,out):
    count=C*n if direct else C*n//2
    blocks=min(2048,(count+255)//256)
    launch("report0" if direct else "report1",blocks,L,a,n,count,None,tmp)
    launch("report2",1,L,None,0,blocks,tmp,out)
    cells=elems(out)
    return [cells[3*s:3*s+3] for s in range(L)]
def clients(t):
    lo,hi,alpha=[],[],[]
    for s in range(L):
        z,coef=ref.coefficients(t,s)
        lo+=ref.eq(z[:10])
        hi+=ref.eq(z[10:])
        alpha+=coef
    return [gpu_e(v) for v in (ref.tags(t),alpha,lo,hi)]
def trial(t,w,z,one,two,temporary,msg,layout,rows):
    events={}
    def tick(name):
        a,b=(torch.cuda.Event(enable_timing=True) for i in range(2))
        events.setdefault(name,[]).append((a,b))
        a.record()
        return b
    start_trial=time.perf_counter()
    pks=clients(t)
    for i in range(M):
        b=tick("source1")
        generate(w,i)
        b.record()
        b=tick("read")
        read(w,one[i*N:])
        b.record()
    torch.cuda.synchronize()
    log("trial",t,"first scan")
    b=tick("local")
    launch("mix",N//256,C,one,pks[0])
    launch("local_inputs",N//256,C*L,one,*pks[1:])
    b.record()
    # Independent input witnesses use exact low and high equality products.
    columns=(hashword(np.arange(M,dtype=np.uint32)+1023)%N).astype(np.int64)
    perm=(columns&7)|((columns>>7)&248)|((columns<<5)&32512)|(columns&~32767)
    ids=torch.from_numpy(perm+np.arange(M)*N).cuda()
    samples=list(zip(map(int,columns),elems(one.index_select(0,ids))))
    a,other=one,two
    n=N
    rounds=[]
    point=[]
    b=tick("initial")
    anchors=[row[0] for row in products(a,n,True,temporary,msg)]
    b.record()
    state=ref.bind(ref.domain(t),[ref.digest(s,[x]) for s,x in enumerate(anchors)])
    for k in range(20):
        b=tick("quadratic")
        messages=products(a,n,False,temporary,msg)
        b.record()
        rounds.append(messages)
        state=ref.bind(state,[ref.digest(s,v) for s,v in enumerate(messages)])
        r=ref.draw(state)
        point.append(r)
        b=tick("column")
        n//=2
        a,other=step(a,other,T*n,r)
        if k==7:
            partials=a[:M*n].view(M,32,128,2).transpose(2,3).contiguous()
        b.record()
    terminal=elems(a[:T])
    assert n==1
    record=dict(trial=t,anchors=anchors,rounds=rounds,model=terminal[:M])
    e=byte(partials)
    e_hash=digest(e)
    # Diagnostic challenges are deliberately read after fixing the partials.
    offsets=Path("shifts.bin").read_bytes()
    c=upload(offsets).view(M,-1)
    z.zero_()
    for i in range(M):
        b=tick("source2")
        generate(w,i)
        b.record()
        b=tick("response")
        response(w,c[i],z)
        b.record()
    low,high=map(int,torch.aminmax(z))
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start_trial
    times={key:sum(a.elapsed_time(b) for a,b in pairs)/1000 for key,pairs in events.items()}
    log("trial",t,"second scan",round(elapsed,3),low,high)
    assert -76695844<=low<0<high<=57521883
    raw=byte(z)
    matches=check_response(raw,offsets,layout)
    cols=check_rows(samples,layout,rows)
    tail=ref.eq(point[8:])
    count=0
    for i,group in enumerate(np.frombuffer(e,dtype="<u8").reshape(M,32,2,128)):
        buf=group.transpose(0,2,1).copy().tobytes()
        assert ref.dot(words(buf),tail)==terminal[i]
        count+=1
    assert ref.combine(t,terminal[:M])==terminal[M:M+C]
    for s in range(L):
        v,a0=ref.coefficients(t,s)
        factor=ref.ONE
        for r0,x in zip(point,v):
            factor=ref.mul(factor,ref.add(ref.mul(x,r0),ref.mul(ref.sub(ref.ONE,x),ref.sub(ref.ONE,r0))))
        assert [ref.mul(u,factor) for u in a0]==terminal[M+C+s*C:M+C+(s+1)*C]
    ok,bad=ref.audit(record)
    save(f"rounds{t}.json",record)
    info=dict(trial=t,elapsed_s=elapsed,**times,minimum=low,maximum=high,partial_bytes=len(e),
              partial_digest=e_hash,response_digest=digest(raw),sampled_columns=cols,sampled_response=matches,
              partial_reads=count,slots=ok,negative=bad,peak_allocated=torch.cuda.max_memory_allocated(),
              peak_reserved=torch.cuda.max_memory_reserved(),maxrss=1024*resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    log("trial",t,"checks passed",ok,bad)
    return info

if __name__=="__main__":
    assert os.geteuid()!=0 and torch.cuda.device_count()==1
    for line in Path("inputs.sha256").read_text().splitlines():
        h,path=line.split()
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
    torch.set_num_threads(2)
    assert torch.cuda.current_stream().cuda_stream==0
    lib=ct.CDLL("libcuda.so.1")
    torch.cuda.init()
    mod,kernels=module(Path("dense.ptx").read_bytes())
    point=words(Path("point.bin").read_bytes())
    rows=words(Path("row.bin").read_bytes())
    assert rows==ref.eq(point[:10])
    host=np.array([[*split(x),*split(y)] for x,y in rows],dtype=np.float64)
    addr,size=ptr(),ct.c_size_t()
    call("ModuleGetGlobal_v2",ct.byref(addr),ct.byref(size),mod,b"rows")
    assert size.value==host.nbytes and host.flags.c_contiguous
    call("MemcpyHtoD_v2",addr,ptr(host.ctypes.data),size)
    layout=Path("heights.bin").read_bytes()
    heights=upload(layout,"<i2")
    assert heights.numel()==M*1024
    expected={v[0]:v[2] for v in map(str.split,Path("control.log").read_text().splitlines()) if len(v)==3}
    w=torch.empty(1<<30,device="cuda",dtype=torch.int16)
    z=torch.empty(1<<25,device="cuda",dtype=torch.int32)
    control(w,z,point,expected)
    torch.cuda.empty_cache()
    one,two=alloc(T*N),alloc(T*N//2)
    temporary,msg=alloc(L*3*2048),alloc(L*3)
    machine=dict(gpu=torch.cuda.get_device_name(),memory=torch.cuda.get_device_properties(0).total_memory,
                 torch=torch.__version__,cuda=torch.version.cuda,compiler=Path("compiler.txt").read_text().strip(),
                 cpu=Path("/sys/fs/cgroup/cpu.max").read_text().strip(),ram=Path("/sys/fs/cgroup/memory.max").read_text().strip())
    save("machine.json",machine)
    runs=[trial(t,w,z,one,two,temporary,msg,layout,rows) for t in range(3)]
    assert len(set(d["response_digest"] for d in runs))==1
    assert len(set(d["partial_digest"] for d in runs))==3
    with (result/"times.csv").open("w",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(runs[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(runs)
    log("all controls and independent checks passed")
