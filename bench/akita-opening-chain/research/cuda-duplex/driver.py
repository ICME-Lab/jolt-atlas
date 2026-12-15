"""I0203. Measure a serial chain and a set of independent work checks.
All inputs are public artificial sessions. No model files or expected answers.
"""
import csv
import ctypes as C
import hashlib
import json
import shutil
import struct
import subprocess
import sys
import time
from statistics import median

from cuda_api import (base, out, cuda, buf, read, events, ptr, word, size, ref, call,
                      device, mod, kernels, write, info, stats, kernel, allocated)

pre=buf(320)
state,best,dst=buf(256),buf(8),buf(256)
stream=ptr()
call("StreamCreate",ref(stream),1)
capture="StreamBeginCapture_v2" if hasattr(cuda,"cuStreamBeginCapture_v2") else "StreamBeginCapture"
plans={}
rows=[]
checks=[]
prefix=(base/"prefix.bin").read_bytes()
assert len(prefix)==80
res={r["kernel"]:r["active_blocks_limit"]*info["sms"] for r in stats}


def plan(steps):
    key=tuple((k,x,tuple(v if type(v) is int else v.value for v in args)) for k,x,*args in steps)
    if key in plans:
        return plans[key]
    graph,exe=ptr(),ptr()
    start=time.perf_counter_ns()
    call(capture,stream,0)
    for name,x,*args in steps:
        values=[word(v) if type(v) is int else v for v in args]
        a=(ptr*len(values))(*(C.addressof(v) for v in values))
        call("LaunchKernel",kernels[name],x,1,1,128,1,1,0,stream,a,ptr())
    call("StreamEndCapture",stream,ref(graph))
    call("GraphInstantiateWithFlags",ref(exe),graph,C.c_uint64(0))
    call("GraphDestroy",graph)
    # Upload once so a new graph's initialization doesn't enter a sample.
    call("GraphUpload",exe,stream)
    call("StreamSynchronize",stream)
    plans[key]=(exe,round((time.perf_counter_ns()-start)/1000,3))
    return plans[key]


def timed(steps,length):
    exe,setup=plan(steps)
    start=time.perf_counter_ns()
    call("EventRecord",events[0],stream)
    call("GraphLaunch",exe,stream)
    call("EventRecord",events[1],stream)
    call("EventSynchronize",events[1])
    mid=time.perf_counter_ns()
    result=read(dst,length)
    end=time.perf_counter_ns()
    v=C.c_float()
    call("EventElapsedTime",ref(v),events[0],events[1])
    return result,[round(1000*v.value,3),round((mid-start)/1000,3),round((end-start)/1000,3),setup]


def upload(data):
    assert len(data)%8==0 and len(data)<=320
    call("MemcpyHtoD_v2",pre,C.c_char_p(data),size(len(data)))


def save(what,idx,target,job,bits,nonce,mode,blocks,order,length,times):
    rows.append(dict(kind=what,sample=idx,target=target,job=job,bits=bits,nonce=nonce,variant=mode,
                     blocks=blocks,order=order,prefix_words=length,device_us=times[0],
                     sync_us=times[1],return_us=times[2],setup_us=times[3]))


def serial():
    upload(prefix)
    kernel("seed",1,pre,10,state,best,0)
    call("CtxSynchronize")
    for n in (1,13,28,241,512):
        expected=None
        for k in range(25):
            methods=("original","cyclic") if k%2 else ("cyclic","original")
            for order,m in enumerate(methods):
                v,t=timed([(m,1,state,n,dst)],200)
                if expected is None:
                    expected=v
                assert v==expected and any(v)
                if k:
                    save("permutation",k,0,n,0,0,m,1,order+1,10,t)
        print("serial",n,[median(r["device_us"] for r in rows if r["job"]==n and r["variant"]==name)
                          for name in methods],flush=True)


def guard(k,target,job):
    count=(6,2,4,1,1,2)[job]
    bits=max(0,target-(103 if job==4 else 100))
    # Preceding absorb fills exactly, almost fills or crosses one/two rates.
    length=(13,14,16,17,18,34,15,20)[(k+job)%8]
    header=struct.pack("<QQQ",k,target,job)+bytes((length-13)*8)
    upload(prefix+header)
    pool=next(2*count+r for r in range(10) if
              (r+1)*(58-(2*count+r-1).bit_length())>=161)
    methods=["threadScan"] if bits else ["plain"]
    if 0<bits<=17 or (0<bits<=21 and k<=2):
        methods+=["warpScan"]
    if 0<bits<=13 or (0<bits<=17 and k<=2):
        methods+=["oldScan"]
    if k%2:
        methods=methods[::-1]
    refout=None
    for order,m in enumerate(methods):
        steps=[("seed",1,pre,length,state,best,bits)]
        blocks=0
        if bits:
            parallel=128 if m=="threadScan" else 4
            blocks=min(2*res[m], ((4<<bits)+parallel-1)//parallel)
            assert 0<parallel*blocks<=1<<24
            steps.append((m,blocks,state,best,bits))
        steps.append(("response",1,state,best,bits,count,pool,dst))
        raw,t=timed(steps,16*(2+count))
        hit,err=struct.unpack_from("<QQ",raw)
        assert not err,(target,k,job,bits,m,hit,err)
        assert hit<(1<<(bits+7)) if bits else hit==0
        if refout is None:
            refout=raw
        assert raw==refout,(target,k,job,m,hit,refout[:8].hex())
        if k:
            save("work",k,target,job,bits,hit,m,blocks,order+1,length,t)
    if k:
        checks.append(dict(target=target,sample=k,job=job,bits=bits,count=count,nonce=hit,
                           header=header.hex(),receipt=raw[16:].hex()))


def levels():
    # Run the unchanged full-level harness in its own CUDA context.
    # Alternate the code order to control for device warm-up.
    results=[]
    for rep,m in enumerate(("cyclic","original","original","cyclic"),1):
        d=base/("leaf"+str(rep))
        d.mkdir()
        for k in ("cuda_api.py","arithmetic.py","cases.json"):
            shutil.copyfile(base/k,d/k)
        shutil.copyfile(base/"leaf.py",d/"leaf.py")
        shutil.copyfile(base/("grid.ptx" if m=="cyclic" else "reference.ptx"),d/"grid.ptx")
        run=subprocess.run([sys.executable,"-B",str(d/"leaf.py"),str(d/"local")],
                           stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=52)
        assert not run.returncode,run.stdout[-800:]
        local=d/"local"
        raw=(local/"checks.csv").read_bytes()
        if results:
            assert raw==results[0]["checks"].encode()
        results.append(dict(kernel=m,repetition=rep,checks=raw.decode(),
                            samples=list(csv.DictReader((local/"samples.csv").open())),
                            device=json.loads((local/"device.json").read_text())))
        print("levels",rep,m,hashlib.sha256(raw).hexdigest(),flush=True)
        info["levels"]=results
        (out/"device.json").write_text(json.dumps(info)+"\n")


serial()
for t in (100,104,108,112,116,120,124,128):
    for job in range(6):
        if t<124:
            guard(0,t,job)
start=time.monotonic()
targets=[100,104,108,112,116,120,124,128]
for k in range(1,33):
    for t in targets[k%8:]+targets[:k%8]:
        order=range(6) if k%2 else range(5,-1,-1)
        for job in order:
            guard(k,t,job)
    if k==1 or k%4==0:
        write("checks",checks)
        write("samples",rows)
        print("batches",k,len(checks),len(rows),round(time.monotonic()-start,2),flush=True)
        if time.monotonic()-start>165:
            break
for exe,_ in plans.values():
    call("GraphExecDestroy",exe)
call("StreamDestroy_v2",stream)
while allocated:
    call("MemFree_v2",allocated.pop())
call("ModuleUnload",mod)
call("DevicePrimaryCtxRelease_v2",device)
levels()
