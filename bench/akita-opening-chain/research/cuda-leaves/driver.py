"""Device-authored weighted leaf proofs. No reference proof or expected draw is read."""
from pathlib import Path
import json
import time
import struct
from statistics import median
import ctypes as C

from arithmetic import E, P, encode, decode, eq, literal, words, line
from cuda_api import (base, buf, transfer, read, call, kernels, word, ref, device,
                      mod, allocated, write, size, ptr, events, cuda, kernel)


def inverse(x):
    d = pow((x.a*x.a-2*x.b*x.b)%P,P-2,P)
    y = E(d*x.a,-d*x.b)
    assert x==0 or y*x==1
    return y


def upload(data):
    a=buf(len(data))
    call("MemcpyHtoD_v2",a,C.c_char_p(data),size(len(data)))
    return a


stream=ptr()
call("StreamCreate",ref(stream),1)
capture="StreamBeginCapture_v2" if hasattr(cuda,"cuStreamBeginCapture_v2") else "StreamBeginCapture"
modes=("two","three","separate","eager")
graphs={}
rows=[]
checks=[]


def params(jobs):
    # Allocate parameters outside the timing interval for eager launches.
    result=[]
    for name,blocks,*args in jobs:
        values=[word(x) if type(x) is int else x for x in args]
        a=(ptr*len(values))(*(C.addressof(x) for x in values))
        result.append((kernels[name],blocks,a,values))
    return result


def eager(plan):
    for fn,blocks,a,_ in plan:
        call("LaunchKernel",fn,blocks,1,1,128,1,1,0,stream,a,ptr())


def capture_plan(plan):
    t=time.perf_counter_ns()
    graph,exe=ptr(),ptr()
    call(capture,stream,0)
    eager(plan)
    call("StreamEndCapture",stream,ref(graph))
    call("GraphInstantiateWithFlags",ref(exe),graph,C.c_uint64(0))
    call("GraphDestroy",graph)
    return exe,round((time.perf_counter_ns()-t)/1000,3)


def run(pre,header,reps):
    n,g,salt=struct.unpack("<QQQ",header[:24])
    assert 13<=n<=28 and g in (1,2,4) and (1<<n)>=8192*g
    N=1<<n
    m=n-1
    blocks=N//8192
    shift=(blocks//g).bit_length()-1
    a=decode(header[24:])
    assert len(a)==m+g+2
    old,z=a[:m],a[m:-2]
    assert len(pre+header)%8==0
    raw=buf(N*2)
    kernel("generate",N//256,raw,salt)
    state=buf(2048)
    cfg=transfer([E(0)]*5+z+[E(0)]*(29-g))
    prior=transfer(a[-2:])
    initial=upload(pre+header)
    old_point=transfer(old)
    inv=transfer(list(map(inverse,old)))
    lo2,lo3,lo4,hi=(transfer(eq(point)) for point in
                    (old[2:12],old[3:12],old[4:12],old[12:]))
    part,grid,ends=buf(blocks*31*16),buf(g*31*16),buf(2*g*16)
    output=buf(16*(3*m+4))
    tables=[buf(N),buf(N//2)]
    weights={}
    for j in range(4,m):
        low=old[j+1:j+8]
        high=old[j+8:]
        weights[j]=(transfer(eq(low)),transfer(eq(high)))
    short=transfer([E(0)]+[x for k in range(7) for x in eq(old[m-k:])])
    call("CtxSynchronize")

    def program(two,cap):
        w=9 if two else 31
        jobs=[("two" if two else "four",blocks,raw,lo2 if two else lo3,part),
              ("total",g*w,part,hi,grid,w,blocks//g),
              ("beginTwo" if two else "beginThree",1,state,initial,len(pre+header)//8,
               old_point,prior,grid,cfg,g)]
        for j in (range(2,4) if two else [3]):
            if j==2:
                jobs.append(("replayFast",blocks,raw,cfg,lo3,part,tables[0],shift,int(old[j]==0)))
            else:
                jobs.append(("sendOnly",blocks,raw,cfg,lo4,part,tables[0],tables[1],shift,int(old[j]==0)))
            jobs.append(("total",2*g,part,hi,ends,2,blocks//g))
            jobs.append(("nextDraw",1,state,old_point,inv,ends,cfg,g,j))
        for j in range(4,m):
            length=1<<(m-j)
            count=length//2
            q=(count+127)//128
            v=tables[j%2]
            jobs.append(("afterFour" if j==4 else "afterDraw",q,raw,cfg,state,j,count,shift,
                         weights[j][0],tables[1-j%2],v,part,int(old[j]==0)))
            jobs.append(("reduceDraw",1,state,old_point,inv,part,weights[j][1],q,j))
            if length<=cap:
                jobs.append(("finishLevel",1,state,old_point,inv,v,short,j+1,length,m,output))
                return params(jobs)
        raise AssertionError("missing terminal")

    plans={name:program(name=="two",2 if name=="separate" else 256) for name in modes}
    builds={"eager":0.0}
    for name in modes[:-1]:
        graphs[name],builds[name]=capture_plan(plans[name])

    def launch(name):
        if name=="eager":
            eager(plans[name])
        else:
            call("GraphLaunch",graphs[name],stream)

    def packet():
        b=read(output,16*(3*m+4))
        assert b[-16:]==bytes(16),(n,g,"kernel status",b[-16:].hex())
        return b[:-16]

    reference=None
    for name in modes:
        call("MemsetD32_v2",output,0xdeadbeef,size(4*(3*m+4)))
        call("CtxSynchronize")
        launch(name)
        call("StreamSynchronize",stream)
        actual=packet()
        if reference is None:
            reference=actual
        assert actual==reference,(n,g,name,"schedule")
    cut=(2*n-1)*16
    proof,receipt=reference[:cut],reference[cut:]
    if n<=16:
        draws=decode(receipt)
        ms,pairs,v=literal(list(words(n,salt)),old,draws[:m],z)
        assert tuple(a[-2:])==pairs[0][:2] and len(v)==2
        assert encode(ms+v)==proof and line(draws[m],*v)==draws[-1]
    checks.append(dict(depth=n,shifts=g,salt=salt,proof_B=len(proof),draws=n,
                       proof=proof.hex(),receipt=receipt.hex()))
    write("checks",checks)

    for block in range(reps):
        for order,offset in enumerate((0,1,3,2)):
            name=modes[(block+offset)%4]
            t=time.perf_counter_ns()
            call("EventRecord",events[0],stream)
            launch(name)
            call("EventRecord",events[1],stream)
            call("EventSynchronize",events[1])
            cpu=round((time.perf_counter_ns()-t)/1000,3)
            v=C.c_float()
            call("EventElapsedTime",ref(v),events[0],events[1])
            assert packet()==reference
            rows.append(dict(depth=n,shifts=g,salt=salt,block=block+1,order=order+1,
                             variant=name,launches=len(plans[name]),capture_us=builds[name],
                             device_us=round(v.value*1000,3),wall_us=cpu))
    if reps:
        write("samples",rows)
        print(n,g,[round(median(r["device_us"] for r in rows if
                    (r["depth"],r["shifts"],r["variant"])==(n,g,key)),1) for key in modes],flush=True)
    for engine in graphs.values():
        call("GraphExecDestroy",engine)
    graphs.clear()
    while allocated:
        call("MemFree_v2",allocated.pop())


cases=json.loads((base/"cases.json").read_text())
for index,hextext in enumerate(cases["cases"]):
    run(bytes.fromhex(cases["prefix"]),bytes.fromhex(hextext),12 if index>=8 or index in (0,7) else 0)
print(len(checks),"complete levels",len(rows),"timings",flush=True)
call("StreamDestroy_v2",stream)
call("ModuleUnload",mod)
call("DevicePrimaryCtxRelease_v2",device)
