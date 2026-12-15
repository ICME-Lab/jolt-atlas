"""I0199. Check the fourth message and every fold, then time the four rounds."""
from cuda_api import (C, call, device, ptr, events, ref, size, allocated, kernel,
                      read, write, buf, transfer, mod)
from arithmetic import (E, encode, decode, eq, words, literal, setup, chunks,
                        messages, from_planes)
import hashlib
from statistics import median
import time

# grid, third kernel, producer of table 3, consumer, producer of table 4
plans = {
    "keep": ("two","keep","last","scan","foldLast"),
    "fast": ("two","keepFast","last","scan","foldLast"),
    "joint": ("two","keepFast",None,"foldAndSend","foldLast"),
    "replay": ("two","replayFast",None,"rebuildAndSend","foldLast"),
    "four": ("four",None,"restore","scan","foldLast"),
    "short": ("four",None,"restoreFast","scan","foldLast"),
    "fused": ("four",None,None,"rebuildAndSend","foldLast"),
    "twice": ("four",None,None,"sendOnly","rebuildLast"),
}


def send(jobs):
    for job in jobs:
        kernel(*job)


def run(n, g, salt, reps=0):
    old, new, z = setup(n, g, salt)
    new = new + [setup(n,g,salt+19)[1][-1]]
    if salt<4:
        old[3]=E(salt&1)
        new[3]=E((salt>>1)&1)
    N, blocks = 1<<n, 1<<(n-13)
    shift=(blocks//g).bit_length()-1
    assert blocks==g<<shift
    take3,take4=int(old[2]==0),int(old[3]==0)
    p, t2, t3, target, r3, r4, failure = (buf(x) for x in (N*2,N*4,N*2,N,N*2,N,4))
    cfg=transfer(eq(new[:2])+[new[2]]+z+[E(0)]*(4-g)+eq(new[:3])+eq(new)+[new[3]])
    w2,w3,w4,hi=(transfer(eq(a)) for a in (old[2:12],old[3:12],old[4:12],old[12:]))
    part,grid,third,fourth=(buf(x*16) for x in (blocks*31,31*g,2*g,2*g))
    kernel("generate",N//256,p,salt)
    call("MemsetD32_v2",failure,0,size(1))

    def total(count,dst):
        return ("total",g*count,part,hi,dst,count,blocks//g)

    def stage3(op,c):
        return [(op,blocks,p,cfg,w3,part,t2,shift,c),total(2,third)]

    def stage4(op,c,table):
        src=table if op=="scan" else t2
        return [(op,blocks,p,cfg,w4,part,src,table,shift,c),total(2,fourth)]

    def jobs(name,table,dest):
        op,s,h,b,f=plans[name]
        width=9 if op=="two" else 31
        gridpass=[(op,blocks,p,w2 if width==9 else w3,part),total(width,grid)]
        pre=[]
        if h:
            pre=[("last",N//2048,t2,cfg,table) if h=="last" else (h,N//2048,p,cfg,table,shift)]
        final=[(f,N//4096,table,cfg,dest) if f=="foldLast" else (f,N//4096,p,cfg,dest,shift)]
        return [gridpass, stage3(s,take3) if s else [], pre, stage4(b,take4,table), final]

    def ends(src):
        v=chunks(decode(read(src,g*32)),2)
        return [sum(t) for t in zip(*v,strict=True)]

    def endpoints(src,op):
        send(op(0))
        a,k=ends(src)
        send(op(1))
        b,h=ends(src)
        assert h==k
        return a,b,k

    control=jobs("keep",r3,r4)
    send(control[0])
    first=messages(old,new,z,decode(read(grid,g*9*16)),9)
    e3=endpoints(third,lambda c:stage3("keep",c))
    send(control[2])
    e4=endpoints(fourth,lambda c:stage4("scan",c,r3))
    send(control[4])
    want=first+[e3[1]-e3[0],e3[2],e4[1]-e4[0],e4[2]]
    if not reps:
        data=list(words(n,salt))
        y,_,fields=literal(data,old,new[:3],z)
        assert from_planes(decode(read(r3,2*N)))==fields
        expected,pairs,v=literal(data,old,new,z)
        result=decode(read(r4,N))
        vals=[result[j+s] for block in range(0,len(result),512)
              for j in range(block,block+256) for s in (0,256)]
        assert expected==want and v==vals and y==want[:5]
        assert pairs[2]==e3 and pairs[3]==e4

    def compare(name):
        q,s,h,b,f=plans[name]
        width=9 if q=="two" else 31
        got=messages(old,new,z,decode(read(grid,width*g*16)),width)
        assert got==want[:len(got)],(name,n,"grid")
        if s:
            assert ends(third)==[e3[take3],e3[2]],(name,n,"third")
        assert ends(fourth)==[e4[take4],e4[2]],(name,n,"fourth")
        if f=="foldLast":
            kernel("compare",N//1024,t3,r3,failure)
        kernel("compare",N//2048,target,r4,failure)
        assert read(failure,4)==bytes(4),(name,n,"table")

    steps={m:jobs(m,t3,target) for m in plans}
    for m,stages in steps.items():
        call("MemsetD32_v2",target,0xa55a1234,size(N//4))
        call("MemsetD32_v2",t3,0xabcdef01,size(N//2))
        for stage in stages:
            send(stage)
        compare(m)
    tests.append(dict(depth=n,shifts=g,salt=salt,words=N,endpoint3=take3,endpoint4=take4,
                      oracle="literal" if not reps else "two endpoints",fourth_fields=N//16,
                      sha256=hashlib.sha256(encode(want)).hexdigest()))
    write("checks",tests)
    labels="grid_us third_us restore_us fourth_us finish_us".split()
    modes=list(plans)
    for trial in range(reps):
        for order,offset in enumerate((0,1,7,2,6,3,5,4)):
            name=modes[(trial+offset)%8]
            stages=steps[name]
            call("EventRecord",events[0],ptr())
            for j,jobs0 in enumerate(stages):
                send(jobs0)
                call("EventRecord",events[j+1],ptr())
            call("EventSynchronize",events[5])
            def elapsed(i,j):
                v=C.c_float()
                call("EventElapsedTime",ref(v),events[i],events[j])
                return round(v.value*1000,3)
            durations={k:elapsed(j,j+1) if stages[j] else 0. for j,k in enumerate(labels)}
            timing=elapsed(0,5)
            compare(name)
            rows.append(dict(depth=n,shifts=g,salt=salt,block=trial+1,order=order+1,variant=name,
                             kernels=sum(map(len,stages)),**durations,total_us=timing))
    if reps:
        write("samples",rows)
        print(n,g,reps,[round(median(r["total_us"] for r in rows
                       if (r["depth"],r["shifts"],r["variant"])==(n,g,m)),1)
                       for m in modes],flush=True)
    while allocated:
        call("MemFree_v2",allocated.pop())


tests,rows=[],[]
start=time.monotonic()
for case in [(13,1,0),(14,2,1),(15,4,2),(13,1,3),(14,1,0x12345),(15,2,0x7654321),
             (15,4,0xdeadbeef),(16,1,0xabc123)]:
    run(*case)
print("eight literal checks passed",flush=True)
for n,g in [(22,4),(23,4),(24,4),(27,2),(27,4),(28,1)]:
    run(n,g,0xa17a0000+n*8+g,16)
call("ModuleUnload",mod)
call("DevicePrimaryCtxRelease_v2",device)
print(len(rows),"timings validated in",round(time.monotonic()-start,2),"seconds",flush=True)
