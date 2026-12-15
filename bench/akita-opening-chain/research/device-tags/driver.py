"""Device portion, using plan, timed and upload from I0203."""
from cases import cases, price, masses, counts
from pathlib import Path
from cuda_api import *
from common import plan, timed, upload, pre, state, best, dst, res, prefix, stream, plans

m=buf(16*65536*4)
short=buf(16*65536*32*2)
tree=buf(16*65536*32//2*16)
mask=buf(20*65536*16)
checks,rows=[],[]
def grid(n):
    return (n+127)//128

def record(case,target,k,order,bits,hit,t,n=0):
    rows.append(dict(case=case,target=target,sample=k,order=order,bits=bits,nonce=hit,
        device_us=t[0],sync_us=t[1],return_us=t[2],setup_us=t[3],logical_B=n))

def digest(x):
    return hashlib.sha3_256(x).hexdigest()

def run(case,k,target,order):
    n,d,axes,sz,panels,pole=cases[case]
    job=list(cases).index(case)
    bits=price(d,target)
    length=(13,14,16,17,18,34,15,20)[(k+job)%8]
    header=struct.pack('<QQQ',k,target,job)+bytes((length-13)*8)
    upload(prefix+header)
    pool=next(2*n+r for r in range(12) if (r+1)*(58-(2*n+r-1).bit_length())>=161)
    steps=[('seed',1,pre,length,state,best,bits)]
    if bits:
        blocks=min(2*res['threadScan'], grid(4<<bits))
        steps.append(('threadScan',blocks,state,best,bits))
    steps.append(('drawTags',1,state,best,bits,n,pool,pole,dst))
    if axes:
        steps.append(('expandTags',grid(sz),dst,mask,axes,sz))
    if panels is not None:
        sz=65536*panels if panels else 65536+662
        steps.append(('expandCounters',grid(sz),dst,mask,panels))
    raw,t=timed(steps,16*(2+n+pole))
    hit,err=struct.unpack_from('<QQ',raw)
    assert not err,(case,k,target,bits,hit,err)
    if k:
        record(case,target,k,order,bits,hit,t)
        h=digest(read(mask,16*sz)) if k==1 and target==120 and sz else ''
        checks.append(dict(case=case,target=target,sample=k,job=job,bits=bits,n=n,loss=d,pole=pole,
            nonce=hit,header=header.hex(),receipt=digest(raw[16:]),expansion=h))

def roots(w,section):
    parts=masses(w,section)
    raw=b''.join(map(counts,parts))
    call('MemcpyHtoD_v2',m,C.c_char_p(raw),size(len(raw)))
    planes=32*len(parts)
    total=65536*planes
    variants=['fromShort4','fromCount4','fromShort8','fromCount8']
    control=None
    for k in range(33):
        i=k%4
        for order,mode in enumerate(variants[i:]+variants[:i]):
            width=int(mode[-1])
            s=total//width
            steps=[]
            if 'Short' in mode:
                steps.append(('shortCounts',grid(total),m,short,total))
            steps.append((mode,grid(s),m,short,tree,s))
            pos=0
            while s>planes:
                steps.append(('parents',grid(s//2),tree,pos,s//2))
                pos+=s
                s//=2
            assert s==planes
            # Read via a separate address only after the last device event.
            exe,setup=plan(steps)
            start=time.perf_counter_ns()
            call('EventRecord',events[0],stream)
            call('GraphLaunch',exe,stream)
            call('EventRecord',events[1],stream)
            call('EventSynchronize',events[1])
            mid=time.perf_counter_ns()
            result=read(C.c_uint64(tree.value+16*pos),16*s)
            end=time.perf_counter_ns()
            v=C.c_float()
            call('EventElapsedTime',ref(v),events[0],events[1])
            t=[round(1000*v.value,3),round((mid-start)/1000,3),round((end-start)/1000,3),setup]
            if control is None:
                control=result
                info.setdefault('roots',{})[section+str(w)]=result.hex()
            assert control==result
            logical=len(raw)+16*(pos+s)+(2*total if 'Short' in mode else 0)
            if k:
                record(f'{section}{w}-{mode}',0,k,order,0,0,t,logical)

for w in [1,2,4]:
    for section in ['qa','stage']:
        roots(w,section)
(out/'device.json').write_text(json.dumps(info,indent=2)+'\n')
write('samples',rows)
print('trees',len(rows),flush=True)
jobs=list(cases)
for job in jobs:
    run(job,0,120,0)
goals=[100,116,120,124,128]
start=time.monotonic()
for k in range(1,33):
    i=k%5
    for target in goals[i:]+goals[:i]:
        j=(k*7+target)%len(jobs)
        for order,job in enumerate(jobs[j:]+jobs[:j]):
            run(job,k,target,order)
    if k==1 or k%4==0:
        write('checks',checks)
        write('samples',rows)
        print('batches',k,len(checks),len(rows),round(time.monotonic()-start,2),flush=True)
        if time.monotonic()-start>180:
            break
for exe,_ in plans.values():
    call('GraphExecDestroy',exe)
call('StreamDestroy_v2',stream)
while allocated:
    call('MemFree_v2',allocated.pop())
call('ModuleUnload',mod)
call('DevicePrimaryCtxRelease_v2',device)
