"""Full upward and downward product trees in one CUDA graph, without host challenges."""
import csv, ctypes as C, hashlib, json, statistics, struct, time
from cuda_api import base, out, info, ptr, buf, read, allocated, call, size, ref, events, write
from common import plan, stream, plans, pre, prefix, upload
from cases import masses, counts
from corpus import cases, label

def store(p,data):
    call('MemcpyHtoD_v2',p,C.c_char_p(data),size(len(data)))

def at(p,index):
    return C.c_uint64(p.value+16*index)

def grid(n):
    return (n+127)//128

m=buf(16*65536*4)
short=buf(16*65536*32*2)
shifts=buf(32*16)
levels=buf(2**25*16)
a=buf(2**25*16)
b=buf(2**24*16)
parts=buf(2048*32)
mask=buf(16384*16)
state=buf(40960)
packet=buf(32768)
rows,checks=[],[]
modes=['Short4','Direct4','Direct8']
info.pop('words_per_block',None)
info.update(preallocated_B=16*65536*4+16*65536*32*2+32*16+2**25*16*2+2**24*16+
    2048*32+16384*16+40960+32768,variants=modes,repeats=12)
(out/'device.json').write_text(json.dumps(info,indent=2)+'\n')

def steps(np,n,copies,mode):
    # Saved products start at four or eight. At every subsequent height
    # their input is the disjoint previous level in the same allocation.
    retained=int(mode[-1])
    direct=mode.startswith('Direct')
    count=np<<21
    nodes=count*copies
    planes=32*np*copies
    k=planes.bit_length()-1
    q=nodes//retained
    tasks=[]
    if not direct:
        tasks.append(('shortCounts',grid(count),m,short,count))
    tasks.append(('save'+mode,grid(q),m,short,shifts,np,q,levels))
    offset=0
    saved={}
    while q>planes:
        saved[nodes//q]=at(levels,offset)
        tasks.append(('parents',grid(q//2),levels,offset,q//2))
        offset+=q
        q//=2
    assert q==planes and offset+q<=2**25
    pool=next(2*k+r for r in range(12) if (r+1)*(58-(2*k+r-1).bit_length())>=161)
    tasks.append(('joinCounts',1,state,pre,14,shifts,np*copies,at(levels,offset),k,pool))
    peak=0
    for layer in range(16):
        last=int(layer==15)
        d=k+layer-(copies==2 and last)
        if copies==2 and last:
            tasks.append(('removeCopy',1,state,np,d))
        width=1<<(15-layer)
        left=d//2
        tasks.append(('suffixWeights',grid((2<<left)+(2<<(d-1-left))),state,mask,d))
        start=saved.get(width,levels)
        source='savedPass' if width>=retained else ('direct' if direct else 'short')+{1:'One',2:'Two',4:'Four'}[width]
        for j in range(d):
            blocks=min(2048,grid(1<<(d-1-j)))
            input=start if j<2 else (b if j%2 else a)
            output=a if j%2 else b
            tasks.append((source if j<2 else 'savedPass',blocks,state,m,short,input,output,parts,mask,np,d,j))
            tasks.append(('finishRound',1,state,parts,blocks,output,d,j,last))
        peak=max(peak,(1<<(d-1))+(1<<(d-2)))
    tasks.append(('exportForest',1,state,packet,n))
    # Peak ping-pong arrays counted in pairs. Physical allocation is shared.
    return tasks,dict(hist_B=np*65536*4,short_B=0 if direct else count*2,
        retained_B=16*(offset+q),scratch_B=32*peak,launches=len(tasks))

def run(case):
    w,qa,twin,zero=case
    key=label(*case)
    ms=masses(w,'qa' if qa else 'stage')
    np=len(ms)
    n=21+np.bit_length()-1
    raw=b''.join(map(counts,ms))
    store(m,bytes(len(raw)) if zero else raw)
    z=b''.join(struct.pack('<QQ',73471+17*(g//w)+9767*c,991+3*(g//w)+123*c)
        for c in range(twin+1) for g in range(np))
    store(shifts,bytes(len(z)) if zero else z)
    upload(prefix+struct.pack('<QQQQ',*case))
    graphs={}
    for mode in modes:
        tasks,stats=steps(np,n,twin+1,mode)
        graphs[mode]=(*plan(tasks),stats)
    reference=None
    for sample in range(13):
        j=sample%3
        for order,mode in enumerate(modes[j:]+modes[:j]):
            exe,setup,stats=graphs[mode]
            start=time.perf_counter_ns()
            call('EventRecord',events[0],stream)
            call('GraphLaunch',exe,stream)
            call('EventRecord',events[1],stream)
            call('EventSynchronize',events[1])
            mid=time.perf_counter_ns()
            v=C.c_float()
            call('EventElapsedTime',ref(v),events[0],events[1])
            result=read(packet,32768)
            end=time.perf_counter_ns()
            used,error=struct.unpack_from('<QQ',result)
            assert used<1920 and not error,(key,mode,used,error)
            result=result[:16*(n+5+used)]
            if reference is None:
                reference=result
                checks.append(dict(case=key,n=n,planes=np*32*(1+twin),wire_B=used*16,
                    proof=result[16*(n+5):].hex(),receipt=result[16:16*(n+5)].hex()))
            assert reference==result,(key,mode,sample)
            if sample:
                rows.append(dict(case=key,variant=mode,sample=sample,order=order,**stats,
                    setup_us=setup,device_us=round(1000*v.value,3),sync_us=round((mid-start)/1000,3),
                    return_us=round((end-start)/1000,3)))
    print(key,used*16,[round(statistics.median(r['device_us'] for r in rows
        if r['case']==key and r['variant']==mode),2) for mode in modes],flush=True)
    write('checks',checks)
    write('samples',rows)
    for exe,_ in plans.values(): call('GraphExecDestroy',exe)
    plans.clear()

for case in cases(): run(case)
call('StreamDestroy_v2',stream)
while allocated: call('MemFree_v2',allocated.pop())
