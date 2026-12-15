"""Two pinned host windows and two compressed GPU buffers, with explicit reuse events."""
import concurrent.futures as cf
import time
import numpy as np
import torch

clock=time.perf_counter

def mark(stream):
    e=torch.cuda.Event(enable_timing=True)
    e.record(stream)
    return e

class Transfer:
    def __init__(self,width):
        self.stream=torch.cuda.Stream()
        self.width=width
        self.host=[torch.empty(width,dtype=torch.uint8,pin_memory=True) for _ in range(2)]
        self.host_ready=[None,None]
        self.free=[None,None]
        self.pool=cf.ThreadPoolExecutor(6)
        self.count=0
        self.stats={}
        self.device=None

    def device_slots(self):
        self.device=[torch.empty(self.width,device="cuda",dtype=torch.uint8) for _ in range(2)]
        self.stream.wait_stream(torch.cuda.current_stream())

    def send(self,target,sources,stage,slot=None):
        # Initial tensor storage can be reused by the allocator on the main stream.
        if slot is None:self.stream.wait_stream(torch.cuda.current_stream())
        elif self.free[slot] is not None:self.stream.wait_event(self.free[slot])
        stat=self.stats.setdefault(stage,[0,0.,0.,[],[]])
        n=target.numel()
        assert n==sum(len(s) for s in sources)
        before=0
        j=0
        for base in range(0,n,self.width):
            end=min(n,base+self.width)
            ix=self.count%2
            self.count+=1
            t=clock()
            if self.host_ready[ix] is not None:self.host_ready[ix].synchronize()
            copy=clock()
            buf=self.host[ix][:end-base]
            cpu=buf.numpy()
            jobs=[]
            pos=base
            while pos<end:
                s=sources[j]
                top=min(before+len(s),end,pos+(16<<20))
                a,b=pos-base,top-base
                jobs.append(self.pool.submit(np.copyto,cpu[a:b],s[pos-before:top-before]))
                pos=top
                if pos==before+len(s):
                    before=pos
                    j+=1
            for job in jobs:job.result()
            stat[0]+=end-base
            stat[1]+=copy-t
            stat[2]+=clock()-copy
            with torch.cuda.stream(self.stream):
                beg=mark(self.stream)
                target[base:end].copy_(buf,non_blocking=True)
                done=mark(self.stream)
            self.host_ready[ix]=done
            stat[3].append((beg,done))
        assert j==len(sources)
        torch.cuda.current_stream().wait_stream(self.stream)

    def slab(self,i,runs,raw,stage):
        slot=i%2
        n=sum(r[2] for r in runs)
        target=self.device[slot][:n]
        self.send(target,[raw(k)[a:a+w] for k,a,w,d in runs],stage,slot)
        return target

    def stop(self,stage,i,start):
        end=mark(torch.cuda.current_stream())
        self.free[i%2]=end
        self.stats[stage][4].append((start,end))

    def summary(self):
        torch.cuda.synchronize()
        seconds=lambda events:sum(a.elapsed_time(b) for a,b in events)/1000
        return {k:dict(bytes=n,host_wait_s=w,fill_s=h,copies=len(c),copy_s=seconds(c),
                       decodes=len(d),decode_s=seconds(d)) for k,(n,w,h,c,d) in self.stats.items()}

def compare(store):
    reader=store.reader
    rows=[]
    for j,i in enumerate((0,41,159,240,318,372)):
        runs=store.runs[i]
        n=store.sizes[i]
        control=torch.empty(n,dtype=torch.uint8,device="cuda")
        def direct():
            for k,a,w,d in runs:
                control[d:d+w].copy_(torch.from_numpy(store.raw(k)[a:a+w]),non_blocking=True)
        def staged():
            reader.slab(i,runs,store.raw,"comparison")
        for trial in range(2):
            order=[direct,staged] if (j+trial)%2==0 else [staged,direct]
            row=dict(index=i,trial=trial,bytes=n,first=order[0].__name__)
            for call in order:
                torch.cuda.synchronize()
                begin=clock()
                call()
                torch.cuda.synchronize()
                row[call.__name__]=clock()-begin
            assert torch.equal(control,reader.device[i%2][:n])
            rows.append(row)
        del control
    return rows
