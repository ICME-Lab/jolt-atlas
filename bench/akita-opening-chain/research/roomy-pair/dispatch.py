"""One model front end, ordered pair delivery and independent resident Akita workers."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from hashlib import sha256
from time import perf_counter_ns as clock
import os,subprocess as sp,sys,torch
from pair import Boundary,ModelWeights,frame,policy,read_exact,require,S,pairs

def finish(prev,driver,parts,index,names,clocks,logits,dest):
    payload=b''.join(frame(driver.stdout) for _ in range(3))
    ready=clock()
    if prev:prev.result()
    ordered=clock()
    packets=[]
    for side,(req,answer,public,_) in enumerate(parts):
        folder=dest/f'{index}-{side}-{names[side]}'
        folder.mkdir()
        wire=bytes([side])+parts[1-side][3][:32]+payload
        for key,data in zip(('request','answer','bridges','core'),(req,answer,public,wire)):
            (folder/key).write_bytes(data)
        packets.append(len(wire)+len(public))
    end=clock()
    start,inferred,bound,projected,sent=clocks
    print('pair',index,*names,*packets,len(payload),inferred-start,bound-inferred,projected-bound,
          sent-projected,ready-sent,end-ordered,end-start,*logits,ordered-ready,end,flush=True)

def dispatch(exe,root,dest,device,workers,n):
    assert 1<=workers<=n
    dest.mkdir()
    start=clock()
    p=policy(root/'kit')
    weights=ModelWeights(p,device,root/'keys')
    actors=[Boundary(p,weights,device) for _ in range(2)]
    with ExitStack() as stack:
        pool=[]
        for j in range(workers):
            log=stack.enter_context((dest/f'worker-{j}.log').open('wb'))
            count=len(range(j,n,workers))
            pool.append(stack.enter_context(sp.Popen([exe,'prove',str(count)],cwd=root/'keys',
                        stdin=sp.PIPE,stdout=sp.PIPE,stderr=log)))
        for d in pool:require(read_exact(d.stdout,5)==b'ready','setup')
        print('startup',clock()-start,flush=True)
        writers=stack.enter_context(ThreadPoolExecutor(workers))
        prev=None
        pending=[None]*workers
        for i in range(n):
            j=i%workers
            driver=pool[j]
            if pending[j]:pending[j].result()
            t0=clock()
            parts=[]
            names=pairs[0]
            for name,actor in zip(names,actors,strict=True):
                src=root/'inputs'/name
                req=(src/'request').read_bytes()
                y=(src/'answer').read_bytes()
                public,h=actor.run(req,y)
                parts.append((req,y,public,h))
            t1=clock()
            for side,a in enumerate(actors):
                driver.stdin.write(parts[side][3])
                driver.stdin.write(a.logits.tobytes())
            driver.stdin.flush()
            challenge=read_exact(driver.stdout,S*16)
            t2=clock()
            proj=weights.project(challenge,False)
            t3=clock()
            driver.stdin.write(proj)
            for actor in actors:actor.send(driver.stdin)
            t4=clock()
            logits=[sha256(a.logits[a.first:].tobytes()).hexdigest() for a in actors]
            pending[j]=prev=writers.submit(finish,prev,driver,parts,i,names,(t0,t1,t2,t3,t4),logits,dest)
        for item in pending:item.result()
        for driver in pool:
            driver.stdin.close()
            require(not driver.stdout.read() and driver.wait()==0,'driver exit')

if __name__=='__main__':
    torch.set_num_threads(4)
    dispatch(*(Path(a).resolve() for a in sys.argv[1:4]),sys.argv[4],int(sys.argv[5]),int(sys.argv[6]))
