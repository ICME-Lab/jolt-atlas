"""Two independent local MoE checks. Only the prover loads the matrix file."""
from pathlib import Path
from hashlib import sha256
from time import perf_counter_ns as clock
import io,json,os,subprocess as sp,sys,torch
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'roomy'))
from model import Boundary,ModelWeights,PublicRows,frame,policy,read_exact,require,S

pairs=[('roomy','new'),('new','roomy'),('roomy','example'),('example','roomy'),
       ('full','constant'),('constant','full'),('roomy','roomy')]

def prove(exe,root,dest,jobs,device,audit=False):
    start=clock()
    p=policy(root/'kit')
    w=ModelWeights(p,device,root/'keys')
    actors=[Boundary(p,w,device) for _ in range(2)]
    env=dict(os.environ)
    if audit:env['PAIR_DENSE_CHECK']='1'
    with sp.Popen([exe,'prove',str(len(jobs))],env=env,cwd=root/'keys',stdin=sp.PIPE,stdout=sp.PIPE) as driver:
        require(read_exact(driver.stdout,5)==b'ready','setup')
        print('startup',clock()-start,flush=True)
        for index,names in enumerate(jobs):
            start=clock()
            parts=[]
            for name,actor in zip(names,actors,strict=True):
                src=root/'inputs'/name
                req=(src/'request').read_bytes()
                answer=(src/'answer').read_bytes()
                public,header=actor.run(req,answer)
                parts.append((req,answer,public,header))
            inferred=clock()
            for side,actor in enumerate(actors):
                driver.stdin.write(parts[side][3])
                driver.stdin.write(actor.logits.tobytes())
            driver.stdin.flush()
            challenge=read_exact(driver.stdout,S*16)
            bound=clock()
            projection=w.project(challenge,audit)
            projected=clock()
            driver.stdin.write(projection)
            for actor in actors:actor.send(driver.stdin)
            sent=clock()
            payload=b''.join(frame(driver.stdout) for _ in range(3))
            response=clock()
            packets=[]
            for i,(req,answer,public,_) in enumerate(parts):
                folder=dest/f'{index}-{i}-{names[i]}'
                folder.mkdir(parents=True)
                wire=bytes([i])+parts[1-i][3][:32]+payload
                for key,data in zip(('request','answer','bridges','core'),(req,answer,public,wire)):
                    (folder/key).write_bytes(data)
                packets.append(len(wire)+len(public))
            end=clock()
            logits=[sha256(a.logits[a.first:].tobytes()).hexdigest() for a in actors]
            print('pair',index,*names,*packets,len(payload),inferred-start,bound-inferred,projected-bound,
                  sent-projected,response-sent,end-response,end-start,*logits,flush=True)
        driver.stdin.close()
        require(not driver.stdout.read() and driver.wait()==0,'prover exit')

def local(kit,req,answer,public):
    p=policy(kit)
    client=Boundary(p,PublicRows(p),'cpu')
    _,header=client.run(req,answer,public)
    stream=io.BytesIO()
    client.send(stream)
    return header,stream.getvalue()

def check(exe,keys,side,core,view):
    require(side in (0,1) and len(core)>=33 and core[0]==side,'slot')
    src=io.BytesIO(core[33:])
    for _ in range(3):frame(src)
    require(not src.read(1),'trailing proof')
    h,terms=view
    v=sp.run([exe,'check'],cwd=keys,input=core[:33]+h+core[33:]+terms,
             stdout=sp.PIPE,stderr=sp.PIPE)
    if v.returncode not in (0,1) or b'panicked' in v.stderr:
        raise RuntimeError(v.stderr[-500:])
    require(v.returncode==0 and v.stdout==b'equations',v.stderr[-150:].decode(errors='replace').strip())

def verify(exe,kit,keys,folder,side):
    # The request, answer and slot are supplied by the caller.
    def load(name,cap):
        f=folder/name
        require(f.stat().st_size<=cap,'oversized '+name)
        return f.read_bytes()
    req,answer=load('request',264),load('answer',4)
    view=local(kit,req,answer,load('bridges',16<<20))
    check(exe,keys,side,load('core',33+3*((2<<20)+8)),view)
    print('accepted',folder.name,side,64-int.from_bytes(req[-8:-4],'little'),int.from_bytes(answer,'little'),flush=True)

if __name__=='__main__':
    torch.set_num_threads(4)
    action=sys.argv[1]
    exe=Path(sys.argv[2]).resolve()
    if action=='verify':
        verify(exe,*(Path(v).resolve() for v in sys.argv[3:6]),int(sys.argv[6]))
    elif action in ('audit','timed'):
        root,dest=map(lambda x:Path(x).resolve(),sys.argv[3:5])
        jobs=pairs if action=='audit' else [pairs[0]]*int(sys.argv[6])
        prove(exe,root,dest,jobs,sys.argv[5],action=='audit')
    else:raise ValueError(action)
