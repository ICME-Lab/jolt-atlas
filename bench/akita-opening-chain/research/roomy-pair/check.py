"""Stock verifier, ordered role checks, regenerated producer controls and public replay."""
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
from time import perf_counter_ns as clock
import csv,io,json,shutil,sys,subprocess as sp,tarfile,torch
from pair import pairs,verify,check,local,policy,ModelWeights,Boundary,read_exact,frame,require

def save(p,items):
    with p.open('w') as file:
        w=csv.DictWriter(file,items[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(items)

def runs(exe,root,area,out,log):
    manifest=json.loads((root/'manifest.json').read_text())
    traces=[s.split() for s in log.read_text().splitlines() if s.startswith('pair ')]
    assert len(traces)==len(pairs)
    results=[]
    controls=[]
    for i,(names,t) in enumerate(zip(pairs,traces)):
        assert t[1:4]==[str(i),*names]
        shared=None
        for side,name in enumerate(names):
            d=area/f'{i}-{side}-{name}'
            ref=manifest[name]
            for key in ['request','answer','bridges']:
                assert sha256((d/key).read_bytes()).hexdigest()==ref[key+'_sha256']
            assert t[14+side]==ref['logits']
            core=(d/'core').read_bytes()
            if shared is None:shared=core[33:]
            assert shared==core[33:]
            src=io.BytesIO(shared)
            bits,red,opening=[len(frame(src))-8 for _ in range(3)]
            assert red==7184 and not src.read()
            req=(d/'request').read_bytes()
            y=(d/'answer').read_bytes()
            public=(d/'bridges').read_bytes()
            start=clock()
            view=local(root/'kit',req,y,public)
            check(exe,root/'public',side,core,view)
            elapsed=clock()-start
            assert int(t[4+side])==len(core)+len(public)
            results.append(dict(pair=i,slot=side,case=name,R=ref['R'],answer=int.from_bytes(y,'little'),
                logits_sha256=t[14+side],bridges_sha256=ref['bridges_sha256'],core_sha256=sha256(core).hexdigest(),
                bridges_B=len(public),core_B=len(core),bits_B=bits,reduction_B=red,opening_B=opening,
                shared_B=len(shared),delivered_B=len(core)+len(public),local_reader_ns=elapsed))
            if i!=0:continue
            def bad(label,packet=core,role=side,inputs=None):
                try:
                    supplied=view if inputs is None else local(root/'kit',*inputs)
                    check(exe,root/'public',role,packet,supplied)
                except ValueError as err:
                    controls.append(dict(slot=side,change=label,reason=str(err).splitlines()[-1][:140]))
                else:raise ValueError('accepted '+label)
            def flip(b,n):
                x=bytearray(b)
                x[n]^=1
                return bytes(x)
            base=33+8+bits+8
            for label,pos in [('peer digest',1),('joint commitment',41),('left message',base),
                              ('right message',base+9*16),('weight',base+9*18*16),
                              ('left digit',base+red-64),('right digit',base+red-16),
                              ('opening',base+red+8)]:
                bad(label,flip(core,pos))
            bad('wrong slot',role=1-side)
            bad('relabeled branch',flip(core,0),1-side)
            bad('other view',(area/f'{i}-{1-side}-{names[1-side]}'/'core').read_bytes(),1-side)
            for j,b in enumerate([b'',core[:-1],core+b'\0',core[:base],core[:base+red],core[:33]+bytes([255])*8+core[41:]]):
                bad('framing '+str(j),b)
            bad('input',inputs=(flip(req,0),y,public))
            bad('interior output',inputs=(flip(req,132),y,public))
            bad('final output',inputs=(req,flip(y,0),public))
            bad('raw product',inputs=(req,y,flip(public,1)))
            bad('winner value',inputs=(req,y,flip(public,-8)))
            bad('trailing bridge',inputs=(req,y,public+b'\0'))
    assert len(controls)==46
    save(out/'verified.csv',results)
    save(out/'changes.csv',controls)
    print('checked',len(results),'changes',len(controls),flush=True)

def regenerated(exe,root,out):
    p=policy(root/'kit')
    w=ModelWeights(p,'cpu',root/'keys')
    records=[]
    for side in (0,1):
        data=[]
        for i,name in enumerate(pairs[0]):
            actor=Boundary(p,w,'cpu')
            src=root/'inputs'/name
            _,header=actor.run((src/'request').read_bytes(),(src/'answer').read_bytes())
            if i==side:
                k=next(k for k in actor.records if k[0]=='Wdr')
                x,y=actor.records[k]
                z=x.copy()
                z[0,0]+=1
                actor.records[k]=z,y
            data.append((actor,header))
        with sp.Popen([exe,'prove','1'],cwd=root/'keys',stdin=sp.PIPE,stdout=sp.PIPE,stderr=sp.PIPE) as proc:
            require(read_exact(proc.stdout,5)==b'ready','setup')
            for actor,h in data:
                proc.stdin.write(h)
                proc.stdin.write(actor.logits.tobytes())
            proc.stdin.flush()
            point=read_exact(proc.stdout,8192)
            proc.stdin.write(w.project(point,False))
            for actor,_ in data:actor.send(proc.stdin)
            proc.stdin.close()
            msg=proc.stderr.read().decode()
            assert proc.wait()==1 and f'local terminal {side}' in msg and not proc.stdout.read(),msg
            records.append(dict(slot=side,change='routed input plus one',reason=f'local terminal {side}'))
    save(out/'regenerated.csv',records)

def archive(exe,root,area,out,old):
    # The original I0142 archives supply both local product vectors.
    shutil.copyfile(root/'public/joint.akita',out/'joint.akita')
    for side,name in enumerate(pairs[2]):
        core=out/(name+'.core')
        shutil.copyfile(area/f'2-{side}-{name}/core',core)
        with TemporaryDirectory() as tmp,tarfile.open(old/(name+'.tar.xz')) as ar:
            tmp=Path(tmp)
            for key in ['registered','bridges','request','answer']:
                (tmp/key).write_bytes(ar.extractfile(name+'/'+key).read())
            shutil.copyfile(core,tmp/'core')
            shutil.copyfile(out/'joint.akita',tmp/'joint.akita')
            verify(exe,root/'kit',tmp,tmp,side)

if __name__=='__main__':
    torch.set_num_threads(4)
    exe,root,area,out,log,old=[Path(x).resolve() for x in sys.argv[1:]]
    runs(exe,root,area,out,log)
    regenerated(exe,root,out)
    archive(exe,root,area,out,old)
