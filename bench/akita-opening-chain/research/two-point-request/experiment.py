"""Whole-request comparison with ordinary verification and archived replay."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv,sys,shutil
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'split-checks'))
import run,audit

def variants():
    for target in [120,124,126,127,128,100]:
        yield 'w1g1-twin',target
    yield 'w1g1-twingt',120

def changed(reader,area,out):
    verdict=[]
    for v,t in variants():
        case=f'{v}-{t}'
        d=area/case
        if not (d/'events').exists() or t!=120: continue
        direct='-direct' in v
        table=[12500,12522] if direct else [12501,12610]
        offsets={}
        pos={p:0 for p in audit.parts}
        for line in (d/'events').read_text().splitlines():
            a=line.split(',')
            if a[0]=='guard':
                pos[a[1]]+=int(a[-1])
            if a[0]!='context':continue
            p=a[1]
            s,j,kind,count,length=map(int,a[2:7])
            if kind==3:
                if j==0 and s in [14700,8300,8340,9700,*table,13800,100,3100,12001]:
                    offsets[p,s]=(pos[p],length)
                pos[p]+=length
        assert len(offsets)==10,offsets
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            shutil.copytree(d/'p1001/public',folder,dirs_exist_ok=True)
            def check(change,part='',where=None,variant=v,target=t):
                if part:
                    p=folder/part
                    b=bytearray(p.read_bytes())
                    if where is None: p.write_bytes(b[:-1])
                    else:
                        new=b[:]
                        new[where]^=1
                        p.write_bytes(new)
                text=run.read(reader,folder,variant,target,False).decode()
                if part:p.write_bytes(b)
                assert 'panicked' not in text and 'Error:' in text and 'accepted 1001' not in text
                verdict.append(dict(case=case,part=part,change=change,offset=where,result=text.strip().splitlines()[-1][:100]))
            for (p,s),(start,n) in offsets.items():
                if s==12500:
                    check('late commitment',p,start)
                elif s==12522:
                    assert n==160
                    check('weighted sum limb',p,start)
                    check('count limb',p,start+128)
                elif s in [12501,12610]:
                    assert n==32
                    check(f'table copy {int(s==12610)}',p,start)
                else:
                    assert n>=32 and n%32==0
                    for i in range(2):check(f'root {s} copy {i}',p,start+i*n//2)
            for p in audit.parts+['state-opening','state','state-20.akita']:
                check('short '+p,p)
            check('changed output','request',-1)
            check('changed work level',target=124)
            check('different gap policy',variant=v[:-2] if v.endswith('gt') else v+'gt')
            if direct:check('different table reduction',variant=v.replace('direct','twin'))
    assert len(verdict) in (27,54,29,58)
    audit.save(out,'checks',verdict)
    print('rejected',len(verdict),flush=True)

def main(root,build,profiles,control,area,out,mode):
    audit.variants=variants
    if mode=='read':return audit.replay(build,out)
    for v,t in variants():
        d=area/f'{v}-{t}'
        if not (d/'results/compare.csv').exists():run.prove(root,build,profiles,d,v,t)
        pub=d/'p1001/public'
        for f in run.controls+['state-20.akita']:
            if f=='qa' and v.endswith('gt'): continue
            assert (pub/f).read_bytes()==(control/f).read_bytes(),(v,t,f)
        (d/'events').write_bytes(run.read(build/'check/run',pub,v,t))
        if v.endswith('gt'):assert 'gap overlap marks 56' in (d/'p1001/infer.log').read_text()
        if mode=='first':break
    audit.summarize(build,area,out,True)
    changed(build/'check/run',area,out)

if __name__=='__main__':
    main(*(Path(a).resolve() for a in sys.argv[1:7]),sys.argv[7])
