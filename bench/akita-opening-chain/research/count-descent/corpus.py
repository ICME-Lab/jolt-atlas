"""Keep public inputs and host answers separate."""
import os, subprocess, sys
from pathlib import Path

def cases():
    for w in (1,2,4):
        for qa in [0,1]:
            for dual in [0,1]:
                yield w,qa,dual,0
    yield 1,0,0,1
    yield 1,0,1,1

def label(w,qa,dual,zero):
    return f"{'qa' if qa else 'stage'}{w}-{'double' if dual else 'single'}"+('-zero' if zero else '')

def run(root,op,case):
    env=dict(os.environ,AKITA_TREE_EDGE='reduced',AKITA_QA='scoresall',RAYON_NUM_THREADS='3',RUST_MIN_STACK='67108864')
    path=root/label(*case)
    path.mkdir(exist_ok=True)
    with (path/(op+'.log')).open('w') as f:
        p=subprocess.run([root/'reader','forest',op,path,*map(str,case)],env=env,stdout=f,stderr=f)
    assert p.returncode==0,(path,(path/(op+'.log')).read_text()[-540:])
    return path

if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    for case in cases():
        path=run(root,'write',case)
        print(path.name,(path/'ordinary').stat().st_size,flush=True)
