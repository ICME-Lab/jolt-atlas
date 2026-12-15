"""Run the p1001 variants sequentially with one producer and one ordinary audit build."""
from pathlib import Path
import os, shutil, subprocess, sys, time

here=Path(__file__).resolve().parent
original=here.parent/'causal/compare.py'
controls='request hints bits registered model joint.akita qa'.split()
baseenv={k:v for k,v in os.environ.items() if not k.startswith('AKITA_')}

def settings(v,t):
    return dict(baseenv,RAYON_NUM_THREADS='4',RUST_MIN_STACK='67108864',AKITA_PANELS='prefix',
        AKITA_PUBLIC_SETUP='prefix',AKITA_QA='scoresall',AKITA_QA_READER='heads',AKITA_BASIS='shared',
        AKITA_DIGIT_READER='compare',AKITA_ATTN='host',AKITA_STATE='1',AKITA_PHASES='1',
        AKITA_TREE_EDGE='reduced',AKITA_SHIFT_WORK=f'joint-{t}',AKITA_SPLIT=v)

def variants():
    for g in [1,4,7]:
        for w in [1,2,4]:
            yield f'w{w}g{g}',120
    for g in [14,28]:
        yield f'w4g{g}',120
    for suffix in ['-a','-c','-t','-dt','-gt']:
        yield 'w4g4'+suffix,120
    for v in ['w1g1','w1g4','w2g4','w4g7','w4g14','w4g28']:
        yield v+'-dt',120
    for t in [100,116,124,125,126,127,128]:
        yield 'w4g4-dt',t

def read(cmd,folder,v,t,expect=True):
    r=subprocess.run([cmd,'verify','six','request'],cwd=folder,env=settings(v,t),
                     stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    accepted=b'accepted 1001 greedy prediction(s), 28 layers, 151936 candidates each' in r.stdout
    assert r.returncode>=0 and (r.returncode==0)==accepted==expect,(folder,v,t,r.returncode,r.stdout[-480:])
    if expect:
        assert b'verified 448 attention heads' in r.stdout and b'verified 57 normalized' in r.stdout
    return r.stdout

def prove(root,build,profiles,d,v,t,wrong=None):
    print(time.strftime('%FT%TZ',time.gmtime()),d.name,v,t,wrong or '',flush=True)
    (d/'keys').mkdir(parents=True)
    shutil.copyfile(profiles/(v.split('-')[0]+'-20.akita'),d/'keys/window-prefix-20.akita')
    env=settings(v,t)
    if v.endswith(('-gt','-twingt','-directgt')): env['AKITA_GAP_EXAMPLE']='zero'
    if wrong: env['AKITA_COUNT_EXAMPLE']=wrong
    with (d/'run.log').open('wb') as f:
        p=subprocess.run([sys.executable,'-B',original,build/'gpu/run',root,d,d/'results','scoresall','p1001'],
                         env=env,stdout=f,stderr=subprocess.STDOUT)
    if wrong:
        s=(d/'p1001/infer.log').read_text()
        tag='multiplicity table product' if wrong=='window' else 'qa weighted lookup'
        assert p.returncode and tag in s and 'count example '+wrong in s,s[-1150:]
        print(next(x for x in s.splitlines() if x.startswith('count example ')),tag,flush=True)
        return
    assert not p.returncode,(d,(d/'run.log').read_text()[-1200:])
    print((d/'run.log').read_text().strip(),flush=True)

def jobs(root,build,profiles,control,area):
    reader=build/'check/run'
    read(reader,control,'w1g1',120)
    for v,t in variants():
        case=f'{v}-{t}'
        d=area/case
        if not (d/'results/compare.csv').is_file():
            prove(root,build,profiles,d,v,t)
        pub=d/'p1001/public'
        for f in controls:
            if f=='qa' and v.endswith(('-gt','-twingt','-directgt')): continue
            assert (pub/f).read_bytes()==(control/f).read_bytes(),(case,f)
        if v=='w1g1':
            for f in pub.iterdir():
                assert (control/f.name).read_bytes()==f.read_bytes(),f.name
        events=read(reader,pub,v,t)
        (d/'events').write_bytes(events)
        if v.endswith(('-gt','-twingt','-directgt')):
            assert 'gap overlap marks 56' in (d/'p1001/infer.log').read_text()
    for w in ['window','slope']:
        d=area/('changed-'+w)
        if not d.exists(): prove(root,build,profiles,d,'w4g4-dt',120,w)
    # Each variant occurs once in each order position.
    order=['w1g1-dt','w1g4-dt','w4g4-dt']
    for i in range(3):
        for j,v in enumerate(order[i:]+order[:i]):
            d=area/f'rotation-{i+1}-{j+1}-{v}'
            if not (d/'results/compare.csv').exists(): prove(root,build,profiles,d,v,120)
            expected=area/f'{v}-120/p1001/public'
            for f in expected.iterdir():
                assert (d/'p1001/public'/f.name).read_bytes()==f.read_bytes(),f.name
    print('all trials complete',flush=True)

if __name__=='__main__':
    jobs(*[Path(v).resolve() for v in sys.argv[1:]])
