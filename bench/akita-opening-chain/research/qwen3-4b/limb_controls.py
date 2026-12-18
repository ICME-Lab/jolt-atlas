"""Check the original history, the two arithmetic arms and fresh early-limb changes."""
from pathlib import Path
import statistics
import subprocess as sp
import sys

reader,reg,request,reference,raw=map(Path,sys.argv[1:])
if not __debug__:
    raise RuntimeError('enable assertions')


def verify(p,ok):
    r=sp.run([reader,'check',reg,request,p],capture_output=True,text=True)
    last=r.stderr.splitlines()[-1]
    assert r.returncode==int(not ok) and last.startswith('verified ' if ok else 'rejected '),last
    return last


base=(reference/'packed-0.bin').read_bytes()
n=int.from_bytes(base[8:12],'little')
assert int.from_bytes(base[276:280],'little')>0
roots={base[12:268]}
for arm in ['control','fold','again','repeat']:
    for i in [0,1]:
        p=raw/f'{arm}-{i}.bin'
        assert p.read_bytes()==(reference/f'packed-{i}.bin').read_bytes()
        if not i:
            print(arm,verify(p,True))
    lines=(raw/(arm+'.log')).read_text().splitlines()
    times=[float(line.split()[2]) for line in lines if line.startswith('replay ')][2:]
    times.sort()
    assert len(times)==3
    print(arm,'last three history replays, sorted',*times,'median',statistics.median(times))
for j in range(53):
    p=raw/f'limbs-{j}.bin'
    b=p.read_bytes()
    assert b[:12]==base[:12] and b[268:n]==base[268:n]
    assert b[12:268] not in roots and b[n:]!=base[n:]
    roots.add(b[12:268])
    print('row 0 limb',j,verify(p,False))
print('distinct early roots',len(roots))
