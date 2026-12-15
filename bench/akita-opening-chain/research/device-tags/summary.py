"""Verify I0213 receipts and I0214 roots, and aggregate matched samples."""
import csv, hashlib, json, math, sys, subprocess
from collections import defaultdict
from pathlib import Path
from statistics import median, mean
from cases import cases, price, masses, counts
sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'warp-grid'))
from arithmetic import E, encode

trial, out, reader = map(Path,sys.argv[1:])
out.mkdir(exist_ok=True)
for fn in ['samples.csv','device.json','resources.csv','checks.csv']:
    (out/fn).write_bytes((trial/fn).read_bytes())
def read(f):
    return list(csv.DictReader((out/(f+'.csv')).open()))
def save(f,rows):
    with (out/(f+'.csv')).open('w') as g:
        w=csv.DictWriter(g,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def power(a,n):
    v=E(1)
    while n:
        if n&1: v=v*a
        a=a*a
        n>>=1
    return v

info=json.loads((out/'device.json').read_text())
if (reader.parent/'device/grid.ptx').is_file():
    assert info['sha256']==hashlib.sha256((reader.parent/'device/grid.ptx').read_bytes()).hexdigest()
z=E(73471,991)
# At row zero both branches equal z. Even and odd columns are constant
# everywhere else, so an independent pair of products covers every bit.
even,odd=E(1),E(1)
for i in range(0,65536,2):
    even=even*(z-i)
    odd=odd*(z-(i+1))
dummy=power(z,32768)
roots=[]
for w in [1,2,4]:
    for section in ['qa','stage']:
        ms=masses(w,section)
        assert sum(ms)==(936 if section=='qa' else 228)<<20
        ref=encode([(even if (m//65536-1)>>j&1 else dummy)*(odd if j==0 else dummy)
                     for m in ms for j in range(32)])
        key=section+str(w)
        assert bytes.fromhex(info['roots'][key])==ref,key
        roots.append(dict(forest=key,panels=len(ms),total=sum(ms),roots=len(ref)//16,
            input_sha256=hashlib.sha256(b''.join(map(counts,ms))).hexdigest(),
            output_sha256=hashlib.sha256(ref).hexdigest()))
save('roots',roots)

with (out/'verified.csv').open('w') as f:
    subprocess.run([reader,out/'checks.csv'],stdout=f,check=True)
def key(r): return r['case'],int(r['target']),int(r['sample'])
checks=read('checks')
verified=read('verified')
assert len(checks)==len(verified)
valid={}
for r,v in zip(checks,verified):
    c,t,k=key(r)
    assert key(v)==key(r) and key(r) not in valid
    n,d,axes,sz,p,pole=cases[c]
    assert (int(r['job']),int(r['n']),int(r['loss']),int(r['pole']),int(r['bits']))==(
        list(cases).index(c),n,d,pole,price(d,t))
    fields=(65536*p if p else 65536+662) if p is not None else sz
    assert int(v['expanded'])==(fields if k==1 and t==120 else 0)
    valid[key(r)]=r
trials=max(k for c,t,k in valid)
goals=[100,116,120,124,128]
assert len(valid)==trials*len(cases)*len(goals)
times={}
for r in read('samples'):
    a=key(r)
    assert a not in times
    if a[1]:
        assert valid[a]['nonce']==r['nonce'] and valid[a]['bits']==r['bits']
    times[a]=r
assert len(times)==len(checks)+32*24
def stats(v):
    return dict(median_us=round(median(v),3),mean_us=round(mean(v),3),
        p90_us=round(sorted(v)[math.ceil(len(v)*.9)-1],3),max_us=round(max(v),3))
def us(c,t,k): return float(times[c,t,k]['device_us'])
forest=[]
for w in [1,2,4]:
    for section in ['qa','stage']:
        for mode in ['fromShort4','fromCount4','fromShort8','fromCount8']:
            c=f'{section}{w}-{mode}'
            b={int(times[c,0,k]['logical_B']) for k in range(1,33)}
            rows=len(masses(w,section))*65536
            assert b=={4*rows+16*(64*rows//int(mode[-1])-rows//2048)+(64*rows if 'Short' in mode else 0)}
            forest.append(dict(case=c,samples=32,logical_B=b.pop(),**stats([us(c,0,k) for k in range(1,33)])))
save('forest',forest)
def aggregate(group,t):
    bits=[price(cases[c][1],t) for c in group]
    work=sum(1<<b for b in bits if b)
    draws=sum(cases[c][0]+cases[c][5] for c in group)
    elapsed=[sum(us(c,t,k) for c in group) for k in range(1,trials+1)]
    real=[sum(int(valid[c,t,k]['nonce'])+1 for c,b in zip(group,bits) if b) for k in range(1,trials+1)]
    return dict(samples=trials,fields=draws,ideal_trials=work,observed_trials=round(mean(real),2),**stats(elapsed))
save('sites',[dict(case=c,target=t,bits=price(cases[c][1],t),**aggregate([c],t))
    for c in cases for t in goals])
profiles=[]
for w,g in [(1,1),(1,4),(2,1),(2,4),(4,1),(4,4),(4,7),(4,14),(4,28)]:
    for mode in ['arity','affine','short']:
        suffix={'arity':'','affine':'-a','short':'-t'}[mode]
        tags=[x+suffix for x in ['input','model','time','slots']]+[
              'count-t' if mode=='short' else f'count{w}'+suffix]
        shifts=[f'w{w}',f'g{g}']
        for t in goals:
            for section,group in [('tags',tags),('shifts',shifts),('all',tags+shifts)]:
                profiles.append(dict(shape=f'w{w}g{g}',mode=mode,part=section,target=t,**aggregate(group,t)))
save('profiles',profiles)
print('verified',len(verified),'writers',sum(int(v['writer']) for v in verified),
      'expanded',sum(int(v['expanded']) for v in verified),'plane roots',sum(r['roots'] for r in roots))
