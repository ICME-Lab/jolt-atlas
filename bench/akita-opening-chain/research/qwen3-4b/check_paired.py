"""Check continuous scores, two scalar schedules, cache identity and full-row counts."""
from pathlib import Path
import csv, hashlib, subprocess as sp, sys

reader,raw,dest = map(Path,sys.argv[1:4])
dest.mkdir(parents=True,exist_ok=True)
lengths=[1024,4096,8192,16384]
modes=['direct','forest','cache']


def trace(log):
    ans={}
    for line in log.read_text().splitlines():
        x=line.split()
        if not x or x[0] not in ['check','prefix'] or x[2:4]!=['4096','0']:
            continue
        key=(int(x[1]),0 if x[0]=='check' else int(x[4]))
        assert key not in ans
        ans[key]=x[4:] if x[0]=='check' else x[5:]
    return ans


def save(name,rows):
    with (dest/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


log=raw/'paired.log'
states=trace(log)
assert len(states)==148 and states==trace(dest.parent/'run106/long.log')
print("all leaders, sampled gaps and 144 initial panel layer states match")
for n in lengths:
    for ext in ['bin','ref']:
        assert (raw/f'forest-{n}.{ext}').read_bytes()==(raw/f'cache-{n}.{ext}').read_bytes()
print("all regenerated and stored tapes and references are identical")
with (dest/'paired.sha256').open('w') as f:
    for tag in modes:
        for n in lengths:
            for ext in ['bin','ref']:
                path=raw/f'{tag}-{n}.{ext}'
                print(hashlib.sha256(path.read_bytes()).hexdigest()+'  '+path.name,file=f)
r=sp.run([reader,raw,*sys.argv[4:]],capture_output=True,text=True)
(dest/'paired-reader.log').write_text(r.stdout+r.stderr)
print((dest/'paired-reader.log').read_text())
r.check_returncode()
seen={}
reject=0
for line in r.stdout.splitlines():
    x=line.split()
    if x[0]=='checked':seen[int(x[1]),x[2]]=list(map(float,x[3:]))
    if x[0]=='edits':
        assert int(x[3])==20
        reject+=20
assert len(seen)==12 and reject==240
prior={int(r['n']):r for r in csv.DictReader((dest.parent/'run117/cost.csv').open())
       if r['mass']=='4096'}
summaries=[]
counts=[]
rows=[]
for line in log.read_text().splitlines():
    x=line.split()
    if not x:continue
    if x[0]=='timing':
        n=int(x[1])
        assert x[2:6]==['4096','0','1','0']
        forward=int(x[6]),float(x[7]),float(x[8])
        total=[0,0,0]
        starts=len(counts)
    if x[0]=='rowcounts':
        assert int(x[1])==n and int(x[2])==len(counts)-starts
        active,runs,chunks=map(int,x[3:])
        assert runs<=chunks<=active
        total=[a+b for a,b in zip(total,[active,runs,chunks])]
        counts.append(dict(n=n,group=int(x[2]),active=active,runs=runs,chunks=chunks))
    if x[0]=='paired':
        m=x[2]
        assert int(x[1])==n and m in modes
        h,g,b,w,e,pitch,top,err,peak,reserved=map(int,x[3:])
        assert err==0 and h*g==1152 and h*n<=65536 and len(counts)-starts==g
        assert w==h*n*n//2 and e==h*n//2
        assert b==(g-1)//min(g,(2**31-1)//(w+e))+1
        d,c=w.bit_length()-1,e.bit_length()-1
        if m=='direct':
            assert pitch==d*d+c*c+2 and top==0
            old=prior[n]
            active,runs,chunks=total
            assert active==int(old['active'])
            # Earlier rectangles exclude the bottom band. Adding its sites
            # as individual records gives both comparisons equal coverage.
            r0=int(old['runs'])+int(old['tail'])
            c0=int(old['chunks'])+int(old['tail'])
            assert runs<=r0 and chunks<=c0
            summaries.append(dict(n=n,rows=1152*n,causal=g*(w+e),active=active,runs=runs,chunks=chunks,
                strict_runs=old['runs'],strict_chunks=old['chunks'],bottom=old['tail'],
                split_single_runs=r0,split_single_chunks=c0,runs_per_row=round(runs/(1152*n),5),
                chunks_per_row=round(chunks/(1152*n),5)))
        else:
            assert pitch==5+4*(2*d-4)+2*c and top==d*d+(c+3)**2-32
        row=dict(n=n,mode=m,heads=h,slabs=g,parts=b,causal=g*(w+e),forward_ms=forward[1],
            attention_ms=forward[2],forward_bytes=forward[0],peak_bytes=peak,reserved_device=reserved,
            histogram_bytes=b*2*131072*4,cache_bytes=34*(w+e) if m=='cache' else 0)
    if x[0]=='pairtime':
        assert int(x[1])==n and x[2]==m
        row[x[3]]=float(x[4])
    if x[0]=='pairbytes':
        assert int(x[1])==n and x[2]==m
        fields=3+pitch*g+top*((g+15)//16)
        t,audit=map(int,x[3:])
        assert t==16*fields and audit==16*(b+2*g+2)
        test=seen[n,m]
        assert test[:3]==[g,t,audit]
        work=sum(row[k] for k in ['reset','scores','histogram','digest','rescore','cells','upper',
                                  'lower_scores','trees'])
        checks=sum(row[k] for k in ['full_rows','table_test','endpoint_test'])
        row.update(reduction_ms=round(work,6),audit_ms=round(checks,6),bytes=t,oracle_bytes=audit,
                   reference_reader_ms=test[3])
        rows.append(row)
assert [(r['n'],r['mode']) for r in rows]==[(n,m) for n in lengths for m in modes]
save('causal',rows)
save('rowcounts',counts)
save('full-rows',summaries)
for r in rows:
    print(r['n'],r['mode'],round(r['reduction_ms'],2),r['bytes'],round(r['peak_bytes']/2**30,3))
for r in summaries:print('counts',*(r[k] for k in ['n','active','runs','chunks','runs_per_row']))
