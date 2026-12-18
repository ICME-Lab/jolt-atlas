"""Compare all shorter leaders and audit digests, count query and key blocks separately."""
import csv, hashlib, lzma, sys
from pathlib import Path
from statistics import median

folder=Path(sys.argv[1])
prior=folder.parent/'run103'
ref={(int(x['mass']),int(x['length'])):x for x in csv.DictReader((prior/'checks.csv').open())}
sites={(int(x['mass']),int(x['panel'])):x for x in csv.DictReader((prior/'panels.csv').open())
       if int(x['length'])==16384}
old={(int(n),int(m),int(l)):key for line in (prior/'long.log').read_text().splitlines()
     if line.startswith('prefix ') for _,n,m,l,key in [line.split()]}
first=hashlib.sha256(lzma.decompress((prior.parent/'run102/exact-0.bin.rows.xz').read_bytes())).hexdigest()

times={}
hashes={}
prefix=set()
samples=set()
groups={}
for line in (folder/'long.log').read_text().splitlines():
    fields=line.split()
    if fields[0]=='groups':
        m,b=map(int,fields[1:3])
        c=list(map(int,fields[3:]))
        assert len(c)==14 and c[0]==c[1]
        assert c[0]==int(sites[m,b]['sites'])-int(sites[m,b]['both_zero'])
        for j in range(1,6):
            for q in [0,1]:
                assert c[2*j+q]<=c[2*j+q-2]<=2*c[2*j+q]
        groups[m,b]=c
    if fields[0] not in ('timing','prefix','check'):continue
    n,m,r=map(int,fields[1:4])
    if fields[0]=='prefix':
        l=int(fields[4])
        assert old[n,m,l]==fields[5]
        prefix.add((n,m,r,l))
    elif fields[0]=='timing':
        mode,err,peak=map(int,fields[4:7])
        assert not err,(n,m,r,err)
        forward,att,logit=map(float,fields[7:])
        times[n,m,r]=dict(n=n,m=m,rep=r,mode=mode,bytes=peak,forward_ms=forward,
                          attention_ms=att,readout_ms=logit)
    else:
        ids,sample,full=fields[4:]
        assert ids==ref[m,n]['ids_sha'] and sample==ref[m,n]['gaps_sha']
        if n==1024 and m==4096:assert full==first
        assert hashes.setdefault((n,m),full)==full
        samples.add((n,m,r))
assert set(times)==samples and len(times)==26 and len(prefix)==576 and len(groups)==32

def write(name,rows):
    with (folder/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
write('trials',list(times.values()))
blocks=[]
summary=[]
for m in (4096,32768):
    for n in [1024,4096,8192,16384]:
        for mode in (0,1):
            v=[x for x in times.values() if (x['n'],x['m'],x['mode'])==(n,m,mode)]
            assert len(v)==(2 if m==4096 else 1)
            row=dict(n=n,m=m,mode=mode,trials=len(v),full_rows_sha=hashes[n,m])
            for k in ['bytes','forward_ms','attention_ms','readout_ms']:
                row[k]=median(x[k] for x in v)
            summary.append(row)
            print(m,n,mode,'%.2f %.2f %.3f'%(row['forward_ms'],row['attention_ms'],row['bytes']/2**30))
        c=[sum(groups[m,b][j] for b in range(1,1+n//1024)) for j in range(14)]
        cells=1152*n*(n+1)//2
        for j in range(6):
            w=1<<j
            row=dict(mass=m,n=n,width=w,cells=cells,active=c[0],key_blocks=c[2*j],query_blocks=c[2*j+1],
                     key_paid=c[2*j]*w/cells,query_paid=c[2*j+1]*w/cells,
                     mean_candidates=c[12]/(1152*n),fallback=c[13]/(1152*n))
            blocks.append(row)
        print('width 4,8,16,32',' '.join('K%.3f/Q%.3f'%(x['key_paid'],x['query_paid']) for x in blocks[-4:]),
              'candidates %.1f fallback %.5f'%(row['mean_candidates'],row['fallback']))
write('summary',summary)
write('groups',blocks)
