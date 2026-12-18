"""Replay every conditional proof and check the full-height reference against run 106."""
from pathlib import Path
import csv,hashlib,subprocess as sp,sys

tool,raw,base=map(Path,sys.argv[1:])
dest=base
nlist=[1024,4096,8192,16384]
inputs={}
def parse(path,trial):
    data={}
    for row in path.read_text().splitlines():
        x=row.split()
        if not x or x[0] not in ['check','prefix']:continue
        if x[2]!='4096' or int(x[3])!=trial:continue
        k=(int(x[1]),0 if x[0]=='check' else int(x[4]))
        data[k]=x[4:] if x[0]=='check' else x[5:]
    return data
matches=parse(raw/'long.log',0)
assert len(matches)==4*37 and matches==parse(base.parent/'run106/long.log',0)
print('all leader IDs, gap fingerprints and 144 layer states agree')
r=sp.run([tool,raw],text=True,capture_output=True)
(dest/'reader.log').write_text(r.stdout+r.stderr)
print((dest/'reader.log').read_text())
r.check_returncode()
verified={}
for line in r.stdout.splitlines():
    x=line.split()
    if x[0]=='checked':
        verified[int(x[1])]=list(map(float,x[2:]))
    if x[0]=='edits':assert x[2]=='18'
rows=[]
for line in (raw/'long.log').read_text().splitlines():
    x=line.split()
    if not x:continue
    if x[0]=='timing':
        assert x[3:6]==['0','1','0']
        n=int(x[1])
        row=dict(n=n,forward_ms=float(x[7]),causal=n*(n+1)//2*1152,forward_bytes=int(x[6]))
    if x[0]=='slabs':
        assert n==int(x[1]) and x[8]=='0'
        heads,slabs,width,diag,pitch,tail,err,arena,dev=map(int,x[2:])
        assert slabs*heads==1152 and slabs*width==n*n//2*1152
        assert diag==1<<(n*576-1).bit_length()
        fd=lambda span:(span.bit_length()-1)**2+2*(span.bit_length()-1)+3
        k=(slabs-1).bit_length()
        assert pitch==4+k*(2*(width.bit_length()-1)-k+2) and tail==fd(diag)
        row.update(peak_bytes=arena,reserved_device=dev,slabs=slabs+1,
                   signed_live=131072*4*(1<<k))
    if x[0]=='slabtime':
        assert n==int(x[1])
        row[x[2]]=float(x[3])
    if x[0]=='tape':
        assert n==int(x[1])
        t=int(x[2])
        assert t==(3+fd(width)+pitch*slabs+tail)*16
        assert verified[n][:3]==[slabs+1,t,int(x[3])]
        work=sum(row[k] for k in ('reset','scores','bins','digest','rescore','cells','upper','third','trees'))
        audit=sum(row[k] for k in ('forward_test','table_test','endpoint_test'))
        row.update(reduction_ms=round(work,5),audit_ms=round(audit,5),bytes=t,oracle_bytes=int(x[3]),
                   reference_reader_ms=verified[n][3])
        rows.append(row)
assert [r['n'] for r in rows]==nlist
with (dest/'causal.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(*(r[k] for k in ['n','forward_ms','reduction_ms','trees','audit_ms','bytes']),
          round(r['peak_bytes']/2**30,3))
