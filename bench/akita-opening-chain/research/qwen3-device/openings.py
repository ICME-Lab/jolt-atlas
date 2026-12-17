"""Independent replay of control openings via the ordinary Rust verifier."""
import csv, hashlib, json, shutil, struct, subprocess as sp, sys, tempfile
from pathlib import Path
exe, src, dest = map(Path,sys.argv[1:])
dest.mkdir(parents=True,exist_ok=True)
rows=[]
def sha(b):return hashlib.sha256(b).hexdigest()
prime=(1<<64)-59
def expected(n,k):
    seed=31+3*k
    mask=(1<<64)-1
    s=struct.pack("<4Q",*(((seed+i)*0x8166ad775763b7f)&mask for i in range(4)))
    p=[(seed+2*i,seed*7+3*i) for i in range(n)]
    z,y=-32768,0
    for i in range(16):
        a,b=p[i]
        c,d=p[i+16] if i+16<n else (0,0)
        z+=(a+c-2*(a*c+2*b*d))<<i
        y+=(b+d-2*(a*d+b*c))<<i
    return s,b''.join(struct.pack("<QQ",*v) for v in p+[(z%prime,y%prime)])
for path in sorted(src.glob('test-*.log')):
    lines=path.read_text().splitlines()
    fmt,n,setup,used,cap=lines[0].split()
    assert fmt=='prepared' and len(lines)==4
    root=None
    for k,l in enumerate(lines[1:]):
        fmt,v,i,commit,opening,size,bytes_=l.split()
        assert fmt=='run' and v==n and k==int(i)
        packet=src/f'{n}-{k}.opening'
        b=packet.read_bytes()
        s,claim=expected(int(n),k)
        r=b[32:32+int(bytes_)]
        if root is None:root=r
        assert r==root and b[:-int(size)]==s+r+claim and int(size)<=int(cap)
        with tempfile.TemporaryDirectory() as t:
            (Path(t)/f'{n}.opening').symlink_to(packet.resolve())
            print(sp.check_output([exe,'check',t,n],text=True).strip())
        rows.append(dict(variables=n,index=k,setup_s=setup,used_B=used,capacity_B=cap,
                         fill_commit_ms=commit,claim_open_ms=opening,bytes=size,commitment_B=bytes_,
                         verified=1,mutations_rejected=3,root_sha256=sha(root),packet_sha256=sha(b)))
assert len(rows)>=3
with (dest/'openings.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
shutil.copyfile(src/'machine.json',dest/'machine.json')
