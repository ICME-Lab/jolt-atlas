"""Compare the same full trace and verify each response without cache tables."""
import csv,hashlib,json,os,re,statistics,struct,subprocess,sys,time
from pathlib import Path
control,mixed,fixture,out=map(lambda x:Path(x).resolve(),sys.argv[1:])
assert os.environ['RAYON_NUM_THREADS']=='4' and 'AKITA_QA' not in os.environ
def sha(x):
    with Path(x).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(name,rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def read(name):
    with (out.parent/(name+'.csv')).open() as f:return list(csv.DictReader(f))
assert sha('late.akita')=='d8d21472c41cf1b3c71e4d82dfb18268275acd0e4a74fe6b55fa716e7569cc42'
files=[r for r in read('sink-quality/fixtures') if r['mode']=='full']
assert len(files)==6 and all(sha(fixture/r['name'])==r['sha256'] for r in files)
ref=next(x for x in read('sink-proof/prove') if x['mode']=='full')
modes=['paired','direct','flat','split']
def pin(m,f):
    h=hashlib.sha3_256()
    tag=b'two' if m==0 else b'mixed'
    for v in (b'atlas/research/qwen3-g26/public-attention/'+tag+b'-poles-17/v1',Path(f).read_bytes()):
        h.update(struct.pack('<Q',len(v)))
        h.update(v)
    return h.hexdigest()
def args(m,act):
    return [control if m==0 else mixed,act,fixture,pin(m,'late.akita'),pin(m,fixture/'e')]+(
           [str(m-1 if act=='prove' else 0)] if m else [])
fields=dict(prove='setup read prepare projection histogram commit tree terminal table opening warm io live slots blocks advice commitment reduction pcs packet',
            verify='setup read io projection tree terminal table opening warm')
def run(m,k,j,act):
    cmd=args(m,act)
    start=time.monotonic()
    a=subprocess.run(['/usr/bin/time','-l',*cmd],text=True,capture_output=True)
    elapsed=time.monotonic()-start
    if a.returncode:raise RuntimeError(a.stderr[-1500:])
    label,*data=a.stdout.strip().splitlines()[-1].split(',')
    assert label==act
    peak=int(re.search(r'(\d+)\s+maximum resident set size',a.stderr).group(1))
    row=dict(method=modes[m],trial=k,position=j,rss=peak,wall=elapsed)
    for f,v in zip(fields[act].split(),data,strict=True):row[f]=int(v) if v.isdecimal() else float(v)
    row.update(side_hash=sha('side'),proof_hash=sha('packet'))
    assert row['side_hash']==ref['side_hash']
    if not m:assert row['proof_hash']==ref['proof_hash']
    if act=='prove':
        assert [row[c] for c in ['live','slots','blocks','advice','reduction']]==[235110400,235143168,113,237633536,951312]
        assert row['packet']==Path('packet').stat().st_size==12+row['commitment']+row['reduction']+row['pcs']
    print(act,modes[m],k,round(row['warm'],4),round(row['tree'],4),flush=True)
    return row
data={'prove':[],'verify':[]}
for k in range(4):
    for j,u in enumerate([0,1,3,2]):
        m=(k+u)%4
        path=Path(f'run-{k}-{m}.json')
        if path.exists():w,r=json.loads(path.read_text())
        else:
            w,r=[run(m,k,j,label) for label in data]
            assert w['proof_hash']==r['proof_hash']
            path.write_text(json.dumps([w,r]))
        for name,row in zip(data,[w,r]):
            data[name].append(row)
            save(name,data[name])
summary=[]
for label,rows in data.items():
    assert len({r['proof_hash'] for r in rows if r['method']!='paired'})==1
    for field in list(rows[0])[3:-2]:
        col=[[x[field] for x in rows if x['method']==m] for m in modes]
        for i,values in enumerate(col):
            ratios=[x/y for x,y in zip(col[0],values) if y]
            summary.append(dict(action=label,metric=field,method=modes[i],median=statistics.median(values),
                mean=statistics.mean(values),low=min(values),high=max(values),
                speedup=statistics.median(ratios) if ratios else '',min_ratio=min(ratios,default=''),max_ratio=max(ratios,default='')))
save('summary',summary)
# The final treatment is mixed. Check one bit at each new reduction boundary.
buf=Path('packet').read_bytes()
assert sha('packet')==w['proof_hash'] and m==1
offset=8+int(w['commitment'])
size=16*(21*21+4*21+2)
faults=[]
try:
    for key,p in [('sibling',0),('weighted',size-16*(2*21+1)),('raw',size-16),('tail',951312-560-32),('table',951312-16),('opening',951312+4)]:
        v=bytearray(buf)
        v[offset+p]^=1
        Path('packet').write_bytes(v)
        x=subprocess.run(args(m,'verify'),capture_output=True,text=True)
        assert x.returncode==1 and 'Error:' in x.stderr and 'panicked' not in x.stderr
        faults.append(dict(fault=key,error=x.stderr.split('Error:')[-1].strip()[:128]))
        save('tamper',faults)
finally:
    Path('packet').write_bytes(buf)
assert sha('packet')==w['proof_hash']
print('passed',len(faults))
