"""Cold process, common warm boundaries, independent public verification and tampering."""
import csv
import hashlib
import os
from pathlib import Path
import re
import shutil
import statistics
import struct
import subprocess
import sys
import time

binary,fixtures,output=map(lambda p:Path(p).resolve(),sys.argv[1:])
assert os.getenv('RAYON_NUM_THREADS')=='4'
assert 'AKITA_QA' not in os.environ
source=Path(__file__).resolve().parents[2]/'results'/'sink-quality'
pin='4e79bfe761ff8bd94dc85c08cca50e02aad6def39c4febf7029e97c956b1527a'
def digest(v):
    h=hashlib.sha3_256()
    for a in (b'atlas/research/qwen3-g26/public-attention/two-poles-17/v1',v):
        h.update(struct.pack('<Q',len(a)))
        h.update(a)
    return h.hexdigest()
def sha(f):
    with Path(f).open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def store(name,rows):
    with (output/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

assert digest(Path('late.akita').read_bytes())==pin==Path('pin').read_text().strip()
modes=['full','sink128']
table=(fixtures/'full'/'e').read_bytes()
assert hashlib.sha256(table[:65536*4]).hexdigest()=='62a84ab98a4619552983895fa92c22e6b79d7b6e2f46e0395bea4ce251510a8a'
assert table[65536*4:]==bytes(65536*4)
registered=digest(table)
keys='mask e q k v y'.split()
def audit():
    files=list(csv.DictReader((source/'fixtures.csv').open()))
    for tag in modes:
        rows=[r for r in files if r['mode']==tag]
        assert [r['name'] for r in rows]==keys
        for r in rows:
            f=fixtures/tag/r['name']
            assert sha(f)==r['sha256'] and f.stat().st_size==int(r['bytes'])
        assert (fixtures/tag/'e').read_bytes()==table
        assert (fixtures/tag/'mask').read_bytes()==bytes(int(r['local']) for r in csv.DictReader(
            (source/'masks.csv').open()) if r['mode']==tag)
    return sum(int(r['bytes']) for r in rows)

public_size=audit()
cols=dict(prove='setup read prepare projection histogram commit tree terminal table opening warm write live slots blocks advice commitment reductions pcs packet',
          verify='setup read wire projection tree terminal table opening warm')
def run(tag,action,round_no):
    begin=time.monotonic()
    result=subprocess.run(['/usr/bin/time','-l',binary,action,fixtures/tag,pin,registered],
                          capture_output=True,text=True)
    elapsed=time.monotonic()-begin
    if result.returncode!=0:raise RuntimeError(result.stderr[-2000:])
    t,*values=result.stdout.strip().splitlines()[-1].split(',')
    assert t==action
    peak=int(re.search(r'(\d+)\s+maximum resident set size',result.stderr).group(1))
    row=dict(mode=tag,trial=round_no,wall=elapsed,rss_bytes=peak,public=public_size)
    for k,v in zip(cols[action].split(),values,strict=True):
        row[k]=int(v) if v.isdecimal() else float(v)
    row['bound']=row['read']+row['warm']
    row['side_hash']=sha('side')
    row['proof_hash']=sha('packet')
    if action=='prove':
        assert row['packet']==Path('packet').stat().st_size==row['commitment']+row['reductions']+row['pcs']+12
        assert row['advice']==Path('side').stat().st_size==237633536
        assert (row['live'],row['slots'],row['blocks'])==(
           (235110400,448*1024*512+262144,113) if tag=='full' else (132235264,1<<27,64))
        row['wire']=row['packet']+row['advice']
        row['joint']=row['wire']+public_size
    print(t,tag,round_no,round(row['warm'],4),round(row['wall'],4),peak,flush=True)
    return row

def negative(tag):
    path=fixtures/tag
    checks=[]
    def reject(label,folder=path,trusted=pin):
        test=subprocess.run([binary,'verify',folder,trusted,registered],text=True,capture_output=True)
        assert test.returncode==1 and 'Error:' in test.stderr and 'panicked' not in test.stderr,(label,test)
        msg=test.stderr.split('Error:')[-1].strip().splitlines()[0][:165]
        checks.append(dict(mode=tag,fault=label,diagnostic=msg))
        store('tamper',checks)
        print(label,msg,flush=True)
    def alter(p,offset,label,replacement=None,folder=path):
        with Path(p).open('r+b') as f:
            f.seek(offset)
            x=f.read(len(replacement) if replacement else 1)
            assert x
            f.seek(offset)
            f.write(replacement if replacement else bytes([x[0]^1]))
            f.flush()
            try:reject(label,folder)
            finally:
                f.seek(offset)
                f.write(x)
    reject('schedule',trusted='0'*64)
    loc=Path('mutant')
    loc.mkdir(exist_ok=True)
    for k in keys:
        f=loc/k
        if not f.is_symlink():f.symlink_to(path/k)
    for k in ('q','k','v','y','mask','e'):
        f=loc/k
        assert f.is_symlink()
        f.unlink()
        try:
            shutil.copyfile(path/k,f)
            alter(f,0,'public_'+k,folder=loc)
        finally:
            f.unlink(missing_ok=True)
            f.symlink_to(path/k)
    alter('side',0,'invisible_winner',b'\xff\xff')
    alter('side',2,'mass_range',bytes(4))
    alter('side',6,'residual_range',b'\xff'*4)
    alter('side',6,'residual_low_bit')
    original=Path('packet').read_bytes()
    frames=[]
    pos=0
    for _ in range(3):
        n=struct.unpack_from('<I',original,pos)[0]
        frames.append(pos+4)
        pos+=4+n
    assert pos==len(original)
    alter('packet',0,'framing',b'\xff'*4)
    alter('packet',frames[0],'canonical_commitment',b'\xff'*8)
    alter('packet',frames[0],'commitment')
    alter('packet',frames[1],'fraction_root')
    alter('packet',frames[2]-5,'table_terminal')
    alter('packet',frames[2],'opening')
    try:
        Path('packet').write_bytes(original+b'x')
        reject('trailing')
    finally:Path('packet').write_bytes(original)
    return len(checks)

def main():
    trials=[]
    readers=[]
    # Four pairs give each treatment both order positions twice.
    for i in range(4):
        for tag in modes[::1 if i%2==0 else -1]:
            backup=Path(f'pair-{i}-{tag}.txt')
            if backup.exists():
                import json
                w,r=json.loads(backup.read_text())
            else:
                w=run(tag,'prove',i)
                r=run(tag,'verify',i)
                assert (w['side_hash'],w['proof_hash'])==(r['side_hash'],r['proof_hash'])
                import json
                backup.write_text(json.dumps([w,r]))
            trials.append(w)
            readers.append(r)
            store('prove',trials)
            store('verify',readers)
    summary=[]
    for action,rows in [('prove',trials),('verify',readers)]:
        for name in [k for k in rows[0] if k not in ['mode','trial','side_hash','proof_hash']]:
            full,mixed=[[r[name] for r in rows if r['mode']==tag] for tag in modes]
            med=statistics.median
            a,b=med(full),med(mixed)
            pair=[x/y for x,y in zip(full,mixed,strict=True) if y]
            summary.append(dict(action=action,metric=name,full=a,sink128=b,full_over_sink=a/b if b else '',
                            median_ratio=med(pair) if pair else '',min_ratio=min(pair,default=''),max_ratio=max(pair,default='')))
    store('summary',summary)
    assert sha('side')==trials[-1]['side_hash'] and sha('packet')==trials[-1]['proof_hash']
    checks=negative(trials[-1]['mode'])
    assert sha('side')==trials[-1]['side_hash'] and sha('packet')==trials[-1]['proof_hash']
    assert audit()==public_size
    print('passed',checks,flush=True)

if __name__=='__main__':main()
