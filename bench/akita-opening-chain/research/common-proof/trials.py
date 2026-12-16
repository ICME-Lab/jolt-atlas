"""Williams orders, independent readers, byte attribution and malformed records."""
from pathlib import Path
import csv, hashlib, json, os, re, shutil, statistics, struct, subprocess, sys, time
binary,fixtures,out=map(lambda s:Path(s).resolve(),sys.argv[1:])
assert os.getenv('RAYON_NUM_THREADS')=='4' and 'AKITA_QA' not in os.environ
results=Path(__file__).resolve().parents[2]/'results'
cases=[(a,b) for a in ('r20','r20sink') for b in ('disclose','compact')]
keys='mask e q k v o w'.split()
tables={'compact':'pair.akita','disclose':'late.akita'}
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(v):
    h=hashlib.sha3_256()
    for b in (b'atlas/qwen3-g26/common-projection/v1',v):
        h.update(struct.pack('<Q',len(b)))
        h.update(b)
    return h.hexdigest()
def read(path):
    with (results/path).open() as f:return list(csv.DictReader(f))
def save(name,rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def audit():
    assert sha('pair.akita')=='7c7921538fd5e38fa3aa685788051a2df04780fa616381d517871b9967468ad6'
    assert sha('late.akita')=='d8d21472c41cf1b3c71e4d82dfb18268275acd0e4a74fe6b55fa716e7569cc42'
    records=read('common-quality/fixtures.csv')
    for tag,flag in [('r20','full'),('r20sink','sink128')]:
        rows=[r for r in records if r['mode']==tag]
        assert [r['name'] for r in rows]==keys
        for r in rows:
            f=fixtures/tag/r['name']
            assert sha(f)==r['sha256'] and f.stat().st_size==int(r['bytes'])
        assert sha(fixtures/tag/'e')=='06cf5d742eeced84c544adc7de9af9fc9edefeefb221c74fa3855df5ff94ec94'
        assert (fixtures/tag/'mask').read_bytes()==bytes(int(r['local']) for r in read('sink-quality/masks.csv') if r['mode']==flag)
    return sum(int(r['bytes']) for r in rows)

public=audit()
cols=dict(prove='setup read prepare precommit project histogram commit tree terminal linear opening warm io live slots blocks advice early late ranges reductions pcs packet',
          verify='setup read io project tree terminal linear opening warm')
def command(tag,mode,action):
    return [binary,action,fixtures/tag,digest(Path(tables[mode]).read_bytes()),
            digest((fixtures/tag/'e').read_bytes()),mode,digest((fixtures/tag/'mask').read_bytes())]
def run(tag,mode,i,j,action):
    start=time.monotonic()
    proc=subprocess.run(['/usr/bin/time','-l',*command(tag,mode,action)],capture_output=True,text=True)
    elapsed=time.monotonic()-start
    if proc.returncode:raise RuntimeError(proc.stderr[-2200:])
    peak=int(re.search(r'(\d+)\s+maximum resident set size',proc.stderr).group(1))
    label,*metrics=proc.stdout.strip().splitlines()[-1].split(',')
    assert label==action
    row=dict(mask=tag,variant=mode,trial=i,position=j,wall=elapsed,rss=peak,public=public)
    for k,v in zip(cols[action].split(),metrics,strict=True):
        row[k]=int(v) if v.isdecimal() else float(v)
    row['bound']=row['warm']+row['read']
    row['side_hash']=sha('side')
    row['proof_hash']=sha('packet')
    if action=='prove':
        compact=mode=='compact'
        assert row['packet']==Path('packet').stat().st_size==16+sum(row[k] for k in ('early','late','reductions','pcs'))
        assert row['advice']==Path('side').stat().st_size==(262144 if compact else 4*(28*1024**2+2*448*1024))
        assert row['early']==256*compact and row['late']==256
        assert (row['live'],row['slots'],row['blocks'])==((235110400,235143168,113) if tag=='r20' else (132235264,134217728,64))
        row['wire']=row['packet']+row['advice']
        row['joint']=row['wire']+row['public']
        row['after_prepare']=row['warm']-row['prepare']
        if i==3 and tag=='r20':
            for path in ['side','packet']:shutil.copyfile(path,mode+'-'+path)
    print(action,tag,mode,i,j,round(row['warm'],5),round(elapsed,5),peak,flush=True)
    return row

checks=[]
def negative(tag,mode,nrange):
    compact=mode=='compact'
    for path in ('side','packet'):shutil.copyfile(mode+'-'+path,path)
    expect=sha('side'),sha('packet')
    def reject(name,folder=fixtures/tag):
        cmd=command(tag,mode,'verify')
        cmd[2]=folder
        if name=='schedule':cmd[3]='0'*64
        proc=subprocess.run(cmd,text=True,capture_output=True)
        assert proc.returncode==1 and 'Error:' in proc.stderr and 'panicked' not in proc.stderr,(name,proc)
        reason=proc.stderr.split('Error:')[-1].strip().splitlines()[0][:160]
        checks.append(dict(mask=tag,variant=mode,fault=name,diagnostic=reason))
        save('tamper',checks)
        print(mode,name,reason,flush=True)
    def alter(path,offset,name,data=None,folder=fixtures/tag):
        with Path(path).open('r+b') as f:
            f.seek(offset)
            old=f.read(len(data) if data else 1)
            assert old
            f.seek(offset)
            f.write(data if data else bytes([old[0]^1]))
            f.flush()
            try:reject(name,folder)
            finally:
                f.seek(offset)
                f.write(old)
    reject('schedule')
    shadow=Path('mutant')
    shadow.mkdir(exist_ok=True)
    for k in keys:
        f=shadow/k
        if not f.is_symlink():f.symlink_to(fixtures/tag/k)
    for k in (keys if compact else ['o']):
        f=shadow/k
        assert f.is_symlink()
        f.unlink()
        try:
            shutil.copyfile(fixtures/tag/k,f)
            alter(f,0,'public_'+k,folder=shadow)
        finally:
            f.unlink(missing_ok=True)
            f.symlink_to(fixtures/tag/k)
    if compact:
        alter('side',0,'count_sum')
        x,y=struct.unpack_from('<II',Path('side').read_bytes())
        alter('side',0,'count_swap',struct.pack('<II',x-1,y+1))
    else:
        for name,offset in [('low',0),('high',2),('passing',28*1024**2*4),('preceding',28*1024**2*4+2),
                           ('shift',Path('side').stat().st_size-4)]:alter('side',offset,name)
    raw=Path('packet').read_bytes()
    frames=[]
    pos=0
    for _ in range(4):
        n=struct.unpack_from('<I',raw,pos)[0]
        frames.append(pos+4)
        pos+=4+n
    assert pos==len(raw)
    early,late,red,proof=frames
    alter('packet',0,'bad_size',b'\xff'*4)
    if compact:
        alter('packet',early,'noncanonical',b'\xff'*8)
        alter('packet',early,'early')
        alter('packet',red,'range_root')
        alter('packet',red+nrange-1,'slack_endpoint')
    alter('packet',late,'late')
    alter('packet',red+nrange,'cross')
    alter('packet',red+nrange+32,'gap_root')
    alter('packet',proof-4-(32 if compact else 16)-(25 if compact else 17)*32-1,'gap_endpoint')
    alter('packet',proof-4-(32 if compact else 16)-1,'linear_round')
    alter('packet',proof-4-(32 if compact else 16),'late_endpoint')
    if compact:alter('packet',proof-5,'early_endpoint')
    alter('packet',proof,'opening')
    try:
        Path('packet').write_bytes(raw+b'*')
        reject('trailing')
    finally:Path('packet').write_bytes(raw)
    assert expect==(sha('side'),sha('packet'))

def main():
    data={'prove':[],'verify':[]}
    for i in range(4):
        for j,k in enumerate([0,1,3,2]):
            tag,mode=cases[(i+k)%4]
            path=Path(f'check-{i}-{tag}-{mode}.json')
            if path.exists():w,r=json.loads(path.read_text())
            else:
                w=run(tag,mode,i,j,'prove')
                r=run(tag,mode,i,j,'verify')
                assert (w['proof_hash'],w['side_hash'])==(r['proof_hash'],r['side_hash'])
                path.write_text(json.dumps([w,r]))
            for label,item in [('prove',w),('verify',r)]:
                data[label].append(item)
                save(label,data[label])
    summary,ratios=[],[]
    for action,rows in data.items():
        for key in list(rows[0])[4:]:
            if key.endswith('hash'):continue
            values=[[r[key] for r in rows if (r['mask'],r['variant'])==c] for c in cases]
            for c,vs in zip(cases,values,strict=True):
                assert len(vs)==4
                summary.append(dict(action=action,mask=c[0],variant=c[1],metric=key,
                    median=statistics.median(vs),mean=statistics.mean(vs),minimum=min(vs),maximum=max(vs)))
            for name,a,b in [('full_over_short_disclose',0,2),('full_over_short_compact',1,3),
                             ('disclose_over_compact_full',0,1),('disclose_over_compact_short',2,3)]:
                if min(values[b])<=0:continue
                vs=[x/y for x,y in zip(values[a],values[b],strict=True)]
                ratios.append(dict(action=action,contrast=name,metric=key,median_ratio=statistics.median(vs),
                    ratio_medians=statistics.median(values[a])/statistics.median(values[b]),minimum=min(vs),maximum=max(vs)))
    save('summary',summary)
    save('ratios',ratios)
    for w in data['prove']:
        if w['trial']==3 and w['mask']=='r20':
            negative(w['mask'],w['variant'],w['ranges'])
            assert sha('packet')==w['proof_hash'] and sha('side')==w['side_hash']
    assert audit()==public
    print('passed',len(checks))

if __name__=='__main__':main()
