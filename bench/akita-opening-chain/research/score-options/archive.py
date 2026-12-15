"""Export exact public requests or verify the saved packets in isolated directories."""
import csv
from pathlib import Path
import hashlib
import os
import struct
import subprocess
import sys
import tarfile
import tempfile

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'causal'))
from portable import verify, sha

results = here.parents[1]/'results'
option = results/'score-options'
work = results/'guard-budget'
action = sys.argv[1]
assert action in ('export','read')
diagnostic = sys.argv[2]=='scheduled'
assert diagnostic or sys.argv[2]=='options'
root = work if diagnostic else option
export = action=='export'
arc = root/'public.tar.xz'
table = root/'public.csv'
fixed = {'model','registered','joint.akita'}
sent = {'request','hints','bits','reduction','products','state','qa','qa-products','state-opening'}
def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))

def price(label):
    if diagnostic:
        return {'AKITA_TREE_EDGE':'reduced', 'AKITA_SHIFT_WORK':'joint-'+label}
    e = {}
    if label in ('folded','folded120'):
        e['AKITA_COVER']='folded'
    if label in ('suffix','combo'):
        e['AKITA_TREE_SUFFIX']='16'
    if label in ('reduced','combo','all120','folded120','direct'):
        e['AKITA_TREE_EDGE']='direct' if label=='direct' else 'reduced'
    if label[-3:].isnumeric():
        e['AKITA_SHIFT_WORK']=('split-' if label=='split120' else 'joint-')+label[-3:]
    return e

def packets():
    variants = ['116','120','124','128'] if diagnostic else [
        'direct','reduced','suffix','combo','joint116','joint120','joint124','split120','all120','folded120','folded']
    for label in variants:
        path = root/label if label!='folded' else results/'folded-cover/one'
        for row in rows(path/'compare.csv'):
            yield label,row

def files(row):
    h = {'54':16,'216':18}.get(row['panel'],20)
    return sorted(fixed | sent | {f'state-{h}.akita'})

if export:
    data = {}
    manifest = []
    src = Path(sys.argv[3])
    for label,row in packets():
        folder = (src/('p'+label if diagnostic else label) if label!='folded' else Path(sys.argv[4]))/row['case']/'public'
        assert sorted(p.name for p in folder.iterdir())==files(row)
        for name in files(row):
            path=folder/name
            assert path.is_file() and not path.is_symlink()
            key=sha(path)
            if name in sent:
                assert key==row[name+'_sha256']
            manifest.append([label,row['case'],name,path.stat().st_size,key])
            data[key]=path
    with tarfile.open(arc,'x:xz',preset=3) as f:
        for key,path in sorted(data.items()):
            record=tarfile.TarInfo(key)
            record.size=path.stat().st_size
            with path.open('rb') as fsrc:
                f.addfile(record,fsrc)
    with table.open('x') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow('policy case file bytes sha256'.split())
        out.writerows(manifest)
    print(arc.name,arc.stat().st_size,len(manifest),len(data),sha(arc))
    sys.exit()

exe = Path(sys.argv[3]).resolve()
out = Path(sys.argv[4]) if len(sys.argv)>=5 else None
manifest = rows(table)
with tarfile.open(arc,'r:xz') as f:
    assert f.getnames()==sorted(set(r['sha256'] for r in manifest))
    data={}
    for info in f:
        assert info.isfile() and 0<info.size<2**20
        v=f.extractfile(info).read()
        assert hashlib.sha256(v).hexdigest()==info.name
        data[info.name]=v

def uleb(value):
    return bytes([value]) if value<128 else bytes([128 | value%128])+uleb(value>>7)

bad=[]
summary=[]
for label,row in packets():
    case=row['case']
    keep=[r for r in manifest if r['policy']==label and r['case']==case]
    assert sorted(r['file'] for r in keep)==files(row)
    clean={k:v for k,v in os.environ.items() if not k.startswith('AKITA_')}
    for k in list(os.environ):
        if k.startswith('AKITA_'):
            del os.environ[k]
    env = dict(clean, AKITA_PANELS=row['panel'], AKITA_ATTN='host', AKITA_STATE='1', AKITA_BASIS='shared',
               AKITA_QA='scoresall', RAYON_NUM_THREADS='4', RUST_MIN_STACK='67108864',
               AKITA_PUBLIC_SETUP='prefix', AKITA_DIGIT_READER='compare', AKITA_QA_READER='heads', **price(label))
    os.environ.update(env)
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        for r in keep:
            b=data[r['sha256']]
            assert len(b)==int(r['bytes'])
            (folder/r['file']).write_bytes(b)
        result = verify(exe,folder,row,'scoresall')
        summary.append([label,case,row['packet_B'],result[4],18])
        if out is None:
            continue
        def reject(change, file=None, replace=None, flags=None):
            if file:
                p=folder/file
                src=p.read_bytes()
                dst=replace(src)
                assert src!=dst
                p.write_bytes(dst)
            p1=subprocess.run([exe,'verify','six','request'],cwd=folder,env=flags or env,
                              capture_output=True,text=True)
            if file:
                p.write_bytes(src)
            assert p1.returncode==1 and 'accepted ' not in p1.stdout and 'panicked' not in p1.stderr, (
                label,case,change,p1.returncode,p1.stderr[-360:])
            failure=p1.stderr.splitlines()[-1]
            assert failure.startswith('Error:'), failure
            bad.append([label,case,change,file or '',failure[:100]])
        def flip(s,j):
            return s[:j]+bytes([s[j]^1])+s[j+1:]
        def sub(s,j,x):
            return s[:j]+x+s[j+len(x):]
        reject('final token','request',lambda b:flip(b,len(b)-4))
        reject('trailing opening byte','state-opening',lambda b:b+b'\x00')
        reject('changed opening','state-opening',lambda b:flip(b,len(b)//2))
        if case in ('p1001','pmax'):
            reject('different edge convention',flags=dict(env,AKITA_TREE_EDGE='direct' if env.get('AKITA_TREE_EDGE')!='direct' else 'reduced'))
        if label in ('suffix','combo'):
            reject('no pooled suffix',flags={k:v for k,v in env.items() if k!='AKITA_TREE_SUFFIX'})
        if label in ('all120','folded120','combo','120','128'):
            for file in ('registered','bits','state','qa','products','qa-products','reduction'):
                reject('last byte '+file,file,lambda b:flip(b,len(b)-1))
        if 'AKITA_COVER' in env:
            reject('no cover reduction',flags={k:v for k,v in env.items() if k!='AKITA_COVER'})
            raw=(folder/'hints').read_bytes()
            assert len(raw)==11910
            owners=struct.unpack_from('<1001H',raw)
            a,b=[i for i,v in enumerate(owners) if i==v][:2]
            reject('owner cycle','hints',lambda v:sub(sub(v,a*2,struct.pack('<H',b)),b*2,struct.pack('<H',a)))
            reject('owner past end','hints',lambda v:sub(v,0,struct.pack('<H',1001)))
            reject('raw winner','hints',lambda v:flip(v,2002))
            for off,x,tag in [(6006,-1,'negative norm'),(6006,2**56+1,'large norm'),(9446,-2**63,'cross minimum'),
                              (9446,2**56+1,'large cross')]:
                reject(tag,'hints',lambda v:sub(v,off,struct.pack('<q',x)))
            reject('truncated hint','hints',lambda v:v[:-1])
            reject('trailing hint','hints',lambda v:v+b'\0')
        if 'AKITA_SHIFT_WORK' in env:
            alt='joint-119' if label[-3:]=='120' else 'joint-120'
            reject('different price',flags=dict(env,AKITA_SHIFT_WORK=alt))
            checks=[r for r in rows(root/'nonces.csv') if r['policy']==label and r['case']==case]
            if diagnostic:
                checks=list({r['file']:r for r in checks}.values()) + [r for r in checks if r['stage'] in ('early','lookup')]
                checks=list({(r['file'],r['offset']):r for r in checks}.values())
            assert checks
            for r in checks:
                file=r['file']
                start,length,w,val=[int(r[k]) for k in ('offset','length','work_bits','nonce')]
                old=uleb(val)
                assert (folder/file).read_bytes()[start:start+length]==old
                for tag,new in [('long',old[:-1]+bytes([old[-1]|128,0])),('width',uleb(1<<(w+7))),('omit',b''),('flip',uleb(val^1))]:
                    reject(f"{r['stage']} {start} {tag}",file,lambda b:b[:start]+new+b[start+length:])
        for r in keep:
            assert sha(folder/r['file'])==r['sha256']
        print(label,case,'cumulative rejections',len(bad),flush=True)
if out is not None:
    out.mkdir(parents=True,exist_ok=True)
    for name,header,items in [('reject','policy case change file failure',bad),('valid','policy case proof_B result group_rejections',summary)]:
        with (out/(name+'.csv')).open('x') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow(header.split())
            w.writerows(items)
print(len(summary),'verified',len(bad),'changed packets rejected')
