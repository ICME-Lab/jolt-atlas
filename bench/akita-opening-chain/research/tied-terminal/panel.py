"""Compare complete packets and independently check the reconstructed policy input."""
import csv, hashlib, os, re, shutil, struct, subprocess, sys
from pathlib import Path
ref=Path(__file__).resolve().parents[1]/'vocabulary-proof'
sys.path.insert(0,str(ref))
from policy import evaluate
if not __debug__: raise RuntimeError('enable assertions')
work,out=map(Path,sys.argv[1:])
exe=work/'build/target/release/vocabulary-proof'
base=work.parent/'vocabulary-proof'
reader=work/'reader'
(reader/'public').mkdir(parents=True,exist_ok=True)
assert not (reader/'private').exists()
def load(name):
    with (out.parent/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def save(name,rows):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
reg,=load('vocabulary-proof/registration')
for f in ['catalog','public/model']:
    for path in [work,reader]: shutil.copyfile(base/f,path/f)
if not (work/'private').exists():(work/'private').symlink_to(base/'private')
cat,pin=reg['catalog_sha3'],reg['model_sha3']
src=load('tied-terminal/sources')
orig={r['item']:r for r in load('vocabulary-proof/sources')}
support={(r['item'],r['scale']):r for r in load('star-opening/items') if r['arm']=='tied'}
checks={r['item']:r for r in load('connected-claim/items')}
names=['direct','dyadic']
fields='op setup model io query project layout product edges coefficients sumcheck rows opening warm live padded groups changes negative original'.split()
def sha(x):return hashlib.sha256(x).hexdigest()
def run(item,mode,arm,op,deny=False):
    proc=subprocess.run(['/usr/bin/time','-l',exe,op,cat,pin,str(mode),item,arm],
        cwd=reader if op=='verify' else work,text=True,capture_output=True)
    if deny:
        assert proc.returncode==1 and 'Error:' in proc.stderr,(op,proc.stderr[:500])
        return proc.stderr.split('Error:')[1].splitlines()[0].strip().strip('"')
    assert proc.returncode==0,(item,op,mode,arm,proc.stderr[:500])
    r=dict(zip(fields,proc.stdout.strip().splitlines()[-1].split(','),strict=True))
    assert r.pop('op')==op
    r['rss']=re.search(r'(\d+)  +maximum resident set size',proc.stderr)[1]
    r['wall']=re.search(r'([\d.]+) real\s+',proc.stderr)[1]
    r['centers'],r['slots'],r['plan'],r['form'],r['fold']=re.search(r'(?m)^join,(.*)$',proc.stderr)[1].split(',')
    r['terminal'],h=re.search(r'(?m)^terminal,(.*)$',proc.stderr)[1].split(',')
    old=(base/'public'/item).read_bytes()
    assert sha(old)==orig[item]['source_sha256']
    assert h==hashlib.sha3_256(struct.pack('<Q',len(old))+old).hexdigest()
    return r
def prove(row,mode,arm):
    item=row['item']
    data=(work/'public'/item).read_bytes()
    assert sha(data)==row['source_sha256']
    (reader/'public'/item).write_bytes(data)
    a=run(item,mode,arm,'prove')
    packet=work/'packet'
    wire=packet.read_bytes()
    shutil.move(packet,reader/'packet')
    b=run(item,mode,arm,'verify')
    counts=fields[14:]+['centers','slots']
    assert all(a[k]==b[k] for k in counts)
    g=support[item,['786432','524288'][mode]]
    assert int(g['edges'])==int(a['original'])+int(g['distinct_input'])
    assert a['slots']==g['padded_'+arm] and a['centers']==g['match' if arm=='stars' else 'edges']
    at=0;frames={}
    for key in 'commitment prefix mask tail histogram reduction opening'.split():
        size,=struct.unpack_from('<I',wire,at);at+=4
        frames[key]=wire[at:at+size];at+=size
    assert at==len(wire)
    result=evaluate((base/'public'/item).read_bytes(),frames['prefix'])
    for k in ['decisions_sha256','proposal_sha256']:assert result[k]==orig[item][k]
    assert result['first_or_end']==int(checks[item]['first_or_end'])
    assert result['mismatch']==int(checks[item]['policy_mismatch'])
    return dict(item=item,targets=row['targets'],mode=names[mode],arm=arm,
        **{k:a[k] for k in counts},**{side+'_'+k:v for side,r in [('author',a),('reader',b)] for k,v in r.items() if k not in counts},
        **{k+'_bytes':len(v) for k,v in frames.items()},wire=len(wire),
        evidence_sha256=sha(wire[:-len(frames['opening'])-len(frames['reduction'])-8]),
        packet_sha256=sha(wire),**result)
assert len(src)==len(orig)==64
path=out/'panel.csv'
records=load('tied-terminal/panel') if path.exists() else []
done={(r['item'],r['mode'],r['arm']) for r in records}
for j,row in enumerate(src):
    for m in (j%2,1-j%2):
        for arm in (['edges','stars'] if (j//2+m)%2==0 else ['stars','edges']):
            if (row['item'],names[m],arm) in done:continue
            entry=prove(row,m,arm)
            records.append(entry)
            with path.open('a') as f:
                w=csv.DictWriter(f,entry,lineterminator='\n')
                if len(records)==1:w.writeheader()
                w.writerow(entry)
            print(len(records),row['item'],m,arm,entry['author_warm'],flush=True)
assert len(records)==256
for item,m in support:
    e,t=[next(r for r in records if (r['item'],r['mode'],r['arm'])==(item,names[int(m=='524288')],k)) for k in ['edges','stars']]
    assert e['evidence_sha256']==t['evidence_sha256']
    assert int(e['reduction_bytes'])-int(t['reduction_bytes'])==32*(int(e['slots']).bit_length()-int(t['slots']).bit_length())
