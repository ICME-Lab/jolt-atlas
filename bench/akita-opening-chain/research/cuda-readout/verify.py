"""Validate complete digests against the external rotations and replay locally."""
import csv,hashlib,json,statistics as s,sys,subprocess as sp,struct
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'vocabulary-proof'))
from policy import evaluate
fixture,remote,local,exe,out=map(lambda x:Path(x).resolve(),sys.argv[1:6])
def sha(v):return hashlib.sha256(v).hexdigest()
def rows(d,k):
    with (d/(k+'.csv')).open() as f:return list(csv.DictReader(f))
def write(k,v):
    with (out/(k+'.csv')).open('w') as f:
        w=csv.DictWriter(f,v[0],lineterminator='\n')
        w.writeheader()
        w.writerows(v)
def pin(path):return (fixture/path).read_text().strip().split(',')[0]
ref={(r['item'],r['mode']):r for r in rows(local,'rotation')}
assert len(ref)==24
modes=['direct','dyadic','exact32','affine32','exact16','matched']
item='996'
packet=(remote/'packet').read_bytes()
assert sha(packet)==ref[item,'dyadic']['packet_sha256']
check=remote.parent/'mac-check'
check.mkdir(exist_ok=True)
for f in ('catalog','public'):
    if not (check/f).exists():(check/f).symlink_to(fixture/f)
assert not (check/'private').exists()
(check/'packet').write_bytes(packet)
a=sp.run([exe,'verify',pin('catpin'),pin('registered'),'1',item],cwd=check,text=True,capture_output=True,check=True)
assert a.stdout.startswith('verify,')
k=4+struct.unpack_from('<I',packet)[0]
policy=evaluate((fixture/'public'/item).read_bytes(),packet[k+4:k+4+struct.unpack_from('<I',packet,k)[0]])
assert not policy['mismatch']
assert next(r['decisions_sha256'] for r in rows(local,'sources') if r['item']==item)==policy['decisions_sha256']
receipt=dict(item=item,mode='dyadic',wire=len(packet),packet_sha256=sha(packet),native=True,**policy)
trials=rows(remote,'trials')
profiles=rows(remote,'profiles')
kernels=rows(remote,'kernels')
assert len(trials)==72 and len(profiles)==6
assert len({(r['item'],r['mode'],r['trial']) for r in trials})==72
assert {(r['item'],r['mode']) for r in profiles}=={('1245',m) for m in modes}
for r in trials+profiles:
    q=ref[r['item'],r['mode']]
    for k in 'targets packet_sha256 wire mismatch first_or_end live padded groups changes negative original'.split():assert r[k]==q[k],k
    assert 0<float(r['author_device_setup'])<=float(r['author_model'])
    assert 0<int(r['author_resident'])<int(r['author_peak_alloc'])
    assert float(r['author_opening'])<float(r['author_warm'])<float(r['author_wall'])
    assert int(r['author_launches'])>0
    if r in profiles:assert int(r['author_launches'])==sum(int(q['calls']) for q in kernels if q['mode']==r['mode'])
summary=[]
for (i,m),base in sorted(ref.items(),key=lambda x:(int(x[1]['targets']),modes.index(x[0][1]))):
    v=sorted([r for r in trials if (r['item'],r['mode'])==(i,m)],key=lambda r:r['trial'])
    assert [r['trial'] for r in v]==['0','1','2']
    a=dict(item=i,targets=base['targets'],mode=m,wire=base['wire'])
    for k in v[0]:
        if not k.startswith(('author_','reader_','policy_')):continue
        x=[float(q[k]) for q in v]
        if k.endswith(('rss','peak_alloc')):a[k]=int(max(x))
        elif k.endswith(('resident','launches','h2d','d2h')):
            assert min(x)==max(x)
            a[k]=int(x[0])
        else:a[k]=round(s.median(x),8)
    w=[float(q['author_warm']) for q in v]
    a['min']=min(w);a['max']=max(w)
    a['application']=round(s.median(t-float(r['author_opening']) for t,r in zip(w,v)),8)
    a['paired_to_direct']=round(s.median(t/float(next(u['author_warm'] for u in trials if u['item']==i and u['mode']=='direct' and u['trial']==r['trial'])) for t,r in zip(w,v)),7)
    summary.append(a)
    print(i,m,*(round(a[k],4) for k in ('author_warm','min','max','author_product','author_sumcheck','author_coefficients','author_opening','reader_warm','application','paired_to_direct')))
for m in modes:
    times={r['name']:float(r['milliseconds']) for r in kernels if r['mode']==m}
    print(m,round(sum(times.values()),4),[(k,round(v,4)) for k,v in sorted(times.items(),key=lambda x:-x[1])[:6]])
for name in ('trials','profiles','volume','kernels'):write(name,rows(remote,name))
machine=json.loads((remote/'machine.json').read_text())
assert 'H100' in machine['device']
(out/'machine.json').write_text(json.dumps(machine,indent=2)+'\n')
write('receipt',[receipt])
write('summary',summary)
print('all 78 complete packets checked, one also passed original reader')
