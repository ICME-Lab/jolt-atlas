"""Cross-schedule, externally pinned checks and paired rotations."""
import csv,json,hashlib,statistics as st,subprocess as sp,os,sys,struct
from pathlib import Path
d,src,out=map(lambda p:Path(p).resolve(),sys.argv[1:])
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'vocabulary-proof'))
from policy import evaluate
def sha(buf):return hashlib.sha256(buf).hexdigest()
def read(folder,k):
    with (folder/(k+'.csv')).open() as f:return list(csv.DictReader(f))
def save(k,a):
    with (out/(k+'.csv')).open('w') as f:
        w=csv.DictWriter(f,a[0],lineterminator='\n');w.writeheader();w.writerows(a)
info=json.loads((src/'machine.json').read_bytes())
assert info['bundle_manifest']==sha((d/'inputs.sha256').read_bytes())
assert info['executable']==sha((d/'build/readout').read_bytes())
assert info['ptx']==sha((d/'build/grid.ptx').read_bytes())
(out/'machine.json').write_bytes((src/'machine.json').read_bytes())
ref={(x['item'],x['mode']):x for x in read(out.parent/'vocabulary-proof','rotation')}
local={x['bits']:x for x in read(out,'local')}
vol=read(src,'volume')
assert len(vol)==1 and vol[0]['first_fill']=='0' and vol[0]['sha256']==read(out.parent/'vocabulary-blocks','weights')[0]['embedding']
audit=read(src,'audit')
trials=read(src,'trials')
assert len(audit)==3 and len(trials)==72 and {x['bits'] for x in audit}=={'8','10','12'}
seen={}
for x in audit+trials:
    i,m,b=x['item'],x['mode'],x['bits']
    q=ref[i,m]
    for k in 'targets mismatch first_or_end live padded groups changes negative original'.split():assert x[k]==q[k]
    if b=='12' or x['setting']=='3':
        r=q if b=='12' else local[b]
        assert all(r[k]==x[k] for k in ('wire','packet_sha256'))
    assert seen.setdefault((b,i,m),x['packet_sha256'])==x['packet_sha256']
    assert x['author_packing_parameter']=={'8':'1','10':'2','12':'3'}[b]
    assert x['author_sparse_parameter']==('51' if b=='10' else '31')
    assert all(int(x['author_'+k+'_calls'])>=1 for k in ('packing','sparse'))
    assert 0<float(x['author_sparse_s'])+float(x['author_packing_s'])<=float(x['author_opening'])<float(x['author_warm'])<float(x['author_wall'])
    assert 0<float(x['author_device_setup'])<=float(x['author_model'])
    assert 0<int(x['author_resident'])<int(x['author_peak_alloc'])
records=[]
for x in audit:
    b=x['bits']
    assert (x['item'],x['mode'],x['setting'])==('996','dyadic','3')
    packet=(src/('packet'+b)).read_bytes()
    assert sha(packet)==x['packet_sha256']
    ctrl=b=='12'
    w=d.parent/'vocabulary-proof' if ctrl else d/b
    p=src.parent/('reader'+b);p.mkdir(exist_ok=True)
    for k in (['public','catalog'] if ctrl else ['public','catalog','offsets']):
        if not (p/k).exists():(p/k).symlink_to(w/k)
        assert (p/k).resolve()==(w/k).resolve()
    assert not (p/'private').exists()
    (p/'packet').write_bytes(packet)
    exe=d.parent/'split-opening/mac/readout' if ctrl else d/'mac/readout'
    os.environ.update(AKITA_WIDTH=b,AKITA_ROOT='0')
    pins=[(w/f).read_text().strip().split(',')[0] for f in ('catpin','registered')] if ctrl else [local[b][f] for f in ('catpin','pin')]
    a=sp.run([exe,'verify',*pins,'1','996'],cwd=p,capture_output=True,check=True)
    assert a.stdout.startswith(b'verify,')
    j=4+struct.unpack_from('<I',packet)[0]
    u=evaluate((p/'public/996').read_bytes(),packet[j+4:j+4+struct.unpack_from('<I',packet,j)[0]])
    assert u['decisions_sha256']==local['8']['decisions_sha256'] and u['mismatch']==0
    records.append(dict(bits=b,wire=len(packet),packet_sha256=sha(packet),verified=1,decisions_sha256=u['decisions_sha256']))
for k,v in [('receipt',records),('volume',vol),('audit',audit),('trials',trials)]:save(k,v)
summary=[]
def med(v):return round(st.median(v),9)
for i,m in [('525','direct'),('525','dyadic'),('1245','direct'),('1245','dyadic')]:
    groups={b:sorted([t for t in trials if (t['bits'],t['item'],t['mode'])==(b,i,m)],key=lambda x:x['trial']) for b in ('12','10','8')}
    assert len({tuple(a['position'] for a in v) for v in zip(*groups.values(),strict=True)})==6
    for b,v in groups.items():
        assert [int(q['trial']) for q in v]==list(range(6)) and sorted(q['position'] for q in v)==list('001122')
        assert {q['setting'] for q in v}=={'2'}
        t=dict(item=i,mode=m,bits=b,targets=v[0]['targets'],wire=v[0]['wire'])
        for k in 'setup model query project layout product edges coefficients sumcheck rows opening packing_s sparse_s warm wall device_setup'.split():
            t[k]=med([float(q['author_'+k]) for q in v])
        for k in 'reader_wall reader_warm policy_s'.split():t[k]=med([float(q[k]) for q in v])
        for k in 'peak_alloc rss h2d d2h'.split():t[k]=max(int(q['author_'+k]) for q in v)
        for k in ('warm','opening','wall'):
            a='author_'+k
            ratio=[float(y[a])/float(x[a]) for y,x in zip(groups['12'],v)]
            t[k+'_speedup']=med(ratio);t[k+'_wins']=sum(x>1 for x in ratio)
            t[k+'_min']=round(min(float(x[a]) for x in v),9)
            t[k+'_max']=round(max(float(x[a]) for x in v),9)
        t['remaining']=med([float(q['author_opening'])-float(q['author_packing_s'])-float(q['author_sparse_s']) for q in v])
        print(i,m,b,*(t[k] for k in ['wire','warm','opening','reader_warm','warm_speedup','warm_wins','wall_speedup']))
        summary.append(t)
save('summary',summary)
