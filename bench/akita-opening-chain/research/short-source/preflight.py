"""Prepare two registered statements. Check native arrays and independent reading."""
from pathlib import Path
import hashlib,csv,sys,os,struct,subprocess as sp
import numpy as np
d,out=map(lambda x:Path(x).resolve(),sys.argv[1:])
v=d.parent/'vocabulary-proof'
ref=out.parent/'vocabulary-proof'
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'vocabulary-proof'))
from policy import evaluate
exe=d/'mac/readout'
def sha(x):return hashlib.sha256(x).hexdigest()
def pin(parts):
    h=hashlib.sha3_256()
    for x in parts:h.update(struct.pack('<Q',len(x)));h.update(x)
    return h.hexdigest()
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def save(t):
    with (out/'local.csv').open('w') as f:
        w=csv.DictWriter(f,t[0],lineterminator='\n');w.writeheader();w.writerows(t)
def run(w,op,*args,ok=True):
    r=sp.run([exe,op,*args],cwd=w,capture_output=True,text=True)
    if ok and r.returncode:raise ValueError((op,r.stderr[-1350:]))
    if not ok:assert r.returncode and 'Error:' in r.stderr and 'panicked' not in r.stderr,r
    return r
def link(p,q):
    if p.is_symlink():assert p.resolve()==q.resolve()
    else:p.symlink_to(q)
raw=np.memmap(v/'private/W','<i2','r')
assert sha(raw)==rows(ref.parent/'vocabulary-blocks/weights.csv')[0]['embedding']
listed=bytearray()
for j in range(0,len(raw),1<<20):
    x=raw[j:j+(1<<20)].astype('i4')
    z=(x+128)//256
    assert x.min()>=-384 and x.max()<384 and np.array_equal(x.astype('i1')+256*z,x)
    for i in np.flatnonzero(z):listed.extend(struct.pack('<Ih',j+int(i),int(z[i])))
assert len(listed)==68400
tab=[]
for b in (8,10):
    w=d/str(b);r=w/'reader';r.mkdir(parents=True,exist_ok=True)
    os.environ.update(AKITA_WIDTH=str(b),AKITA_ROOT='3')
    for f in ['private','public']:link(w/f,v/f)
    for f in ['public','offsets','catalog']:link(r/f,w/f)
    assert not (r/'private').exists()
    cat=(d.parent/'width-catalog/layout'/f'W-0-0-{b}-pin.akita').read_bytes()
    (w/'catalog').write_bytes(cat)
    cp=pin([b'atlas/akita/once24/ordered-vocabulary/short/v1',cat])
    off=bytes(listed) if b==8 else b''
    (w/'offsets').write_bytes(off)
    receipt=run(w,'register',cp).stdout.strip().split(',')
    mp=receipt[0];assert len(mp)==64
    args=[cp,mp,'1','996']
    print('native control',b,flush=True)
    a=run(w,'prove',*args)
    assert 'packing,' in a.stderr and 'sparse,' in a.stderr
    packet=(w/'packet').read_bytes()
    (r/'packet').write_bytes(packet)
    assert run(r,'verify',*args).stdout.startswith('verify,')
    j=4+struct.unpack_from('<I',packet)[0]
    result=evaluate((w/'public/996').read_bytes(),packet[j+4:j+4+struct.unpack_from('<I',packet,j)[0]])
    assert result['mismatch']==0
    refi=next(t for t in rows(ref/'sources.csv') if t['item']=='996')
    assert all(result[k]==refi[k] for k in ['decisions_sha256','proposal_sha256'])
    attack=bytearray(listed)
    attack[4:6]=struct.pack('<h',-struct.unpack_from('<h',attack,4)[0])
    (w/'offsets').write_bytes(attack)
    try:
        bad=run(w,'register',cp,ok=False).stderr
        bad2=run(r,'verify',*args,ok=False).stderr
        assert ('reconstruction' if b==8 else 'point') in bad
        assert ('registered model' if b==8 else 'point') in bad2
    finally:(w/'offsets').write_bytes(off)
    (r/'packet').write_bytes(packet[:-1])
    run(r,'verify',*args,ok=False)
    (r/'packet').write_bytes(packet)
    t=dict(bits=b,item=996,mode='dyadic',catpin=cp,pin=mp,bytes=int(receipt[-1]),extra=len(off),
           points_sha256=sha(off),catalog_sha256=sha(cat),wire=len(packet),packet_sha256=sha(packet),
           decisions_sha256=result['decisions_sha256'],bad_register=1,bad_list=1,bad_packet=1)
    tab.append(t);save(tab)
    print('accepted',b,len(packet),t['packet_sha256'],flush=True)
