"""Offline accounting and a slot-only handoff to the unmodified Akita verifier."""
from pathlib import Path
import csv,hashlib,json,shutil,struct,sys,tempfile
import joint as j
if not __debug__:raise RuntimeError("assertions required")

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check_client(exe,base,reg,pin,s,packet,expected):
    stmt,proof=j.parse(pin,s,packet,expected)
    with tempfile.TemporaryDirectory() as name:
        root=Path(name)
        (root/'results').mkdir()
        shutil.copyfile(reg,root/'results/registered.bin')
        shutil.copyfile(base/'model.akita',root/'model.akita')
        h=[]
        for row in csv.DictReader((base/'pieces.csv').open()):
            assert len(h)==int(row['first_slab'])
            h+=[int(row['rows'])]*int(row['slabs'])
        assert len(h)==381270 and sum(h)*1024==399676866560
        layout=struct.pack('<381952H',*(h+[0]*682))
        (root/'heights.bin').write_bytes(layout)
        assert j.H(j.old.TAG+j.H((base/'model.akita').read_bytes())+j.H(layout)+reg.read_bytes())==pin
        j.old.check(exe,root,pin,stmt,proof)
    print('accepted slot',s,len(packet),'external',len(expected),'session',stmt[:32].hex())

def audit(pub,pin,out):
    orig=pub.parents[1]/'maverick-products'
    ref=orig/'h100'
    assert pin.hex()==(ref/'pin.txt').read_text().strip()==(pub/'pin.txt').read_text().strip()
    for name in ['registered.bin','reuse.json']:assert (pub/name).read_bytes()==(ref/name).read_bytes()
    def load(path,key):return json.loads((path/(key+'.json')).read_text())
    get=lambda key:load(pub,key)
    manifest=lambda p:{n:h for h,n in map(str.split,(p/'inputs.sha256').read_text().splitlines())}
    a,b=manifest(orig/'restart'),manifest(pub)
    assert {k for k in a if a[k]!=b[k]}=={'trace.py','h100.py','dense.py','model.ptx'}
    assert b['reuse.json']==digest(ref/'reuse.json') and b['wsums.txt']==digest(ref/'wsums.txt')
    assert get('registration')['reused'] and get('source-audit')['shards']==load(ref,'source-audit')['shards']
    assert get('source-audit')['exponents_from']==b['wsums.txt']
    assert get('volume')['bytes']==232134674688 and get('volume')['blocks']==1155
    assert len(list(csv.DictReader((pub/'restore.csv').open())))==434
    traffic=get('traffic')
    for prefix,phase in [('shift-','shift'),('','inference')]:
        trace=get(prefix+'trace')
        rows=list(csv.DictReader((pub/(prefix+'layers.csv')).open()))
        assert [int(row['layer']) for row in rows]==list(range(48))
        for key in ['load_s','attention_s','feed_s']:
            assert abs(sum(float(row[key]) for row in rows)-trace[key])<1e-6
        for key in ['route_sha256','tokens','outputs','product_calls','compressed_bytes']:
            assert trace[key]==load(ref,'trace')[key]
        assert trace['compressed_bytes']==traffic[phase]['bytes']
    print('matched original registration, 5 shards, 24 tokens and route digest in both passes')
    assert 'register' not in traffic and 'prepare' not in traffic
    proof=get('opening')
    assert proof['terminal']==1248 and proof['anchors']==24 and proof['checked_columns']==373 and proof['checked_response']==52
    assert digest(pub/'proof.bin')==proof['proof_sha256'] and (pub/'proof.bin').stat().st_size==proof['proof_bytes']
    assert len(proof['scans'])>=1
    for stage,n in [('first',1),('second',len(proof['scans']))]:
        assert proof['compressed_by_pass'][stage]==traffic[stage]['bytes']==n*231537697280
        assert traffic[stage]['decodes']==n*373
    tr=get('transition')
    assert tr['sites']==59265515520 and tr['rotated_or_scaled']==7247757312
    assert tr['claims']==get('rounds')['anchors']
    origin=j.start(pin)
    state=j.group(origin,get('prefix')['inputs'])
    point=[]
    for rows in get('prefix')['rounds']:
        state=j.group(state,rows)
        point.append(j.r.draw(state))
    assert point==list(map(tuple,tr['point']))
    assert [j.multiplier0(origin,point),j.multiplier1(origin,tuple(point))]==list(map(tuple,tr['multiplier']))
    print('matched',tr['sites'],'low sites, 24 transitions, 1248 terminal inputs,',proof['proof_bytes'],'proof bytes')
    report=j.audit(pub)
    assert report==get('audit') and report['negative']==432
    print('matched',report['slots'],'packets, sizes',sorted(set(report['sizes'])),'rejected',report['negative'])
    for s,(packet,expected) in enumerate(j.build(pub)):
        if s in [0,23]:
            out.mkdir(exist_ok=True)
            (out/f'packet-{s}.bin').write_bytes(packet)
            (out/f'expected-{s}.bin').write_bytes(expected)
if __name__=='__main__':
    if sys.argv[1]=='audit':
        audit(Path(sys.argv[2]),bytes.fromhex(sys.argv[3]),Path(sys.argv[4]))
    else:
        exe,base,reg,pin,s,packet,expected=sys.argv[1:]
        check_client(Path(exe),Path(base),Path(reg),bytes.fromhex(pin),int(s),
                     Path(packet).read_bytes(),Path(expected).read_bytes())
