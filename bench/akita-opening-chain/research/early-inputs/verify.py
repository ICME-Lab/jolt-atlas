"""Independent CPU verification. Only the archive audit handles peer data."""
from pathlib import Path
import csv,hashlib,json,shutil,struct,sys,tempfile,time
import early as m
from early import j,low,read
if not __debug__:raise RuntimeError('assertions required')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def flip(raw,i):
    b=bytearray(raw)
    b[i]^=1
    return bytes(b)
def mutations(pin,s,packet,side):
    bad=0
    def reject(p=packet,e=side,u=s,b=pin):
        nonlocal bad
        try:m.parse(b,u,p,e)
        except AssertionError:
            bad+=1
            return
        raise AssertionError('accepted mutation')
    h=j.path_bytes(s)
    unit=16+low.total(20)-32+7*32
    q=4+48*unit+sum(h+(14+m.bits(l))*(32+h) for l in range(49))
    for i in (0,4,20,4+16+low.total(20)-32,4+unit,4+unit+h,4+unit+h+14*(h+32),q-1,q,q+h,q+h+32,q+h+14*(32+h),
              q+2*h+14*(32+h),m.size(s)-373*16-1,m.size(s)-1):
        reject(p=flip(packet,i))
    for i in (0,32,64,47*80+64,48*80,48*80+16,48*80+32,48*80+16*10,48*80+16*12,len(side)-1):
        reject(e=flip(side,i))
    reject(p=packet[:-1])
    reject(p=packet+b'x')
    reject(e=side[:-1])
    reject(p=packet[:4]+struct.pack('<Q',low.P)+packet[12:])
    reject(u=(s+1)%24)
    reject(b=flip(pin,0))
    reject(e=side[80:160]+side[:80]+side[160:])
    return bad
def client(exe,params,reg,pin,s,packet,side,l,hist):
    # The one available count file is verified. Other pairs of roots remain trusted.
    files=[None]*48
    files[l]=hist
    statement,proof=m.parse(pin,s,packet,side,files)
    files[l]=flip(hist,0)
    try:m.parse(pin,s,packet,side,files)
    except AssertionError:pass
    else:raise AssertionError('accepted counts')
    with tempfile.TemporaryDirectory() as work:
        root=Path(work)
        (root/'results').mkdir()
        shutil.copyfile(reg,root/'results/registered.bin')
        shutil.copyfile(params/'model.akita',root/'model.akita')
        heights=[]
        for row in csv.DictReader((params/'pieces.csv').open()):
            assert len(heights)==int(row['first_slab'])
            heights.extend([int(row['rows'])]*int(row['slabs']))
        assert len(heights)==381270 and sum(heights)*1024==399676866560
        layout=struct.pack('<381952H',*(heights+[0]*682))
        (root/'heights.bin').write_bytes(layout)
        H=j.H
        assert H(j.old.TAG+H((params/'model.akita').read_bytes())+H(layout)+reg.read_bytes())==pin
        j.old.check(exe,root,pin,statement,proof)
    print('isolated slot',s,'public layer',l,'rejected changed counts, bytes',len(packet),len(side),
        'session',statement[:32].hex())

def audit(root,pin,out):
    def get(name,p=root):return json.loads((p/(name+'.json')).read_text())
    ref=root.parents[1]/'maverick-products/h100'
    prev=root.parents[1]/'low-products/h100'
    assert pin.hex()==(ref/'pin.txt').read_text().strip()==(root/'pin.txt').read_text().strip()
    for k in ('registered.bin','reuse.json'):assert (ref/k).read_bytes()==(root/k).read_bytes()
    for k in ('transcripts.bin','counts-0-0.bin','counts-1-23.bin'):assert (prev/k).read_bytes()==(root/k).read_bytes()
    assert get('registration')['reused'] and get('source-audit')['shards']==get('source-audit',ref)['shards']
    assert get('source-audit')['exponents_from']==sha(ref/'wsums.txt')
    assert get('volume')['bytes']==232134674688
    assert len(list(csv.DictReader((root/'restore.csv').open())))==434
    t=get('trace')
    for k in ('route_sha256','tokens','outputs','product_calls','compressed_bytes'):assert t[k]==get('trace',prev)[k]
    assert len(t['tokens'])==24
    print('matched registration, five shards, 434 entries, 24 predictions and expert digest')
    print('matched all 1152 occurrence records including both public samples',sha(root/'transcripts.bin'))
    traffic=get('traffic')
    assert 'register' not in traffic and 'prepare' not in traffic and traffic['inference']['bytes']==232119595520
    proof=get('opening')
    assert proof['terminal']==1248 and proof['anchors']==24 and proof['checked_columns']==373 and proof['checked_response']==52
    assert sha(root/'proof.bin')==proof['proof_sha256'] and (root/'proof.bin').stat().st_size==proof['proof_bytes']
    assert len(proof['scans'])>=1
    for k,n in [('first',1),('second',len(proof['scans']))]:
        assert proof['compressed_by_pass'][k]==traffic[k]['bytes']==n*231537697280 and traffic[k]['decodes']==373*n
    common=get('common')
    assert common['anchors']==get('rounds')['anchors']
    a=get('audit')
    assert a['occurrence_match'] and a['trusted']==m.SIDE
    print('matched 24 model anchors, 1248 direct input terminals, 373 column samples and 52 response entries')
    begin=time.perf_counter()
    sessions=set()
    group=[]
    out.mkdir(exist_ok=True)
    expected=read((root/'boundaries.bin').read_bytes())
    assert len(expected)==24*53
    for s,(packet,side) in enumerate(m.build(root)):
        assert len(packet)==a['sizes'][s] and len(side)==a['trusted']
        (stmt,sig),late=m.parse(pin,s,packet,side,return_inputs=True)
        assert tuple(common['anchors'][s])==expected[53*s] and late==expected[53*s+1:53*(s+1)]
        sessions.add((stmt,sig))
        assert stmt[:32].hex()==a['statement'] and sig==(root/'proof.bin').read_bytes()
        if s in (0,23):
            (out/f'packet-{s}.bin').write_bytes(packet)
            (out/f'expected-{s}.bin').write_bytes(side)
            group.append((s,packet,side))
    assert s==23 and len(sessions)==1
    print('24 isolated transcripts match all 1248 reads and one statement and proof, seconds',round(time.perf_counter()-begin,5))
    print('packet sizes',sorted(set(a['sizes'])),'trusted archive',a['trusted'],'with public counts',
          48*(4<<17)+49*16+277*16,'Akita opening',proof['proof_bytes'])
    failed=sum(mutations(pin,s,p,e) for s,p,e in group)
    print('negative changes rejected across two slot layouts',failed)
    blocks=get('blocks')
    prod=get('products')
    assert [(v['layer'],v['offset']) for v in prod]==[(l,o) for l in range(48) for o in [0,8,16]]
    assert sum(v['active'] for v in prod)==59265515520
    assert [v['layer'] for v in blocks]==list(range(48))
    def sums(v):return {k:round(sum(x[k] for x in v),6) for k in v[0] if k.endswith('_s')}
    early=get('early')
    assert [(v['layer'],v['inputs'],v['bits']) for v in early]==[(l,m.nf(l),m.bits(l)) for l in range(49)]
    print('277 input values, 49 groups, local projection and proof seconds',sums(early))
    print('block seconds including the first 48 local groups',sums(blocks))
    print('included occurrence seconds',sums(prod))
    phases=sum(v for k,v in t.items() if k.endswith('_s') and k!='total_s')
    print('inference and raw capture excluding head reduction and common',phases-early[-1]['total_s']-common['total_s'])
    print('head reduction',early[-1]['total_s'])
    print('reader GB/s',get('volume')['GB_s'],'source preparation',get('source-audit')['prepared_s'],
          'registration',get('registration')['complete_s'])
    print('common',common['total_s'],'columns',proof['elapsed_s'],'online',get('completed')['online_s'],
          'worker',get('completed')['worker_s'])
    rows=early+blocks+[get(k) for k in ('capture','common','opening','completed','registration','source-audit')]
    print('max allocated, reserved, cgroup bytes',*(max(v[k] for v in rows) for k in ('allocated','reserved','cgroup')))

if __name__=='__main__':
    if sys.argv[1]=='audit':
        audit(Path(sys.argv[2]),bytes.fromhex(sys.argv[3]),Path(sys.argv[4]))
    else:
        exe,params,reg,pin,s,packet,side,l,hist=sys.argv[1:]
        client(Path(exe),Path(params),Path(reg),bytes.fromhex(pin),int(s),Path(packet).read_bytes(),
               Path(side).read_bytes(),int(l),Path(hist).read_bytes())
