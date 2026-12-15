"""Replay the individual proof from public counts or audit the mixed archive."""
import csv,hashlib,json,struct,sys,time
from pathlib import Path
from low import hash256,verify,negative,total,mass,little,read,begin,table
stride=48+total(20)

def public(l,s,counts,expected,proof):
    return verify(l,s,hash256(counts),expected,proof,counts)

def reject(fn,*args):
    try:fn(*args)
    except AssertionError:return 1
    raise AssertionError('accepted change')

def audit(root):
    def load(k):return json.loads((root/(k+'.json')).read_text())
    def baseline(k):
        return json.loads((root.parent.parent/'shift-opening/h100'/(k+'.json')).read_text())
    trace=load('trace')
    mach=load('machine')
    assert 'H100' in mach['gpu']
    assert len(trace['tokens'])==24 and trace['outputs']==62290263552
    for k in ('route_sha256','tokens','outputs','product_calls','compressed_bytes'):
        assert trace[k]==baseline('trace')[k]
    assert load('source-audit')['shards']==baseline('source-audit')['shards']
    assert load('traffic')['low']['bytes']==baseline('traffic')['shift']['bytes']
    assert sum(1 for _ in csv.DictReader((root/'restore.csv').open()))==434
    stats=load('products')
    assert len(stats)==48
    assert all(x['layer']==i and x['active']==24*mass(i) for i,x in enumerate(stats))
    active=sum(r['active'] for r in stats)
    assert active==59265515520
    count=48*24
    print('predictions and route digest match',len(trace['tokens']),trace['route_sha256'])
    print('active',active,'padded',count*(1<<26),'dummy',count*(1<<26)-active)
    raw=(root/'transcripts.bin').read_bytes()
    assert len(raw)==stride*count
    print('archived bytes',len(raw),'per slot proof, counts, trusted',48*total(20),48*(4<<17),48*16)
    print('batch proof, counts, trusted',count*total(20),count*(4<<17),count*16)
    claims=hashlib.sha256()
    start=time.perf_counter()
    samples=[]
    for i in range(count):
        l,s=divmod(i,24)
        p=raw[i*stride:(i+1)*stride]
        h,endpoint,proof=p[:32],p[32:48],p[48:]
        point,shift,st=verify(l,s,h,endpoint,proof)
        assert len(point)==26
        claims.update(little(point+[shift])+endpoint+st)
        if (l,s) in ((0,0),(1,23)):samples.append((l,s,h,endpoint,proof))
    print('replayed against recorded roots, digest and trusted read',count,round(time.perf_counter()-start,5),'s')
    print('terminal digest',claims.hexdigest())
    errors=0
    for l,s,h,d,proof in samples:
        hist=(root/f'counts-{l}-{s}.bin').read_bytes()
        assert hash256(hist)==h
        begin_at=time.perf_counter()
        assert public(l,s,hist,d,proof)==verify(l,s,h,d,proof)
        elapsed=time.perf_counter()-begin_at
        counts=list(struct.unpack('<131072I',hist))
        print('independent public counts',l,s,sum(counts),len(counts)-counts.count(0),round(elapsed,5),'s')
        errors+=negative(l,s,h,d,proof)
        a=counts.index(max(counts))
        counts[a]-=1
        errors+=reject(public,l,s,struct.pack('<131072I',*counts),d,proof)
        counts[a^1]+=1
        changed=struct.pack('<131072I',*counts)
        assert table(counts,begin(l,s,h,20)[1])!=read(proof[:32])
        errors+=reject(public,l,s,changed,d,proof)
        errors+=reject(public,l,s,hist[:-1],d,proof)
    assert errors==38
    print('changed messages or inputs rejected',errors)
    sums={k:sum(r[k] for r in stats) for k in stats[0] if k.endswith('_s')}
    print('product seconds',json.dumps(sums))
    print('inference phases including key initialization and taps',sum(v for k,v in trace.items() if k.endswith('_s') and k!='total_s'))
    print('reader seconds, GB/s',load('volume')['read_s'],load('volume')['GB_s'])
    print('measured and worker seconds, allocated and reserved bytes',
          *(load('completed')[k] for k in ('measured_s','worker_s','allocated','reserved')))

if __name__=='__main__':
    if len(sys.argv)==2:audit(Path(sys.argv[1]))
    else:
        l,s=map(int,sys.argv[1:3])
        pt,z,st=public(l,s,*(Path(x).read_bytes() for x in sys.argv[3:]))
        print('accepted with independent trusted terminal',l,s,st.hex())
