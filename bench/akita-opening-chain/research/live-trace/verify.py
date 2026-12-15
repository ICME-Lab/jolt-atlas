"""CPU verifier. Archive recovery and client verification are separate commands."""
import csv,hashlib,json,struct,shutil,tempfile,sys,time
from pathlib import Path
import queries as tr
from queries import e,low,j,m,r,read,dot,sub,add,ONE
from early import SIDE,size,start,tags,stepbase,bits,nf,finish,amounts,attrs,reconstructed
if not __debug__:raise RuntimeError('assertions required')
def flip(b,i):
    a=bytearray(b)
    a[i]^=1
    return bytes(a)
def tests(args,pool,schedule):
    origin,l,s,packet,cap,p,pole,c,first,q,vals=args
    path=j.path_bytes(s)
    start=260+path
    v=start+10*(13*16+2*path)
    end=v+136*16+path
    count=0
    def bad(i,x,offset=None):
        nonlocal count
        v=list(args)
        v[i]=x
        try:changed=tr.verify(*v)
        except AssertionError:
            count+=1
            return
        # The final proof and opening session are checked in the PCS process.
        import subprocess
        test=subprocess.run([str(pool.resolve()),'check'],input=b'O'+changed+b'Q',cwd=schedule,
                            capture_output=True)
        assert test.returncode==1 and b'Error:' in test.stderr,('accepted change',l,s,i,offset,test.returncode,test.stderr[-120:])
        count+=1
    for k in [0,4,259,260,start,start+16,start+48,v-1,v,v+16*60,v+16*91,v+16*106,
            v+16*122,v+16*124,v+16*129,v+16*135,end-1,end,end+32,end+14*(32+path),tr.payload(s)-1]:
        bad(3,flip(packet,k),k)
    for i,x in [(0,flip(origin,0)),(1,l^2),(2,(s+1)%24),(3,packet[:-1]),(3,packet+b'x'),
                (4,flip(cap,0)),(6,add(pole,ONE)),(7,add(c,ONE))]:bad(i,x)
    for i,x in [(5,p),(8,first),(9,q),(10,vals)]:
        for b in (range(len(x)) if i==10 else [0,len(x)-1]):
            a=list(x)
            a[b]=add(a[b],ONE)
            bad(i,a)
    bad(3,packet[:v]+struct.pack('<Q',low.P)+packet[v+8:])
    return count

def parse(pin,s,packet,side,layers,extras,counts=None,cases=None):
    assert len(pin)==32 and 0<=s<24 and len(side)==SIDE
    assert sorted(extras)==list(layers)
    reg={l:extras[l][4:260] for l in layers}
    origin=tr.install(pin,layers,reg)
    openings=[]
    off=0
    def take(n):
        nonlocal off
        x=packet[off:off+n]
        assert len(x)==n
        off+=n
        return x
    length,=struct.unpack('<I',take(4))
    assert 0<length<=1<<20 and len(packet)==size(s)+length
    head,*xs=read(side[48*80:])
    assert len(xs)==277
    base=start(pin)
    cap=m.begin(base,s)
    claims=[]
    coefs=[]
    points=[]
    w=j.path_bytes(s)
    def rounds(st,value,n):
        v=[]
        for _ in range(n):
            a,c=read(take(32))
            msg=[a,sub(value,a),c]
            st=j.absorb(st,s,msg,take(w))
            v.append(r.draw(st))
            value=r.evaluate(msg,v[-1])
        return st,value,v
    if counts is not None:assert len(counts)==48
    for l in range(49):
        if l<48:
            block=side[l*80:(l+1)*80]
            c=read(block[64:])[0]
            d=take(16)
            packet0=block[32:64]+take(low.total(20)-32)
            p,pole,st=low.verify(l,s,block[:32],d,packet0,None if counts is None else counts[l])
            lowpoint=p
            t=tags(l,p)
            d=read(d)[0]
            st=m.prefix(base,st,d,c)
            value=sub(c,d)
            old=[]
            for _ in range(7):
                raw=take(32)
                st,v=low.nextcoin(st,raw)
                old.append(v)
                value=j.advance(value,read(raw),v)
            cap=m.nextcap(cap,st,value)
            old+=p[7:10]
        else:
            spec=m.headpoint(cap)
            old,t=spec[:10],spec[10:]
            value=head
        st=j.absorb(stepbase(base,l),s,m.capitem(cap,value),take(w))
        st,value,p=rounds(st,value,14)
        st,value,q=rounds(st,value,bits(l))
        vals,xs=xs[:nf(l)],xs[nf(l):]
        cap=finish(cap,st,value,vals)
        if l in extras:
            args=origin,l,s,extras[l],cap,lowpoint,pole,c,old[:7],q,vals
            openings.append(tr.verify(*args))
            if cases is not None:cases[l]=args
        coefs.append(amounts(l,attrs(l,old,t,p)[0],vals))
        claims.append(value)
        points.append((p,q))
    assert not xs
    st=j.absorb(base,s,m.capitem(cap,head),take(w))
    mix=m.kappa(st)
    st,value,final=rounds(st,dot(mix,claims),14)
    domain=m.column(base,st)
    st=j.absorb(domain,s,[value],take(w))
    st,value,q=rounds(st,value,20)
    values=read(take(373*16))
    late=reconstructed(points,final,mix,q,coefs)
    assert value==dot(m.mix(final[10:],values),late)
    assert off==size(s)
    ans=m.statement(domain,st,q,final[:10],values),take(length)
    return ans,late,openings


def client(exe,pool,schedule,params,reg,pin,s,work,l,hist,layers):
    side=(work/f'side-{s}.bin').read_bytes()
    packet=(work/f'packet-{s}.bin').read_bytes()
    extras={i:(work/f'extra-{i}-{s}.bin').read_bytes() for i in layers}
    fs=[None]*48
    fs[l]=hist
    cases={}
    (statement,proof),_,openings=parse(pin,s,packet,side,layers,extras,fs,cases)
    tr.check(pool,schedule,openings)
    fs[l]=flip(hist,0)
    try:parse(pin,s,packet,side,layers,extras,fs)
    except AssertionError:pass
    else:raise AssertionError('changed histogram')
    # Both direct and routed terms, including the non-rotated alternative.
    bad=sum(tests(cases[i],pool,schedule) for i in (0,1,3))
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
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
    cost=len(packet)+sum(map(len,extras.values()))
    remaining=16*(2+sum(1+nf(i) for i in range(48) if i not in layers))
    print('slot',s,'public layer',l,'rejected changed histogram and',bad,'trace changes')
    print('bytes packet',len(packet),'trace',cost-len(packet),'side',len(side),'with all counts',
        cost+48*(4<<17)+len(side)-48*64,'trusted',remaining)

def audit(root,pin,layers,pool,schedule,out):
    def get(name,p=root):return json.loads((p/(name+'.json')).read_text())
    ref=root.parents[2]/'early-inputs/h100'
    assert pin.hex()==(ref/'pin.txt').read_text().strip()==(root/'pin.txt').read_text().strip()
    for k in ('registered.bin','reuse.json','counts-0-0.bin','counts-1-23.bin'):
        assert (ref/k).read_bytes()==(root/k).read_bytes()
    assert get('registration')['reused'] and get('source-audit')['shards']==get('source-audit',ref)['shards']
    assert get('source-audit')['exponents_from']==get('source-audit',ref)['exponents_from']
    assert get('volume')['bytes']==232134674688
    assert len(list(csv.DictReader((root/'restore.csv').open())))==434
    t=get('trace')
    for k in ('route_sha256','tokens','outputs','product_calls','compressed_bytes'):assert t[k]==get('trace',ref)[k]
    assert len(t['tokens'])==24
    print('matched registration, 5 shards, 434 entries, 24 predictions and expert digest')
    tr0=(ref/'transcripts.bin').read_bytes()
    tr1=(root/'transcripts.bin').read_bytes()
    a=get('audit')
    assert len(tr0)==len(tr1)==1152*m.RECORD
    for i in range(1152):
        k=i*m.RECORD
        assert tr0[k:k+32]==tr1[k:k+32]
        assert (tr0[k:k+m.RECORD]!=tr1[k:k+m.RECORD])==(i//24 in layers)
    assert hashlib.sha256(tr1).hexdigest()==a['occurrence_sha']
    print('matched all 1152 count digests, new local transcripts',24*len(layers))
    traffic=get('traffic')
    assert 'register' not in traffic and 'prepare' not in traffic and traffic['inference']['bytes']==232119595520
    proof=get('opening')
    assert proof['terminal']==1248 and proof['anchors']==24 and proof['checked_columns']==373 and proof['checked_response']==52
    assert hashlib.sha256((root/'proof.bin').read_bytes()).hexdigest()==proof['proof_sha256']
    assert proof['scans'] and (root/'proof.bin').stat().st_size==proof['proof_bytes']
    for k,n in [('first',1),('second',len(proof['scans']))]:
        assert proof['compressed_by_pass'][k]==traffic[k]['bytes']==n*231537697280 and traffic[k]['decodes']==373*n
    common=get('common')
    assert common['anchors']==get('rounds')['anchors'] and a['trusted']==SIDE
    stats=get('sealed')
    assert [v['layer'] for v in stats]==layers
    pieces={}
    for i,x in zip(layers,stats,strict=True):
        b=(root/f'trace-{i}.bin').read_bytes()
        assert len(b)==x['archive']==x['proof']+tr.record_bytes() and x['responses']
        assert x['reg']==b[:256].hex()
        pieces[i]=tr.split(b)
    print('trace layers',layers,'total proof bytes',sum(x['proof'] for x in stats))
    begin=time.perf_counter()
    expected=read((root/'boundaries.bin').read_bytes())
    assert len(expected)==24*53
    out.mkdir(exist_ok=True)
    trusted=None
    for s,(packet,side) in enumerate(e.build(root)):
        assert len(packet)==a['sizes'][s] and len(side)==a['trusted']
        extras={i:pieces[i][s] for i in layers}
        (stmt,sig),late,opens=parse(pin,s,packet,side,layers,extras)
        assert tuple(common['anchors'][s])==expected[53*s] and late==expected[53*s+1:53*(s+1)]
        assert stmt[:32].hex()==a['statement'] and sig==(root/'proof.bin').read_bytes()
        assert all(o[256:288].hex()==v['session'] for v,o in zip(stats,opens,strict=True))
        if s==0:trusted=stmt,sig,opens
        assert trusted==(stmt,sig,opens)
        if s in (0,23):
            (out/f'packet-{s}.bin').write_bytes(packet)
            (out/f'side-{s}.bin').write_bytes(side)
            for i,v in extras.items():(out/f'extra-{i}-{s}.bin').write_bytes(v)
    assert s==23
    print('24 isolated checks, 1248 model inputs, 373 columns, 52 responses, shared trace statements',
          len(opens),'CPU seconds',round(time.perf_counter()-begin,3))
    tr.check(pool,schedule,opens)
    print('all trace openings verified, projected local claims',24*sum(1+nf(i) for i in layers))
    blocks=get('blocks')
    assert len(blocks)==48 and sum(t['active'] for t in get('products'))==59265515520
    assert len(get('early'))==49
    def sums(v):return {k:round(sum(x[k] for x in v),6) for k in v[0] if k.endswith('_s')}
    print('trace intervals',sums(stats))
    print('other block seconds including early projections',sums(blocks))
    print('source read GB/s',get('volume')['GB_s'],'setup',get('source-audit')['prepared_s'],
          'registration',get('registration')['complete_s'])
    print('common',common['total_s'],'model opening',proof['elapsed_s'],'online',get('completed')['online_s'],
        'worker',get('completed')['worker_s'])
    nodes=stats+blocks+[get(k) for k in ('capture','common','opening','completed','registration','source-audit')]
    print('max allocated, reserved, cgroup bytes',*(max(v[k] for v in nodes) for k in ('allocated','reserved','cgroup')))
if __name__=='__main__':
    cmd,profile,*arg=sys.argv[1:]
    assert profile in ('three','all')
    layers=[0,1,3] if profile=='three' else list(range(48))
    if cmd=='audit':
        root,pin,pool,schedule,out=arg
        audit(Path(root),bytes.fromhex(pin),layers,Path(pool),Path(schedule),Path(out))
    else:
        assert cmd=='client'
        exe,pool,schedule,params,reg,pin,s,work,l,hist=arg
        client(Path(exe),Path(pool),Path(schedule),Path(params),Path(reg),bytes.fromhex(pin),int(s),Path(work),
            int(l),Path(hist).read_bytes(),layers)
