"""I0613. Independent verification and byte cross-check for the row variants."""
from pathlib import Path
import csv,json,sys,hashlib,os,subprocess as sp,struct
import numpy as np
if not __debug__:raise RuntimeError('enable checks')
stage,meta,plans,inputs,old,raw,scratch,out=map(Path,sys.argv[1:])
scratch.mkdir(exist_ok=True,parents=True)
out.mkdir(exist_ok=True,parents=True)
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'qwen3-packet'))
from disclosure import head_cells
def sha(b):return hashlib.sha256(b).hexdigest()
def load(f):return json.loads(f.read_bytes())
def write(f,rows):
    with (out/(f+'.csv')).open('w') as h:
        w=csv.DictWriter(h,rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
truth={r['case']:r for r in csv.DictReader((here.parents[1]/'results/qwen3-soundness/paired/verified.csv').open())}
requests={r['name']:Path(r['input']) for r in load(plans) if r['control']=='run66'}
pin=(inputs/'pin').read_text().strip()
assert sha((inputs/'device.reg').read_bytes())==pin
digests=load(raw/'digests.json')
domain=dict(control='0',center='a',interval='b',factored='c')
hidden=any(c['arm']=='hidden' for c in load(meta/'bench.json'))
extended=hidden or any(c['arm']=='final' for c in load(meta/'bench.json'))
if extended:domain['final']='d'
cover=hidden or any(c['arm']=='eight' for c in load(meta/'bench.json'))
if cover:domain=dict(final='d',box='e',four='f',eight='g')
if hidden:domain=dict(four='f',hidden='h')
slack=any(c['arm']=='slack' for c in load(meta/'bench.json'))
if slack:domain=dict(hidden='h',slack='i')
directions=[];jump_offsets=[]
energies=[];mapped=[];maps={}
gain=np.frombuffer((inputs/'device.reg').read_bytes(),'<i2',1024,len(b'Q3once24-reg-G\0')+64).astype('<i8')
assert np.max(abs(gain))==15680
def request(key):return requests['fresh' if key in ('basefresh','vfresh') else key]
def kind(key):return {'basefresh':'','vfresh':'-vectors'}.get(key,'-pair')
def baseline():
    paths={}
    for c in load(inputs/'bench.json'):
        for i,k in enumerate(c['requests']):
            p=old/(c['label']+'-'+str(i)+'.proof')
            if p.exists():
                assert k not in paths and sha(p.read_bytes())==truth[k]['digest']
                paths[k]=p
    return paths
prior=baseline()
def lead(key):
    src=prior[key].read_bytes()
    return src[16:] if kind(key)=='-pair' else src
def parse(arm,key,n,b,row,vocab):
    c=domain[arm]
    source=lead(key)
    if kind(key)=='-pair':b=b[16:]
    assert b[:8]==('Q3cuda'+c+('2' if kind(key) else '1')).encode() and b[8]==2
    s=t=9
    jumps=wide=0
    for i in range(57*n):
        d=struct.unpack_from('<Q',source,s)[0]
        m=source[s+20]
        k=((d-1)//65536).bit_length()
        tail=(8+3*m if m else 0)+1024*int(k>16)
        if arm=='slack':
            code=int.from_bytes(b[t:t+3],'little')
            assert code>>21==int(bool(m)) and (code>>16)&31==k
            assert d==65536+((code&65535)+1)*((1<<k)-1)
            if not k:assert code==0
            t+=3
            if m:
                assert b[t]==m
                if key=='vfresh':jump_offsets.append((t,m))
                jumps+=1;t+=1
            wide+=int(k>16)
            assert b[t:t+tail]==source[s+21:s+21+tail]
            t+=tail
        s+=21+tail
    if arm=='slack':
        assert s-t==18*57*n-jumps
        directions.append(dict(case=key,live=n,rows=57*n,jumps=jumps,wide=wide,old_B=s-9,proposed_B=t-9,
             saving_B=s-t,rows_sha256=sha(b[9:t])))
    else:
        assert b[8:s]==source[8:s]
        t=s
    direction_diff=s-t
    first=None
    cap=dict(four=4096,eight=8192,hidden=4096,slack=4096).get(arm,0)
    saving=0;parts=[];positions=[]
    pair=np.dtype([('pos','<u4'),('v','i1')])
    for layer in range(28):
        for j in range(4):
            nr=struct.unpack_from('<I',source,s)[0]
            size=4+5*nr
            if cap:
                ref=np.frombuffer(source,pair,nr,s+4)
                header=struct.unpack_from('<I',b,t)[0]
                take=header>>21
                left=header&((1<<21)-1)
                cols=np.frombuffer(b,'<u2',take,t+4).astype(int)
                assert take<=1024 and np.all(cols<1024) and np.all(cols[1:]>cols[:-1])
                positions.append((t,t+4+2*take+5*left,cols))
                off=np.frombuffer(b,pair,left,t+4+2*take)
                channels=ref['pos']%1024
                lives=np.bincount(channels.astype(int),minlength=1024)
                selected=np.zeros(1024,dtype=bool)
                selected[cols]=True
                assert np.array_equal(ref[~selected[channels]],off)
                parts.append((lives,selected))
                saving+=5*(nr-left)-2*take
                t+=4+2*take+5*left
            else:
                assert b[t:t+size]==source[s:s+size]
                t+=size
            s+=size
            if j==3:break
            if first is None:first=t
            if arm in ('hidden','slack'):
                pass
            elif arm in ('control','center'):
                assert b[t:t+64*n]==source[s:s+64*n]
                t+=64*n
            else:
                z=np.frombuffer(source,'<i8',8*n,s)
                h,q,r,lo,hi=head_cells(z)
                idx=np.frombuffer(b,[('c','<u2'),('k','u1')],8*n,t)
                assert np.array_equal(r,idx['c'])
                assert np.array_equal(q,(1<<idx['k'].astype('<i8'))-1)
                t+=24*n
            s+=64*n
        if arm=='control':
            assert b[t:t+160*n]==source[s:s+160*n]
            t+=160*n
        s+=160*n
    if cap:
        assert len(positions)==112
        maps[arm,key]=positions
        counts,taken=map(np.concatenate,zip(*parts))
        threshold=1
        while np.sum(counts>=threshold)>cap:threshold+=1
        assert np.array_equal(counts>=threshold,taken)
        old_count=int(counts.sum())
        fallback=int(counts[~taken].sum())
        chosen=int(taken.sum())
        assert chosen<=cap and saving==5*(old_count-fallback)-2*chosen
        mapped.append(dict(arm=arm,case=key,slots=cap,threshold=threshold,selected=chosen,
            prior=old_count,sparse=fallback,list_B=448+2*chosen+5*fallback,saving_B=saving,
            indices_sha256=sha(np.flatnonzero(taken).astype('<u4').tobytes())))
    assert s-t-direction_diff==n*dict(control=0,center=4480,hidden=9856,slack=9856).get(arm,7840)+saving
    if arm in ('final','box','four','eight','hidden','slack'):
        nr=struct.unpack_from('<I',(inputs/(key+'.ids')).read_bytes(),4)[0]
        hidden=np.frombuffer(source,'<i2',nr*1024,s).reshape(nr,1024)
        joint=hidden*gain
        claim=np.frombuffer(b,[('N','<u4'),('D','<i8')],nr,t)
        step=8192*(1+np.frombuffer(b,'u1',nr,row).astype('<i8')[:,None])
        c=(joint+step//2)//step
        n2=np.sum(c*c,axis=1)
        d2=np.sum((joint-step*c)**2,axis=1)
        assert np.array_equal(claim['N'],n2) and np.array_equal(claim['D'],d2)
        assert np.all(n2<=1024**2) and np.all(d2<=(16*step[:,0])**2)
        energies.append(dict(**(dict(arm=arm) if cover else {}),case=key,rows=nr,max_abs=int(np.max(abs(c))),max_N=int(n2.max()),
                         max_D=int(d2.max()),coarse_sha256=sha(c.astype('<i2').tobytes()),
                         energy_sha256=sha(claim.tobytes())))
        s+=2048*nr
        t+=12*nr
        assert s-t-direction_diff==n*(9856 if arm in ('hidden','slack') else 7840)+nr*2036+saving
    end=row+vocab
    assert end>t and b[t:end]==source[s:s+(end-t)]
    return 0 if arm in ('hidden','slack') else first
checks=[]
def check(arm,key,path,why='valid',want=True,cmd=None,req=None):
    if isinstance(path,bytes):
        p=scratch/'negative.bin'
        p.write_bytes(path);path=p
    op=cmd or (('check' if truth[key]['generated']=='True' else 'verify')+kind(key))
    run=sp.run([stage/(arm+'.reader'),op,inputs/'device.reg',pin,req or request(key),path],
               capture_output=True,text=True,timeout=100,env=dict(os.environ,RAYON_NUM_THREADS='3'))
    reason=run.stderr.strip().removeprefix('qwen3-proof: ')
    assert run.returncode==int(not want),(arm,key,op,why,reason[-250:])
    assert want or (reason and len(reason)<240 and '\n' not in reason),reason[:250]
    checks.append(dict(arm=arm,case=key,test=why,action=op,accepted=int(want),reason=reason))
    if want:return json.loads(run.stdout)
paths={}
verified=[];phases=[]
def audit(arm,key,p,r,record):
    ref=truth[key]
    assert r['packet_bytes']==p.stat().st_size and r['pin']==pin
    report=r['report']
    ids=report['predictions']
    assert all(str(report[f])==ref[f] for f in ('boundary','generated','matches'))
    assert ('' if report['first_difference'] is None else str(report['first_difference']))==ref['first_difference']
    assert len(ids)==r['targets'] and sha(np.array(ids,'<u4').tobytes())==ref['predictions_sha256']
    if not record:return
    b=p.read_bytes()
    proof=r['profile']
    assert len(proof)==(22 if kind(key)=='-pair' else 11)
    prefix=sum(x['bytes'] for x in proof[:4])
    offset=parse(arm,key,r['sources'],b,proof[0]['bytes'],proof[1]['bytes'])
    suffix=sum(x['bytes'] for x in proof[4:11])
    native=proof[10]['bytes']
    if kind(key)=='-pair':
        assert b[:8]==('Q3pair'+domain[arm]+'2').encode()
        h,t=struct.unpack_from('<II',b,8)
        assert h==prefix and t==prefix+suffix
        assert h==sum(x['bytes'] for x in proof[11:15])
        assert len(b)==16+t+sum(x['bytes'] for x in proof[15:])
        assert b[16+h:16+t]!=b[16+t:]
        if key=='fresh':assert b[16:16+t]==paths[arm,'vfresh'].read_bytes()
    else:assert prefix+suffix==len(b)
    for j,phase in enumerate(proof):
        phases.append(dict(arm=arm,case=key,lane=1+j//11,**phase))
    verified.append(dict(arm=arm,case=key,sources=r['sources'],targets=r['targets'],bytes=len(b),
        prefix=prefix,first_app=suffix-native,first_native=native,head_pos=offset,seconds=r['seconds'],
        matches=report['matches'],generated=report['generated'],predictions=ref['predictions_sha256'],sha256=sha(b)))
    if ref['generated']=='False':check(arm,key,p,'strict mismatch',False,'check'+kind(key))
for case in load(meta/'bench.json'):
    arm=case['arm']
    if case.get('fault'):continue
    for idx,key in enumerate(case['requests']):
        if key.startswith('bad') or (arm,key) in paths:continue
        p=prior[key] if arm=='control' else raw/(case['label']+'-'+str(idx)+'.proof')
        assert sha(p.read_bytes())==digests[arm+'-'+key]
        path=scratch/(arm+'-'+key+'.ids')
        if not path.exists():sp.run([stage/(arm+'.reader'),'encode',request(key),path],check=True,capture_output=True)
        assert path.read_bytes()==(inputs/(key+'.ids')).read_bytes()
        paths[arm,key]=p
        r=check(arm,key,p)
        audit(arm,key,p,r,True)
        print(arm,key,len(r['report']['predictions']),r['packet_bytes'],round(r['seconds'],4),flush=True)
        (scratch/(arm+'-'+key+'.json')).write_text(json.dumps(r))
write('verified',verified)
write('reader-phases',phases)
for c in load(meta/'bench.json'):
    if not c.get('fault'):continue
    f=raw/(c['label']+'-0.proof')
    assert sha(f.read_bytes())==digests[c['label']]
    check(c['arm'],c['requests'][0],f,'regenerated '+c['label'],False)
for arm in (('slack',) if slack else ('hidden',) if hidden else ('box','four','eight') if cover else ('final',) if extended else ('center','interval','factored')):
    d=paths[arm,'demo'].read_bytes()
    u=next(r for r in verified if r['arm']==arm and r['case']=='demo')
    _,a,b=struct.unpack_from('<8sII',d)
    for label,pos in [('head code',16+u['head_pos']+2),('trace root',16+a-256-4*65536),
                      ('histogram',16+a-1),('first sum',16+a+1),('first opening',16+b-1),
                      ('second sum',16+b+1),('second opening',len(d)-1)]:
        if arm in ('hidden','slack') and label=='head code':continue
        mask=255 if label=='head code' else 1
        check(arm,'demo',d[:pos]+bytes([d[pos]^mask])+d[pos+1:],label,False)
    check(arm,'demo',d[:-1],'short',False)
    check(arm,'demo',d+b'\0','trailing',False)
    check(arm,'demo',d,'wrong input',False,req=request('mini'))
    check(arm,'mini',paths[arm,'mini'],'same shape substitution',False,'verify-pair',request('other'))
    check(arm,'demo',d[:16+b]+d[16+a:16+b],'duplicated lane',False)
    check(arm,'demo',d[16:16+b],'original downgrade',False,'check')
    for alt in domain:
        if alt!=arm:check(alt,'demo',d,'format from '+arm,False)
if extended:
    write('energies',energies)
    for r in verified:
        if r['arm']=='factored':
            assert r['sha256']==next(z['sha256'] for z in csv.DictReader((out.parent/'run70/verified.csv').open())
                                    if z['arm']=='factored' and z['case']==r['case'])
if cover:
    write('columns',mapped)
    for row in verified:
        if row['arm']=='final':
            assert row['sha256']==next(z['sha256'] for z in csv.DictReader((out.parent/'run72/verified.csv').open())
               if z['arm']=='final' and z['case']==row['case'])
    if slack:
        write('directions',directions)
        oldh={r['case']:r for r in csv.DictReader((out.parent/'run74/verified.csv').open()) if r['arm']=='hidden'}
        lookup={r['case']:r for r in csv.DictReader((out.parents[1]/'qwen3-packet/direction-slack.csv').open())}
        sizes={r['case']:r for r in directions}
        for row in verified:
            key=row['case']
            ref=oldh[key]
            if row['arm']=='hidden':
                assert row['sha256']==ref['sha256']
                if key=='vfresh':check('slack',key,paths['hidden',key],'old domain',False)
            else:
                diff=sizes[key]
                assert all(int(lookup[key][k])==diff[k] for k in ('old_B','proposed_B','jumps','wide','saving_B'))
                assert int(ref['prefix'])-row['prefix']==diff['saving_B']
                assert row['first_app']==int(ref['first_app']) and row['predictions']==ref['predictions']
    elif hidden:
        old4={r['case']:r for r in csv.DictReader((out.parent/'run73/verified.csv').open()) if r['arm']=='four'}
        for row in verified:
            key=row['case']
            if row['arm']=='four':
                assert row['sha256']==old4[key]['sha256']
                if key=='vfresh':check('hidden',key,paths['four',key],'old domain',False)
            elif key in old4:
                prior4=old4[key]
                assert int(prior4['prefix'])-row['prefix']==2016*row['sources']
                assert row['first_app']-int(prior4['first_app'])==544
                assert row['predictions']==prior4['predictions']
    for arm,budget in ([('hidden',4),('slack',4)] if slack else [('four',4),('hidden',4)] if hidden else [('four',4),('eight',8)]):
        # Use a single lane so malformed lengths reach the column parser.
        key='vfresh'
        raw_packet=paths[arm,key].read_bytes()
        entries=maps[arm,key]
        i,j,cols=next(q for q in entries if len(q[2])>=2)
        def reject(label,x,reason):
            check(arm,key,x,label,False)
            assert checks[-1]['reason']==reason,checks[-1]
        reject('local count',raw_packet[:i]+struct.pack('<I',1025<<21)+raw_packet[i+4:],'QKV columns')
        reject('duplicate column',raw_packet[:i+6]+raw_packet[i+4:i+6]+raw_packet[i+8:],'QKV column order')
        reject('column past K',raw_packet[:i+4]+struct.pack('<H',1024)+raw_packet[i+6:],'QKV column order')
        full=struct.pack('<I',1024<<21)+np.arange(1024,dtype='<u2').tobytes()
        data=raw_packet
        for lo,hi,_ in reversed(entries[:budget+1]):data=data[:lo]+full+data[hi:]
        reject('column capacity',data,'QKV columns')
        i,j,cols=next(q for q in entries if 0<len(q[2])<1024)
        k=i+4+2*len(cols)
        data=raw_packet[:i]+struct.pack('<I',(len(cols)<<21)+1)+raw_packet[i+4:k]+struct.pack('<Ib',cols[0],1)+raw_packet[j:]
        reject('column and sparse',data,'QKV corrections')
        if arm=='slack':
            def edit(i,v):return raw_packet[:i]+v+raw_packet[i+len(v):]
            for code,name in [(1<<22,'reserved'),(25<<16,'oversized band'),(17,'base stride'),(1<<21,'base jumps')]:
                reject(name,edit(9,code.to_bytes(3,'little')),'direction label')
            reject('excluded endpoint',edit(9,bytes([255,255,24])),'direction denominator')
            reject('trimmed stride',edit(9,bytes([0,0,3])),'between ladder points')
            assert len(jump_offsets)==1
            k,m=jump_offsets[0]
            for count in (0,65):reject('jump count '+str(count),edit(k,bytes([count])),'predecessor correction count')
            for z in (-1,0,1<<60):reject('gain '+str(z),edit(k+1,struct.pack('<q',z)),'predecessor support')
            reject('jump column',edit(k+9,struct.pack('<H',1024)),'predecessor support')
            reject('jump value',edit(k+11,bytes([3])),'predecessor support')
            if m>1:reject('jump duplicate',edit(k+12,raw_packet[k+9:k+11]),'predecessor support')
    assert any(q['sparse'] for q in mapped if q['arm']==('hidden' if slack else 'four'))
assert len(digests)==len(paths)+(11 if hidden else 5 if cover else 3 if extended else 6)
write('checked',checks)
print('distinct',len(paths),'checks',len(checks),flush=True)
