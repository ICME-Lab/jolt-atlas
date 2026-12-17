# Appended to the mounted I0566 worker with the I0572 measurement decoder.
import ast,re
from collections import Counter,defaultdict
work=[];messages=[]
import ctypes
# Resolve the CBLAS ABI once. Use a fresh process with the same four-thread budget.
libs=Path(np.__file__).resolve().parent.parent/'numpy.libs'
def blas():
    for lib in sorted(libs.glob('*openblas*.so*'))+[Path('libopenblas.so.0'),Path('libblas.so.3')]:
        try:h=ctypes.CDLL(str(lib))
        except OSError:continue
        for fn in ('scipy_cblas_sgemm64_','cblas_sgemm64_','scipy_cblas_sgemm','cblas_sgemm'):
            if hasattr(h,fn):return str(lib),fn
    return '',''
lib,fn=blas()
info.update(blas=Path(lib).name,sgemm=fn,blas_threads=4)
os.environ.update(CPU_BLAS=lib,CPU_SGEMM=fn,LD_LIBRARY_PATH=str(libs)+':'+os.environ['LD_LIBRARY_PATH'])
for name in ['meter','slabs','cpu']:
    info[name+"_binary_sha256"]=sha(Path(name).read_bytes())
save('machine.json',info)
case=Path('tied')
for name in ['private','catalog','grid.ptx']:(case/name).symlink_to(root/name)
(case/'public/model').symlink_to(root/'public/model')
(case/'reader').mkdir()
for name in ('public','catalog'):(case/'reader'/name).symlink_to(root/case/name)
assert not (case/'reader/private').exists()
refT={tuple(row[t] for t in ['item','mode','arm','cap']):row for row in json.loads(read('tied.json'))}
def command(folder,exe,args,op,detail):
    env=dict(os.environ,AKITA_ROOT='0' if exe=='cpu' else '2')
    env.pop('CUDA_PROFILE',None)
    if detail==-2 and op=='prove':env['CUDA_PROFILE']='1'
    if exe=='cpu':env.update(OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='')
    env.pop('DETAIL',None)
    if detail==1:env['DETAIL']='1'
    t=time.perf_counter()
    p=sp.run([root/exe,op,*args],cwd=folder,env=env,capture_output=True,text=True)
    wall=time.perf_counter()-t
    assert p.returncode==0,(op,args[-3:],p.returncode,p.stderr[-1100:])
    result=dict(zip(cols,p.stdout.strip().splitlines()[-1].split(','),strict=True))
    assert result.pop('action')==op
    if op=='prove':
        for label,fields in [('setup','device_setup static_h2d resident'),('cuda','launches h2d d2h peak')]:
            values=['']*len(fields.split()) if exe=='cpu' else re.search('^'+label+',(.*)$',p.stderr,re.M)[1].split(',')
            result.update(zip(fields.split(),values,strict=True))
        for k in ['packing','sparse']:
            times=[float(line.split(',')[-1]) for line in p.stderr.splitlines() if line.startswith(k+',')]
            assert times
            result[k]=sum(times)
        if exe=='slabs':
            result['readbacks']=re.search('^readbacks,(.*)$',p.stderr,re.M)[1]
            result.update(zip(['local','remaining','local_s'],re.search('^local,(.*)$',p.stderr,re.M)[1].split(','),strict=True))
            result.update(zip(['centers','slots','plan','form','fold'],re.search('^join,(.*)$',p.stderr,re.M)[1].split(','),strict=True))
    result['wall']=wall
    return result,p.stderr
# Keep a private rolling snapshot of the completed counters on the separate mount.
# The guarded controller already retrieves and removes this job-specific archive.
import io,tarfile
assert re.fullmatch('grid-[0-9a-f]{12}',root.name)
checkpoint=folder/('.'+root.name+'.tar.gz')
assert not checkpoint.exists()
def snapshot():
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w:gz',compresslevel=1) as f:
        for p in sorted(out.iterdir()):
            assert p.is_file() and p.suffix in ('.csv','.json')
            f.add(p,arcname=str(p))
    tmp=checkpoint.with_suffix('.part')
    with tmp.open('xb') as f:
        f.write(buf.getvalue())
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(checkpoint)
    return sha(buf.getvalue())
def trial(i,j,rep,detail,variant=None,cpu=False):
    mode=data['modes'][j]
    args=[catalog,pin,str(j),i];base=root
    r=data['cases'][i+'-'+str(j)]
    exe='cpu' if cpu else 'readout' if detail<0 else 'meter'
    if variant:
        base=case;exe='slabs';arm,cap=variant
        r=refT[i,mode,arm,cap];args.extend([arm,cap])
    a,text=command(base,exe,args,'prove',detail)
    path=base/'reader/packet'
    (base/'packet').replace(path)
    packet=path.read_bytes()
    assert len(packet)==int(r['wire']) and sha(packet)==r['packet_sha256'],(i,j,variant,len(packet),sha(packet))
    v,reader_log=command(base/'reader','slabs' if variant else 'readout',args,'verify',0)
    for k in cols[14:]:assert a[k]==v[k]==r[k],(k,a[k],v[k],r[k])
    k=4+struct.unpack_from('<I',packet)[0]
    f=packet[k+4:k+4+struct.unpack_from('<I',packet,k)[0]]
    policy=evaluate(Path('public',i).read_bytes(),f)
    for k in ['decisions_sha256','proposal_sha256']:assert policy[k]==data['samples'][i][k]
    for k in ['mismatch','first_or_end']:assert str(policy[k])==r[k]
    row=dict(exe=exe,item=i,mode=mode,rep=rep,detail=detail,wire=len(packet),packet_sha256=sha(packet),
             reader_s=v['warm'],reader_edges=v['edges'],reader_wall=v['wall'],
             reader_opening=v['opening'],mismatch=policy['mismatch'],decisions_sha256=policy['decisions_sha256'],**a)
    if variant:
        for k in ['centers','slots']:assert a[k]==r[k]
        assert a['local']==r['author_local']==r['reader_local']
        assert int(a['local'])+int(a['remaining'])==int(a['original'])
        assert a['readbacks']==r['device_rounds']
        row.update(arm=arm,cap=cap,draws=r['draws'],tree_bytes=r['tree_bytes'])
        row['reader_local_s']=re.search('^local,.*?,.*?,(.*)$',reader_log,re.M)[1]
        note('slabs',row)
    else:
        if detail==-2:
            events=re.findall(r'^kernel,([^,]+),(\d+),(.+)$',text,re.M)
            assert len(events)>5
            for kernel,n,ms in events:
                note('kernels',dict(item=i,mode=mode,kernel=kernel,calls=n,ms=ms))
        if detail>=0:
            work.clear();messages.clear()
            stats=decode(i,mode,rep,detail,r,text)
            for v0 in work:note('work',dict(exe=exe,**v0))
            for v0 in messages:note('messages',dict(exe=exe,**v0))
            for name,piece in zip(['app','opening'],text.split('duplex,app,1'),strict=True):
                stamps=re.findall(r'^message,4,32,(\d+),(\d+)$',piece,re.M)
                stats[name+'_32_calls']=len(stamps)
                stats[name+'_32_perm']=sum(int(p) for p,t in stamps)
                stats[name+'_32_ns']=sum(int(t) for p,t in stamps)
            assert stats['sumcheck_calls']==353
            note('times',dict(exe=exe,**stats))
        note('control',row)
    digest=snapshot()
    print('pass',exe,i,mode,rep,detail,variant,a['product'],a['opening'],a['warm'],digest,flush=True)

focus=[('1245',0),('525',1),('1245',1),('525',0)]
print('BLAS',info['blas'],fn,flush=True)
for rep in range(3):
    for i,j in ([] if resume_controls and rep==0 else focus[rep:]+focus[:rep]):
        k=(rep+focus.index((i,j)))%3
        order=['readout','cpu','meter']
        for exe in order[k:]+order[:k]:
            assert fn
            trial(i,j,rep,-1 if exe=='readout' else 0,cpu=exe=='cpu')
    if rep==0 and not resume_controls:
        for i,j in focus:
            trial(i,j,rep,1)
            if i=='1245':trial(i,j,rep,-2)
        trial('1007',3,rep,0)
    # Rotate the three direct arms through all three positions for each size.
    # The two long dyadic caps provide a control with identical slab widths.
    for b,(i,j) in enumerate([('1245',0),('525',0),('1245',1)]):
        variants=[('stars','21'),('stars','24'),('local','24')]
        k=(rep+b)%3
        for v in variants[k:]+variants[:k]:trial(i,j,rep,-1,v)
print('complete',flush=True)
