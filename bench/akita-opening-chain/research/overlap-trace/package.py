"""I0255. Change scheduling of the pinned 48-layer computation."""
import hashlib,io,tarfile,sys
from pathlib import Path
here=Path(__file__).resolve().parent
def edit(raw,*pairs):
    code=raw.decode()
    for a,b in pairs:
        assert code.count(a)==1,a
        code=code.replace(a,b)
    compile(code,'worker','exec')
    return code.encode()

def pipeline(live):
    return edit(live,
        ('''    tx(b'C')
    if keys is None:''','''    first=keys is None
    if first:
        tx(b'C')'''),
        ('''    transformed=sync()
    tx(memoryview''','''    transformed=sync()
    if not first:
        drain()
        tx(b'C')
    tx(memoryview'''),
        ('''    registry[l],fresh,transformed=commit(w)''','''    old=paused
    registry[l],fresh,transformed=commit(w)
    wait=paused-old'''),
        ('commit_s=end-transformed,before_s=end-start','commit_s=end-transformed-wait,before_s=end-start-wait'),
        ('''    assert acc
    n,=struct''','''        if len(acc)==1:yield
    assert acc
    n,=struct'''),
        ('def prove(l,model):','''pending=None
paused=0
def drain():
    global pending,paused
    assert pending is not None
    start=sync()
    try:pending.send(start)
    except StopIteration:pass
    else:raise AssertionError('second suspension')
    pending=None
    paused+=sync()-start

def prove(l,model):
    global pending
    assert pending is None
    pending=submit(l,model)
    next(pending)

def submit(l,model):'''),
        ('''    proof,scans=opening(w,statement,payload,l in (0,1,3))
    opened=sync()''','''    op=opening(w,statement,payload,l in (0,1,3))
    next(op)
    sent=sync()
    resume=yield
    try:next(op)
    except StopIteration as done:proof,scans=done.value
    else:raise AssertionError('unexpected response pause')
    opened=sync()
    gap=resume-sent'''),
        ('''opening_s=opened-packed,
        after_s=opened-start,extra_s=info['before_s']+opened-start''','''opening_s=opened-packed-gap,
        request_s=sent-packed,overlap_s=gap,wait_s=opened-resume,
        after_s=opened-start-gap,extra_s=info['before_s']+opened-start-gap'''))
def package(prior,work):
    before=(prior/'inputs.sha256').read_bytes()
    assert before==(here.parents[1]/'results/live-trace/all/inputs.sha256').read_bytes()
    files={}
    for line in before.decode().splitlines():
        k,name=line.split()
        b=(prior/name).read_bytes()
        assert hashlib.sha256(b).hexdigest()==k
        files[name]=b
    assert files['layers.bin']==bytes(range(48))
    files['live.py']=pipeline(files['live.py'])
    files['trace.py']=edit(files['trace.py'],('    anchors=model.finish()','''    anchors=model.finish()
    worker.live.drain()
    assert worker.live.pending is None'''))
    files['inputs.sha256']=''.join(hashlib.sha256(v).hexdigest()+'  '+k+'\n' for k,v in files.items()).encode()
    (work/'inputs.sha256').write_bytes(files['inputs.sha256'])
    with tarfile.open(work/'bundle.tar','w:xz',preset=3) as ar:
        for name,raw in files.items():
            f=tarfile.TarInfo(name)
            f.mode=0o755 if name in ('pool','opening') else 0o644
            f.size=len(raw)
            ar.addfile(f,io.BytesIO(raw))
    print('archive',len(files),hashlib.sha256((work/'bundle.tar').read_bytes()).hexdigest())
if __name__=='__main__':package(*map(Path,sys.argv[1:]))
