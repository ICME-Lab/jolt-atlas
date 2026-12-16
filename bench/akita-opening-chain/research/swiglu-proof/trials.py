"""Run from an isolated scratch folder. Save timings only in an uncontended time run."""
from pathlib import Path
import csv, hashlib, os, re, struct, subprocess, sys, time

kind=sys.argv[1]
binary,data,plans,out=map(lambda p:Path(p).resolve(),sys.argv[2:6])
size=sys.argv[6]
bits=20 if size=='20e' else int(size)
reverse=int(size=='20e')
assert 19<=bits<=23 and kind in ('check','time','replay')
assert os.getenv('RAYON_NUM_THREADS')=='4' and 'AKITA_QA' not in os.environ
results=Path(__file__).resolve().parents[2]/'results'
tag=b'atlas/qwen3/spherical-v16/swiglu/v1'
modes=['virtual','activation']
meta='pre pg pu g u d lookup'.split()
cols=dict(prove='setup read prepare early project hist commit tree end table linear opening warm io extra side early_bytes late_bytes ranges red_bytes opening_bytes packet',
          verify='setup read io project tree end table linear opening warm')

def read(path):
    with (results/path).open() as f:return list(csv.DictReader(f))
def save(stem,rows):
    tmp=out/(stem+'.part')
    with tmp.open('w',newline='') as file:
        w=csv.DictWriter(file,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out/(stem+'.csv'))
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(*parts):
    h=hashlib.sha3_256()
    for b in (tag,*parts):
        if isinstance(b,Path):
            h.update(struct.pack('<Q',b.stat().st_size))
            with b.open('rb') as f:
                while chunk:=f.read(4194304):h.update(chunk)
        else:
            h.update(struct.pack('<Q',len(b)))
            h.update(b)
    return h.digest()

specs=read(f'swiglu-proof/plans-{bits}.csv')
catalogs={}
for r in specs:
    if r['stage']!='pair':continue
    n,mode=int(r['early']),r['mode']
    cat=plans/f'{n}-{mode}-{bits}/pair.akita'
    assert sha(cat)==r['sha256']
    catalogs[n,mode]=cat,digest(cat).hex()
reg=digest(*(data/k for k in meta))
registration=[dict(name=k,bytes=(data/k).stat().st_size,sha256=sha(data/k),registration=reg.hex()) for k in meta]
if kind=='check':save('registration',registration)
else:
    stored=read('swiglu-proof/registration.csv')
    assert all(row=={k:str(v) for k,v in cur.items()} for row,cur in zip(stored,registration,strict=True))
def pin(i,t):
    return digest(reg,struct.pack('<I',t),data/f'h-{i}',data/f'y-{i}').hex()
def command(action,i,t,mode,key):
    cat,catpin=catalogs[15+(t-1).bit_length(),mode]
    return list(map(str,[binary,action,data,i,t,size,mode,cat,catpin,reg.hex(),key]))

def run(req,action):
    start=time.monotonic()
    proc=subprocess.run(['/usr/bin/time','-l',*req],capture_output=True,text=True)
    wall=time.monotonic()-start
    if proc.returncode:raise RuntimeError(proc.stderr[-2000:])
    rss=int(re.search(r'(\d+)\s+maximum resident set size',proc.stderr).group(1))
    act,*values=proc.stdout.strip().splitlines()[-1].split(',')
    row=dict(zip(cols[action].split(),values,strict=True))
    assert act==action
    if action=='prove':
        assert int(row['packet'])==Path('packet').stat().st_size==16+sum(int(row[k+'_bytes']) for k in ['early','late','red','opening'])
        assert int(row['side'])==Path('side').stat().st_size==8+4*(65536+int(row['extra']))
        assert int(row['ranges'])<=int(row['red_bytes'])
    return dict(wall=wall,rss=rss,**row)

def adversarial(mode,t,rows):
    pair=pin(0,t)
    verify=command('verify',0,t,mode,pair)
    def record(case,cmd,ok=False):
        proc=subprocess.run(cmd,capture_output=True,text=True)
        if (proc.returncode==0)!=ok or proc.returncode not in (0,1) or 'panicked' in proc.stderr:
            raise RuntimeError((case,proc.returncode,proc.stderr[-520:]))
        rows.append(dict(mode=mode,case=case,action=cmd[1],accepted=int(ok)))
        print(mode,case,'pass',flush=True)
    record('honest',command('prove',0,t,mode,pair),True)
    record('honest',verify,True)
    side=Path('side')
    packet=Path('packet')
    b=side.read_bytes()
    p=packet.read_bytes()
    assert len(b)>8+4*65537
    def flip(buf,i):
        x=bytearray(buf)
        x[i]^=1
        return bytes(x)
    def patch(path,case,blob,cmd=verify):
        old=path.read_bytes()
        try:
            path.write_bytes(blob)
            record(case,cmd)
        finally:path.write_bytes(old)
    for j,label in [(8,'catalog'),(9,'registration'),(10,'stage')]:
        cmd=verify.copy()
        cmd[j]='0'*64
        record('wrong_'+label,cmd)
    if bits==20:
        swap=verify.copy()
        swap[5]='20' if reverse else '20e'
        record('other_geometry',swap)
    record('other_mode',command('verify',0,t,modes[1-modes.index(mode)],pair))
    cmd=verify.copy()
    cmd[4]=str(t+1)
    record('wrong_length',cmd)
    for name in ('h-0','y-0'):
        path=data/name
        old=path.read_bytes()
        try:
            path.write_bytes(flip(old,0))
            record(name+'_old_pin',verify)
            key=pin(0,t)
            record(name+'_fresh_pin',command('verify',0,t,mode,key))
            if name=='y-0':record('changed_output',command('prove',0,t,mode,key))
        finally:path.write_bytes(old)
    patch(data/'h-0','out_of_ball',b'\xff\x7f'+(data/'h-0').read_bytes()[2:],
          command('verify',0,t,mode,digest(reg,struct.pack('<I',t),b'\xff\x7f'+(data/'h-0').read_bytes()[2:],data/'y-0').hex()))
    patch(side,'sum',flip(b,0))
    patch(side,'counts',flip(b,8))
    counts=list(struct.unpack_from('<65536I',b,8))
    j=max(range(len(counts)),key=counts.__getitem__)
    counts[j]-=1
    counts[(j+1)%len(counts)]+=1
    patch(side,'balanced_count_change',b[:8]+struct.pack('<65536I',*counts)+b[8+4*65536:])
    patch(side,'duplicate_exception',b[:-4]+b[-8:-4])
    patch(side,'exception_inside_dense',b[:-4]+bytes(4))
    patch(side,'missing_exception',b[:-4])
    patch(side,'partial_exception',b[:-1])
    off=0
    for name in ('early','late','reductions','opening'):
        length=struct.unpack_from('<I',p,off)[0]
        assert length>8
        patch(packet,name,flip(p,off+4+length//2))
        off+=4+length
    assert off==len(p)
    patch(packet,'oversized_frame',b'\xff'*4+p[4:])
    patch(packet,'truncated',p[:-1])
    patch(packet,'trailing',p+b'\0')
    assert pin(0,t)==pair and packet.read_bytes()==p and side.read_bytes()==b
    record('restored',verify,True)

if kind=='check':
    rows=[]
    for mode in modes:adversarial(mode,137,rows)
    save(f'checks-{size}',rows)
else:
    panel=read('answer-proof/fixed.csv')
    fixtures=[r for r in read('swiglu-quality/items.csv') if r['mode']=='v16']
    assert len(panel)==len(fixtures)==64
    trials={k:[] for k in cols}
    for i,(r,v) in enumerate(zip(panel,fixtures,strict=True)):
        t=int(r['inputs'])
        assert i==int(v['index'])==int(r['index']) and v['item']==r['item'] and int(v['t'])==t
        assert t==int(r['prompt'])+int(r['response'])-1
        if kind=='replay' and str(i) not in sys.argv[7:]:continue
        assert all(sha(data/f'{k}-{i}')==v[k+'_sha256'] for k in ('h','y'))
        key=pin(i,t)
        for j,mode in enumerate(modes[::1-2*((i+reverse)%2)]):
            for action in cols:
                row=run(command(action,i,t,mode,key),action)
                if action=='prove':
                    assert int(row['extra'])==int(v[f'exc{bits-reverse}'])
                trials[action].append(dict(index=i,item=r['item'],inputs=t,padded=1<<(t-1).bit_length(),stage=key,order=j,mode=mode,**row))
                print(i,mode,action,row['warm'],flush=True)
        if kind=='time':
            for action,records in trials.items():save(f'{action}-{size}',records)
