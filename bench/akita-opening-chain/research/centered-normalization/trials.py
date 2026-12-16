"""I0517. One process per proof and reader. Keep each case and failed attempt."""
import csv, hashlib, os, re, shutil, statistics, struct, subprocess, sys, time
from pathlib import Path

exe,root=map(lambda p:Path(p).resolve(),sys.argv[1:3])
stages=sys.argv[3:]
here=Path(__file__).resolve().parent
out=here.parents[1]/'results/centered-normalization'
ref={(r['case'],r['rule']):r for r in csv.DictReader((out/'reference.csv').open())}
os.environ.update(RAYON_NUM_THREADS='4',RUST_MIN_STACK='67108864',VECLIB_MAXIMUM_THREADS='1')
root.mkdir(exist_ok=True)
os.chdir(root)
packet=root/'packet'
def sha(v):
    return hashlib.sha256(v).hexdigest()
def write(name,rows):
    path=out/(name+'.csv')
    temp=path.with_suffix('.part')
    with temp.open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)

def command(args):
    p=subprocess.run([exe,*args],capture_output=True,text=True)
    if p.returncode:raise RuntimeError((args,p.returncode,p.stderr[-850:]))
    return p.stdout.strip().splitlines()[-1]

def schema(case,mode):
    rule='old' if mode in ('legacy','centered') else 'switch'
    row=ref[case,rule]
    data=root/'data'/case
    catalog=root/('plan-'+row['T']+'-'+row['cols']+'.akita')
    return [data,mode,row['t'],row['hp'],catalog],row

def run(case,mode,action,reader=True):
    args,row=schema(case,mode)
    pin,receipt=pins[case,row['rule']]
    if action=='verify' and reader:
        args[0]=root/'public'/case
    return [action,*args,pin,receipt]

def register():
    plans={}
    rows=[]
    for (case,rule),data in ref.items():
        args,_=schema(case,'legacy' if rule=='old' else 'single')
        public=root/'public'/case
        public.mkdir(parents=True,exist_ok=True)
        for file in ['gain',rule+'.dir']:
            src=args[0]/file
            assert sha(src.read_bytes())==data['gain' if file=='gain' else 'directory']
            shutil.copyfile(src,public/file)
        assert all(v.name in ('gain','old.dir','switch.dir') for v in public.iterdir())
        path=args[-1]
        if path not in plans:
            plans[path]=command(['plan',*args])
        pin=plans[path]
        before=time.monotonic()
        receipt=command(['register',*args,pin])
        elapsed=time.monotonic()-before
        assert len(pin)==len(receipt)==64
        rows.append(dict(case=case,rule=rule,T=data['T'],cols=data['cols'],pin=pin,receipt=receipt,
                         catalog=path.stat().st_size,register_wall=elapsed))
        print('registered',case,rule,data['T'],data['cols'],round(elapsed,3),flush=True)
    write('registered',rows)
    return rows

def check(case):
    tests=[]
    def one(label,mode,args,expected=1,text=''):
        p=subprocess.run([exe,*args],capture_output=True,text=True)
        assert p.returncode==expected and 'panicked' not in p.stderr and text in p.stderr,(label,p.returncode,p.stderr[-512:])
        tests.append(dict(case=case,mode=mode,label=label,action=args[0],status=p.returncode,accepted=int(not expected),
                     reason=p.stderr.splitlines()[0].replace('Error: ','')[:110] if expected else ''))
        print('control',mode,label,tests[-1]['reason'],flush=True)
    for mode in ('legacy','centered','single','fallback'):
        cmd=run(case,mode,'prove')
        read=run(case,mode,'verify')
        one('honest',mode,cmd,0)
        one('independent reader',mode,read,0)
        data=packet.read_bytes()
        frames=[]
        i=0
        for _ in range(5):
            size=struct.unpack_from('<I',data,i)[0]
            frames.append((i+4,size))
            i+=4+size
        assert i==len(data)
        for name,(start,n) in zip(('commit','side','responses','reduction','opening'),frames):
            if not n:continue
            a=bytearray(data)
            a[start+n//2]^=1
            packet.write_bytes(a)
            one('alter '+name,mode,read)
        pos=frames[1][0]
        row=schema(case,mode)[1]
        T=int(row['T'])
        changed=bytearray(data)
        changed[pos+8*((56*T)+(56^int(row['t'])))]=1
        packet.write_bytes(changed)
        one('moved padding',mode,read,text='padding energy')
        nside=frames[1][1]
        direct=mode in ('legacy','fallback')
        start=pos+nside-(1024 if direct else min(T,256)//8)-4*65536
        altered=bytearray(data)
        altered[start]^=1
        packet.write_bytes(altered)
        one('count sum',mode,read,text='histogram length')
        if not direct:
            a=bytearray(data)
            a[pos+nside-1]^=1
            packet.write_bytes(a)
            one('wrong parity',mode,read)
            a=bytearray(data)
            struct.pack_into('<i',a,frames[2][0],1<<26)
            packet.write_bytes(a)
            one('answer cap',mode,read,text='answer magnitude')
        if mode=='single':
            a=bytearray(data)
            a[pos+8*57*T:start]=b'\xff'*(start-pos-8*57*T)
            packet.write_bytes(a)
            one('alter all wide indices',mode,read)
        for name,payload in (('trailer',data+b'\x00'),('cut',data[:-1])):
            packet.write_bytes(payload)
            one(name,mode,read)
        packet.write_bytes(data)
        one('wrong receipt',mode,read[:-1]+['0'*64],text='changed statement')
        one('wrong catalog',mode,read[:-2]+['0'*64,read[-1]],text='schedule pin')
        public=Path(read[1])
        for name in ['gain',row['rule']+'.dir']:
            f=public/name
            b=f.read_bytes()
            f.write_bytes(bytes([b[0]^1])+b[1:])
            try:one('changed '+name,mode,read)
            finally:f.write_bytes(b)
        one('fresh wrong energy',mode,['false_energy',*cmd[1:]],text='channel identity')
        if direct:one('fresh high histogram',mode,['false_high',*cmd[1:]],text='channel identity')
        else:one('fresh wrong answer',mode,['false_reply',*cmd[1:]],text='channel identity')
        if mode=='legacy':
            # The expected commitment remains the independent packed group.
            # Register a different gain. The false writer still evaluates the original one.
            path=root/'other'
            path.mkdir(exist_ok=True)
            src=cmd[1]
            for n in ('x','old.dir','old.ref'):
                if not (path/n).exists(): (path/n).symlink_to(src/n)
            if not (path/'true').exists(): (path/'true').symlink_to(src)
            (path/'gain').write_bytes(bytes(4*57*1024))
            alt=command(['register',path,*cmd[2:-1]])
            one('fresh gain disagreement',mode,['false_gain',path,*cmd[2:-1],alt],text='channel identity')
        if not direct:
            one('forced overflow',mode,['overflow',*cmd[1:]],74,'overflow,')
            exact='legacy' if mode=='centered' else 'fallback'
            one('direct after overflow',mode,run(case,exact,'prove'),0)
            one('reader after overflow',mode,run(case,exact,'verify'),0)
        else:one('reader restored',mode,read,0)
        write('checks',tests)
    return tests

keys='setup read io prepare commit support product time_channel transpose scatter opening warm'.split()
fees='peak index_bytes support_bytes side_bytes reply_bytes commitment_bytes reduction_bytes opening_bytes'.split()
def record(case,mode,action,attempt):
    before=time.monotonic()
    p=subprocess.run(['/usr/bin/time','-l',exe,*run(case,mode,action)],capture_output=True,text=True)
    wall=time.monotonic()-before
    if p.returncode==74 and action=='prove' and attempt==0:
        _,peak,spent,n=p.stderr.splitlines()[0].split(',')
        return dict(case=case,mode=mode,peak=peak,cpu=spent,wall=wall,support_bytes=n)
    if p.returncode:raise RuntimeError((case,mode,action,p.returncode,p.stderr[:1000]))
    rss=int(re.search(r'(\d+)\s+maximum resident set size',p.stderr).group(1))
    act,*y=p.stdout.strip().splitlines()[-1].split(',')
    assert act==action
    v=dict(zip(keys+(fees if action=='prove' else []),y,strict=True))
    return dict(wall=wall,rss=rss,**v)
def trials(cases,repeats):
    rows=[]
    failures=[]
    for case in cases:
        for r in range(repeats):
            m=['legacy','centered','single']
            if r>=3:m.reverse()
            for order,mode in enumerate(m[r%3:]+m[:r%3]):
                status=mode
                attempt=0
                y=record(case,status,'prove',attempt)
                failed=0.
                if 'cpu' in y:
                    failures.append(dict(round=r,**y))
                    write('failures',failures)
                    failed=float(y['cpu'])
                    status='legacy' if mode=='centered' else 'fallback'
                    attempt=1
                    y=record(case,status,'prove',attempt)
                verify=record(case,status,'verify',attempt)
                size=packet.stat().st_size
                assert size==20+sum(int(y[k]) for k in fees[3:])
                a=schema(case,mode)[1]
                tt=int(a['T'])
                direct=status in ('legacy','fallback')
                labels=4 if direct else 2 if status=='centered' else 1
                assert int(y['reply_bytes'])==(0 if direct else min(tt,256)*512)
                assert int(y['support_bytes'])==(0 if direct else 16*114*1024*tt//min(tt,256))
                row=dict(case=case,round=r,order=order,mode=mode,effective=status,fail_cost=failed,
                     t=a['t'],T=tt,cols=a['cols'],active=a['occupied'],
                     occurrences=tt*1024*(64*labels+int(direct)*int(a['hp'])),source_words=tt*1024*int(a['cols']),
                     packet=size,statement=14592+32,author=failed+float(y['warm']),reader=float(verify['warm']),
                     **y,**{'v_'+k:v for k,v in verify.items()})
                rows.append(row)
                write('trials',rows)
                print(case,r,mode,round(row['author'],4),round(row['reader'],4),round(row['rss']/2**30,2),size,flush=True)
    return rows
def summary(rows):
    ans=[]
    for case in dict.fromkeys(r['case'] for r in rows):
        group=[x for x in rows if x['case']==case]
        for mode in ('legacy','centered','single'):
            part=[v for v in group if v['mode']==mode]
            old=[v for v in group if v['mode']=='legacy']
            median=lambda z:statistics.median(map(float,z))
            item=dict(case=case,mode=mode,runs=len(part))
            for k in ['author','reader','packet','rss','v_rss','wall','v_wall']+keys+['v_'+k for k in keys]+fees:
                item[k]=median(v[k] for v in part)
            for k in ['author','reader','packet','rss','wall']:
                ratio=[float(u[k])/float(v[k]) for u,v in zip(part,old,strict=True)]
                item[k+'_ratio']=median(ratio)
                item[k+'_min']=min(ratio)
                item[k+'_max']=max(ratio)
            ans.append(item)
    write('summary',ans)
pins={}
r=register() if 'register' in stages else list(csv.DictReader((out/'registered.csv').open()))
for a in r:pins[a['case'],a['rule']]=a['pin'],a['receipt']
if 'check' in stages:check('p54')
if 'trials' in stages:
    summary(trials(list(dict.fromkeys(case for case,rule in ref)),3))
elif 'summary' in stages:summary(list(csv.DictReader((out/'trials.csv').open())))
