"""One public input per real length. Only the occurrence layout changes."""
import csv,hashlib,json,os,re,statistics,struct,subprocess,sys,time
from pathlib import Path
import numpy as np
binary,source,dest=map(lambda s:Path(s).resolve(),sys.argv[1:])
assert os.getenv('RAYON_NUM_THREADS')=='4'
def save(name,rows):
    with (dest/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def pin(f):
    h=hashlib.sha3_256()
    for x in (b'atlas/research/qwen3-g26/public-attention/strips-17/v1',Path(f).read_bytes()):
        h.update(struct.pack('<Q',len(x)))
        h.update(x)
    return h.hexdigest()
def price(n):
    b=[]
    while n:
        i=min(21,n.bit_length()-1)
        n-=1<<i
        b.append(i)
    return sum(16*(i*i+4*i+2) for i in b),len(b)

assert sha('late.akita')=='d8d21472c41cf1b3c71e4d82dfb18268275acd0e4a74fe6b55fa716e7569cc42'
files=[r for r in csv.DictReader((dest.parent/'sink-quality'/'fixtures.csv').open()) if r['mode']=='full']
assert len(files)==6 and all(sha(source/r['name'])==r['sha256'] for r in files)
folder=Path('prefix')
folder.mkdir(exist_ok=True)
for k in ('e','mask'):
    if not (folder/k).exists():(folder/k).symlink_to(source/k)
    assert (folder/k).resolve()==(source/k).resolve()
assert (source/'mask').read_bytes()==bytes(224)
names=['padded','exact','slack']
cmd=[binary,'prove',folder,pin('late.akita'),pin(source/'e')]
cols={'prove':'setup read prepare projection histogram commit tree terminal table opening warm io live slots blocks advice commitment reduction pcs packet',
      'verify':'setup read io projection tree terminal table opening warm'}
def run(t,v,k,j,action):
    args=[*cmd,str(t),str(v)]
    args[1]=action
    tick=time.monotonic()
    proc=subprocess.run(['/usr/bin/time','-l',*args],text=True,capture_output=True)
    dt=time.monotonic()-tick
    if proc.returncode:raise RuntimeError((args,proc.stderr[-1200:]))
    act,*data=proc.stdout.strip().splitlines()[-1].split(',')
    assert act==action
    rss=int(re.search(r'(\d+)\s+maximum resident set size',proc.stderr).group(1))
    row=dict(t=t,layout=names[v],trial=k,position=j,rss=rss,wall=dt)
    for key,val in zip(cols[act].split(),data,strict=True):row[key]=int(val) if val.isdecimal() else float(val)
    row.update(side_hash=sha('side'),proof_hash=sha('packet'))
    if act=='prove':
        N=224*t*(t+1)
        P=1<<(t-1).bit_length()
        options={(N+(1<<i)-1)>>i<<i for i in range(22)}
        best=min((s for s in options if s*100<=101*N),key=lambda s:(price(s)[0],s))
        S=[224*P*P+256*P,N,best][v]
        assert (row['live'],row['slots'])==(N,S)
        assert (row['reduction']-560,row['blocks'])==price(S)
        assert row['advice']==448*t*518==Path('side').stat().st_size
        assert row['packet']==12+sum(row[q] for q in ('commitment','reduction','pcs'))==Path('packet').stat().st_size
        row['wire']=row['advice']+row['packet']
    print(act,t,names[v],k,round(row['warm'],4),round(dt,4),flush=True)
    return row

trials,readers,checks,hashes=[],[],[],[]
for t in (345,273,427,512,609):
    for key in 'qkvy':
        a=np.memmap(source/key,dtype='<i2' if key in 'qk' else '<i4',mode='r').reshape(-1,1024,128)
        a[:,:t].tofile(folder/key)
        hashes.append(dict(t=t,name=key,bytes=(folder/key).stat().st_size,sha256=sha(folder/key)))
    save('fixtures',hashes)
    orders=[[0,1,2],[1,2,0],[2,0,1]] if t==345 else [[0,2],[2,0]]*2
    for k,order in enumerate(orders):
        for j,v in enumerate(order):
            f=Path(f'trial-{t}-{k}-{v}.json')
            if f.exists():w,r=json.loads(f.read_text())
            else:
                w=run(t,v,k,j,'prove')
                r=run(t,v,k,j,'verify')
                assert all(w[z]==r[z] for z in ('side_hash','proof_hash'))
                f.write_text(json.dumps([w,r]))
            trials.append(w)
            readers.append(r)
            save('prove',trials)
            save('verify',readers)
    assert len({r['side_hash'] for r in trials if r['t']==t})==1
    if sha('packet')==w['proof_hash']:
        wrong=[*cmd,str(t),str((v+1)%3)]
        wrong[1]='verify'
        proc=subprocess.run(wrong,text=True,capture_output=True)
        assert proc.returncode==1 and 'Error:' in proc.stderr and 'panicked' not in proc.stderr
        checks.append(dict(t=t,layout=names[v],rejected=names[(v+1)%3],diagnostic=proc.stderr.split('Error:')[-1].strip()[:120]))
        save('tamper',checks)
summary=[]
for action,rs in [('prove',trials),('verify',readers)]:
    for t in sorted({r['t'] for r in rs}):
        for v in (['exact','slack'] if t==345 else ['slack']):
            for key in [k for k in rs[0] if k not in ('t','layout','trial','position','side_hash','proof_hash')]:
                a,b=[[r[key] for r in rs if r['layout']==s and r['t']==t] for s in ('padded',v)]
                med=statistics.median
                ratios=[x/y for x,y in zip(a,b,strict=True) if y]
                summary.append(dict(action=action,t=t,variant=v,metric=key,padded=med(a),alternative=med(b),
                     median_ratio=med(ratios) if ratios else '',ratio_medians=med(a)/med(b) if med(b) else '',
                     low=min(ratios,default=''),high=max(ratios,default='')))
save('summary',summary)
print('passed',len(trials),len(checks))
