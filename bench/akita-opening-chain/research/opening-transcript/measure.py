"""Replay the O0269 workload with the original domain and unmodified reader."""
import ast,csv,hashlib,os,re,shutil,subprocess,sys
from pathlib import Path
from collections import defaultdict,Counter
b,v,out=map(Path,sys.argv[1:4])
if not __debug__:raise RuntimeError('assertions required')
def load(n):
    with (out.parent/n).open() as f:return list(csv.DictReader(f))
def save(n,rows):
    with (out/(n+'.csv')).open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
reg,=load('vocabulary-proof/registration.csv')
cases={(r['item'],r['mode']):r for r in load('split-opening/trials.csv')}
assert len(cases)==24
reader=b/'reader'
reader.mkdir(exist_ok=True)
for root in [b,reader]:
    for name in ['public','catalog']+(['private'] if root==b else []):
        if not (root/name).exists():(root/name).symlink_to(v/name)
assert not (reader/'private').exists()
exe=b/'build/target/release/vocabulary-proof'
names=['direct','dyadic','exact32','affine32','exact16','matched']
def execute(key,rep,detail):
    item,mode=key
    r=cases[key]
    args=[reg['catalog_sha3'],reg['model_sha3'],str(names.index(mode)),item]
    env=dict(os.environ,AKITA_ROOT='2',RAYON_NUM_THREADS='4',RUST_MIN_STACK='67108864',VECLIB_MAXIMUM_THREADS='1')
    env.pop('DETAIL',None)
    if detail:env['DETAIL']='1'
    name=f'{item}-{mode}-{rep}-{detail}'
    log=b/(name+'.log')
    if not log.exists():
        proc=subprocess.run([exe,'prove',*args],cwd=b,env=env,capture_output=True,text=True)
        assert proc.returncode==0,(name,proc.stderr[-520:])
        packet=(b/'packet').read_bytes()
        assert len(packet)==int(r['wire']) and hashlib.sha256(packet).hexdigest()==r['packet_sha256']
        shutil.move(b/'packet',reader/'packet')
        subprocess.run([v/'original','verify',*args],cwd=reader,env=env,check=True,stdout=subprocess.DEVNULL)
        log.write_text(proc.stderr)
    text=log.read_text()
    stats={}
    for op,w,k in re.findall(r'^duplex,(\w+),(\d),(.*)$',text,re.M):
        stats[op,int(w)]=ast.literal_eval(k)
    assert len(stats)==4 and not any(stats['app',1])
    data=dict(item=item,mode=mode,rep=rep,detail=detail,packet_sha256=r['packet_sha256'])
    for k in ['packing','sparse','native']:
        data[k]=sum(float(s.split(',')[-1]) for s in text.splitlines() if s.startswith(k+','))
    data['rest']=data['native']-data['packing']-data['sparse']
    phases=Counter()
    for lab,dt in re.findall(r'^phase,(\w+),(\d+)',text,re.M):phases[lab]+=int(dt)
    for k in ['stage1_sumcheck','stage2_sumcheck','stage3_sumcheck','commit_w_level','fold_grind_live_replay']:
        data[k]=phases[k]/1e9
    hist=defaultdict(Counter)
    for preview,bits,n,ns,site in re.findall(r'^work,(\w+),(\d+),(\d+),(\d+),(.*)$',text,re.M):
        family=site.split()[0]
        if family=='SumcheckRound':family+='_'+re.search(r'protocol: (\w+)',site)[1]
        if preview=='true':
            assert family=='FoldChallengeWork'
            family='preview'
        e=hist[family,int(bits)]
        e['calls']+=1;e['ns']+=int(ns)
        if family!='preview':e['candidates']+=int(n)+1
        e['max_ns']=max(e['max_ns'],int(ns))
    attempts=sum(e['calls'] for (k,_),e in hist.items() if k=='preview')
    accepted=sum(e['calls'] for (k,_),e in hist.items() if k=='FoldChallengeWork')
    assert attempts>=accepted
    data['rejected_folds']=attempts-accepted
    for (family,bits),e in sorted(hist.items()):
        work.append(dict(item=item,mode=mode,rep=rep,detail=detail,family=family,bits=bits,calls=e['calls'],
                    candidates='' if family=='preview' else e['candidates'],time_ns=e['ns'],max_ns=e['max_ns']))
    for label,pred in [('sumcheck',lambda x:x.startswith('Sumcheck')),('ring',lambda x:x=='RingSwitchAlpha'),('all',lambda x:True)]:
        a=[e for (k,i),e in hist.items() if pred(k)]
        data[label+'_calls']=sum(e['calls'] for e in a)-sum(e['calls'] for (k,i),e in hist.items() if k=='preview' and pred(k))
        data[label+'_candidates']=sum(e['candidates'] for e in a)
        data[label+'_s']=sum(e['ns'] for e in a)/1e9
    # Every trial absorbs and checks its winning nonce once more. Both
    # the preview and the adoption squeeze a 32-byte state fingerprint.
    data['all_calls']+=attempts-accepted
    a=stats['opening',1]
    assert a[4]==a[0]+attempts+accepted and a[1]==8*a[0] and a[5]==a[1]+32*(attempts+accepted)
    data['retry_candidates']=a[0]-data['all_calls']-data['all_candidates']
    assert data['retry_candidates']>=attempts-accepted and (attempts>accepted or data['retry_candidates']==0)
    data['all_candidates']+=data['retry_candidates']
    for (op,w),vals in sorted(stats.items()):
        if op=='app' and w:continue
        for k,x in zip('absorb bytes_in in_perm in_ns squeeze bytes_out out_perm out_ns'.split(),vals,strict=True):
            data[('work' if w else op)+'_'+k]=x
    for lab,section in zip(['app','opening'],[text.split('duplex,app')[0],text.split('duplex,app,1')[-1]],strict=True):
        c=Counter()
        for k,n,p,ns in re.findall(r'^message,(\d+),(\d+),(\d+),(\d+)',section,re.M):
            c[int(k),int(n),int(p)]+=1
        for (k,n,p),count in sorted(c.items()):
            messages.append(dict(item=item,mode=mode,rep=rep,detail=detail,interval=lab,direction='in' if k==0 else 'out',size=n,permutations=p,count=count))
    print(name,data['rest'],data['sumcheck_calls'],data['all_candidates'],data['all_s'],data['opening_out_perm'],flush=True)
    return data
records=[];work=[];messages=[]
focus=[('1245','direct'),('525','dyadic'),('1245','dyadic'),('525','direct')]
for rep in range(3):
    for j,key in enumerate(focus[rep:]+focus[:rep]+([] if rep else sorted(set(cases)-set(focus)))):
        for detail in ([0,1] if (rep+j)%2==0 else [1,0]):
            records.append(execute(key,rep,detail))
assert len(records)==64
for k in cases:
    for field in ['all_calls','all_candidates','sumcheck_candidates','opening_in_perm','opening_out_perm','work_in_perm','work_out_perm']:
        assert len({r[field] for r in records if (r['item'],r['mode'])==k})==1
for n,r in [('times',records),('work',work),('messages',messages)]:save(n,r)
