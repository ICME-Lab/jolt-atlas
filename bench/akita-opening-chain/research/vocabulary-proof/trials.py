"""Complete readout, rejection controls and matched sequential trials."""
from pathlib import Path
import subprocess,os,csv,hashlib,sys,struct,time,shutil,re
from policy import evaluate
exe,work,out=map(lambda s:Path(s).resolve(),sys.argv[1:4])
task=sys.argv[4]
reader=work/'reader'
reader.mkdir(exist_ok=True)
for f in ['public','catalog']:
    if not (reader/f).exists():(reader/f).symlink_to(work/f)
assert not (reader/'private').exists()
catalog=(work/'catpin').read_text().strip()
pin,setup,load,commit,size=(work/'registered').read_text().strip().split(',')
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',RAYON_NUM_THREADS='4',RUST_MIN_STACK='67108864')
def rows(path):
    with path.open() as f:return list(csv.DictReader(f))
def save(name,data):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,data[0],lineterminator='\n')
        w.writeheader()
        w.writerows(data)
src=rows(out/'sources.csv')
reference={r['item']:r for r in rows(out.parent/'connected-claim/items.csv')}
blocks={(r['item'],int(r['scale'])):r for r in rows(out.parent/'vocabulary-blocks/items.csv') if r['rule']=='cap'}
repairs={(r['item'],int(r['width']),r['method']):r for r in rows(out.parent/'vocabulary-repair/fixed.csv')}
names=['direct','dyadic','exact32','affine32','exact16','matched']
cols='action setup model io query project layout product edges coefficients sumcheck rows opening warm live padded groups changes negative original'.split()
metrics=cols[1:14]+['wall','rss']
counts=cols[14:]
labels='commitment prefix mask exact_tail histogram reduction opening'.split()
def sha(b):return hashlib.sha256(b).hexdigest()
def frames(packet):
    off=0
    ans=[]
    for _ in labels:
        end=off+4+struct.unpack_from('<I',packet,off)[0]
        ans.append(packet[off+4:end]);off=end
    assert off==len(packet)
    return ans
def run(op,mode,item,deny=False,reg=pin):
    d=reader if op=='verify' else work
    cmd=[str(exe),op,catalog,reg,str(mode),item]
    a=subprocess.run(['/usr/bin/time','-l',*cmd],cwd=d,capture_output=True,text=True)
    if deny:
        assert a.returncode==1 and 'Error:' in a.stderr, (op,item,mode,a.returncode,a.stderr[:350])
        return a.stderr.split('Error:',1)[1].splitlines()[0].strip().strip('"')
    assert a.returncode==0,(op,item,mode,a.returncode,a.stdout[:240],a.stderr[:460])
    record=dict(zip(cols,a.stdout.strip().splitlines()[-1].split(','),strict=True))
    assert record.pop('action')==op
    record['wall']=re.search(r'([\d.]+) real\s+',a.stderr)[1]
    record['rss']=re.search(r'(\d+)  +maximum resident set size',a.stderr)[1]
    return record
def check_policy(item,f):
    data=(reader/'public'/item).read_bytes()
    start=time.perf_counter_ns()
    actual=evaluate(data,f)
    elapsed=(time.perf_counter_ns()-start)/1e9
    base=next(x for x in src if x['item']==item)
    assert base['source_sha256']==sha(data)
    for k in ('decisions_sha256','proposal_sha256'):assert actual[k]==base[k],(k,item)
    ref=reference[item]
    assert int(ref['policy_mismatch'])==actual['mismatch'] and int(ref['first_or_end'])==actual['first_or_end']
    return actual,elapsed
def approved(item,mode,i,position):
    a=run('prove',mode,item)
    path=work/'packet'
    wire=path.read_bytes()
    f=frames(wire)
    shutil.move(str(path),str(reader/'packet'))
    b=run('verify',mode,item)
    assert all(a[j]==b[j] for j in counts)
    policy,clock=check_policy(item,f[1])
    base=blocks[item,786432 if mode==0 else 524288]
    assert int(a['original'])==int(base['leaders'])+int(base['extra'])
    assert int(a['negative'])==int(base['negative'])
    if mode==1:
        assert int(a['live'])==int(base['tests'])-int(base['groups'])
    if mode in (2,3,4):
        ref=repairs[item,16 if mode==4 else 32,'affine' if mode==3 else 'exact']
        assert int(a['changes'])==int(ref['changes'])
        assert 8*len(f[2])-(40*int(base['targets'])+int(ref['bits'])+16*int(ref['blocks'])) in range(8)
    data=dict(item=item,targets=base['targets'],mode=names[mode],trial=i,position=position,
       **{k:a[k] for k in counts},**{f'{side}_{k}':q[k] for side,q in [('author',a),('reader',b)] for k in metrics},
       policy_s=clock,mismatch=policy['mismatch'],first_or_end=policy['first_or_end'],
       **{k+'_bytes':len(v) for k,v in zip(labels,f)},wire=len(wire),packet_sha256=sha(wire))
    print(item,mode,i,a['warm'],b['warm'],len(wire),a['rss'],flush=True)
    return data
def control(item,mode):
    row=approved(item,mode,0,0)
    path=reader/'packet';wire=path.read_bytes();parts=frames(wire)
    def report(label,error):
        return dict(item=item,mode=names[mode],kind=label,rejection=error)
    denials=[]
    for j,k in enumerate(labels):
        if not parts[j]:continue
        x=bytearray(wire);i=sum(len(z)+4 for z in parts[:j])+4
        x[i+len(parts[j])//2]^=1;path.write_bytes(x)
        denials.append(report('changed_'+k,run('verify',mode,item,True)))
    for name,x in [('trailing',wire+b'\0'),('short',wire[:-1])]:
        path.write_bytes(x);denials.append(report(name,run('verify',mode,item,True)))
    path.write_bytes(wire)
    denials.append(report('registration',run('verify',mode,item,True,'0'*64)))
    denials.append(report('other_source',run('verify',mode,'681',True)))
    for case in ['bad_word','bad_score','bad_extra']:
        denials.append(report(case,run(case,mode,item,True)))
    return row,denials
def ordered(which):
    if which=='panel':
        for i,s in enumerate(src):
            modes=[0,1,2,3]
            shift=i%4;modes=modes[shift:]+modes[:shift]
            if (i//4)%2:modes.reverse()
            yield s['item'],0,modes
    if which=='rotation':
        for r in range(6):
            for j,item in enumerate(['525','996','1007','1245']):
                a=[0,1,2,3,4,5];p=(r+j)%6
                yield item,r,a[p:]+a[:p]
if task=='controls':
    rss=re.search(r'(\d+)  +maximum resident set size',(work/'reg.log').read_text())[1]
    save('registration',[dict(catalog_sha3=catalog,model_sha3=pin,setup=setup,load=load,commit=commit,commit_bytes=size,
               meta_bytes=(work/'public/model').stat().st_size,rss=rss)])
    tested=[];checks=[]
    for mode in [1,0,3,2]:
        a,b=control('525',mode)
        tested.append(a);checks+=b
        save('controls',tested);save('checks',checks)
elif task in ('panel','rotation'):
    path=out/(task+'.csv')
    rows_done=rows(path) if path.exists() else []
    key={(a['item'],a['mode'],int(a['trial'])) for a in rows_done}
    for item,i,modes in ordered(task):
        for j,b in enumerate(modes):
            if (item,names[b],i) in key:continue
            a=approved(item,b,i,j)
            with path.open('a') as f:
                w=csv.DictWriter(f,a,lineterminator='\n')
                if not path.stat().st_size:w.writeheader()
                w.writerow(a)
else:
    raise ValueError(task)
