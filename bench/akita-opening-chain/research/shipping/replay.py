import csv,hashlib,json,os,sys,subprocess,numpy as np
from pathlib import Path
exe,base,dest=map(Path,sys.argv[1:4])
work=base/'qwen3-proof'
panel=(base/'answer-proof/fixed.json').read_bytes()
assert hashlib.sha256(panel).hexdigest()=='0d37d9075591d17a3be70bd4583e5e63c0386bf853fec6d78bbca31116ec80cc'
entries=json.loads(panel)
def test(i,out):
    key,p,s=entries[i]
    ref=np.load(base/f"connected-claim/row-{i}.npz")
    data=json.loads(out)
    a=data['report']
    h=np.array(data['final_h'],'<i4').reshape(len(s),1024)
    leaders=np.array(data['leaders'],'<i4')
    pred=np.array(a['predictions'],'<i4')
    cnt=0
    for tag,x,y in [('H',h,ref['h']),('IDs',leaders[:,:,0],ref['ids']),('scores',leaders[:,:,1],ref['z']),('pred',pred,ref['policy'][:,0])]:
        assert x.shape==y.shape,(key,tag,x.shape,y.shape)
        if not np.array_equal(x,y):
            j=tuple(np.argwhere(x!=y)[0])
            print(i,tag,int(np.count_nonzero(x!=y)),j,x[j],y[j])
            cnt+=1
    assert cnt==0
    a0=np.count_nonzero(pred!=s)
    assert a['matches']==len(s)-a0
    assert a['first_difference']==next((j for j,z in enumerate(pred!=s) if z),None)
    assert a['generated']==(a0==0 and (s[-1] in (151643,151645) or len(s)==512))
    return dict(item=key,prompt=len(p),targets=len(s),differences=a0,generated=int(a['generated']),h=hashlib.sha256(h).hexdigest(),leaders=hashlib.sha256(leaders).hexdigest(),predictions=hashlib.sha256(pred).hexdigest())
work.mkdir(exist_ok=True,parents=True)
args=[]
for key,p,s in entries:
    path=work/f"{key}-{len(s)}.json"
    path.write_text(json.dumps(dict(prompt=p,response=s,policy={'sample':dict(seed=2979,key=key)},limit=512)))
    args.append(path)
with subprocess.Popen([exe,'infer',work/'model',*args],stdout=subprocess.PIPE) as proc, dest.open('w') as f:
    for i,r in enumerate(entries):
        data=test(i,proc.stdout.readline())
        if i==0:w=csv.DictWriter(f,data.keys(),lineterminator='\n');w.writeheader()
        w.writerow(data);f.flush()
    assert not proc.stdout.read() and proc.wait()==0
