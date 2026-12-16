"""I0538. Same fixed histories as O0208, O0209 and O0246. No new inference."""
from pathlib import Path
import hashlib,ctypes as ct,math,csv,sys
import numpy as np
here=Path(__file__).resolve().parent
out=here.parents[1]/'results/five-strips'
root=Path(sys.argv[1])
lib=ct.CDLL(str(Path(sys.argv[2]).resolve()))
P,I=ct.c_void_p,ct.c_int
lib.scan.argtypes=[I,I,I,P,P,P,P,P]
lib.scan.restype=None
lib.rice.argtypes=[I,P,I,P]
lib.rice.restype=I
B=65536
def write(name,rows):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def load(name):
    return list(csv.DictReader((out.parent/name).open()))
def scan(a,n,x):
    a=np.ascontiguousarray(a,dtype='<i4')
    x=np.ascontiguousarray(x,dtype='<i4')
    r=x.reshape(len(a),2,-1)
    y=np.empty((3,r.shape[0]*r.shape[2]),'<u2')
    lib.scan(len(a),r.shape[2],n,a.ctypes.data,r.ctypes.data,*(b.ctypes.data for b in y))
    return y
def encode(y,n,meta):
    v=np.bincount(y[0],minlength=5)
    assert np.count_nonzero(y[1])==sum(v[1:])
    m=dict(**meta,pairs=y.shape[1],core=v[0],left=v[1],right=v[2],bottom=v[3],top=v[4],
           miss=sum(v[1:]),tail=np.count_nonzero(y[2]))
    for field,w,q in zip(('five','free','tail'),(2,n.bit_length()+2,0),y,strict=True):
        s=np.ascontiguousarray(q)
        buf=np.zeros(5+((1+w)*s.size+7)//8,'u1')
        k=lib.rice(s.size,s.ctypes.data,w,buf.ctypes.data)
        m[field+'_k']=buf[0]
        m[field+'_bytes']=k
        m[field+'_sha256']=hashlib.sha256(buf[:k]).hexdigest()
    return m
def grid():
    rows=[]
    for a,n in [(255,255)]+[(2*g-1,127) for g in range(1,257)]:
        area=(a+1)*(n+1)*B**2
        count=B**3-(B-a*n)*(B-n)*(B-1)
        assert count==B**2+(B-1)*n*((a+1)*B-a*n)
        k=B//(n+1)
        c,t=divmod(a*B,k-1)
        assert c+t<=B and (n==255 or c==128*a+(a-1)//4+(a==511))
        rows.append(dict(A=a,n=n,rectangle=area,missing=area-count,miss_rate=(area-count)/area,
            slots=k,stride=c,tail=t,tail_rate=t/((a+1)*B)))
    write('grid',rows)
    toy=[]
    for b in range(1,13):
        x,y,z=(a.ravel() for a in np.indices((b,b,b)))
        for a in range(1,b+1):
            for n in range(1,b//a+1):
                d,f=(a+1)*b,(n+1)*b
                core=set(zip(x+a*y,y+n*z))
                assert len(core)==b**3-(b-a*n)*(b-n)*(b-1)
                image=core.union(zip(x,y+n*z),zip(a*b+x,y+n*(z+1)),zip(x+a*(y+1),z),zip(x+a*y,n*b+z))
                assert image==set(np.ndindex(d,f))
                toy.append(dict(B=b,A=a,n=n,core=len(core),all=len(image)))
    write('small',toy)
def classic():
    prev={(r['case'],r['tag']):r for r in load('pair-types/counts.csv')}
    path=here.parent/'pair-types/scan.py'
    code=path.read_text()
    frames=[[],[]]
    def frame(name,x,p,s):
        q=scan(np.full(x.size//128,255),255,x)
        frames[int(x.shape[-1]==128)].append(q)
    results=[]
    def entry(name,tag,p,s):
        k=int(tag=='head')
        y=np.concatenate(frames[k],axis=1)
        frames[k].clear()
        rec=encode(y,255,dict(case=name,tag=tag))
        old=prev[name,tag]
        assert int(old['pairs'])==rec['pairs'] and int(old['direct_miss'])==rec['miss'] and not rec['tail']
        rec.update(tree_bytes=old['public_bytes'])
        results.append(rec)
        if k:
            write('classic',results)
            print(name,sum(v['five_bytes'] for v in results[-2:]),sum(int(v['tree_bytes']) for v in results[-2:]),flush=True)
    code=code[:code.index('visit=')]+'''B,b,D=2**16,255,2**24
for case in dict.fromkeys(k[0] for k in old):'''+code.split('for case in dict.fromkeys(k[0] for k in old):',1)[1].split('    for f,y in zip')[0]
    args=sys.argv
    try:
        sys.argv=args[:3]
        exec(compile(code,str(path),'exec'),dict(__file__=str(path),entry=entry,frame=frame))
    finally:sys.argv=args
    assert len(results)==len(prev)
def synthetic():
    prev={(r['clock'],r['pattern'],int(r['gain']),r['arm']):r for r in load('feedback-cover/cases.csv')}
    results=[]
    def record(label,pattern,gain,arm,e,g,r,s,digest):
        old=prev[label,pattern,gain,arm]
        assert old['digest']==digest
        n=127
        a=2*g-1
        y=scan(a,n,np.stack((r,s),axis=1))
        rec=encode(y,n,dict(clock=label,pattern=pattern,gain=gain,arm=arm))
        k=9+e[np.searchsorted(e,e-9)]-e
        assert 0<=min(k) and max(k)<=9
        w=1<<k[:,None]
        assert not np.any((r|s)%(w))
        assert not y[2].reshape(r.shape)[k==9].any()
        rec.update(ktotal=int(k.sum()),full=int((k==9).sum()),none=int((k==0).sum()),
            expected=round(float((1-(B**3-(B-a*n)*(B-n)*(B-1))/((a+1)*(n+1)*B**2)).sum()*128),6),
            expected_tail=round(float((((a*B)%511)/((a+1)*B)).sum()*128),6),
            reverse=int((r<(a*B%511)[:,None]).sum()))
        results.append(rec)
    path=here.parent/'feedback-cover/replay.py'
    code=path.read_text().split('    write(\'cases\',rows)')[0]
    code=code.replace('    write(\'gates\',rows)','    pass').replace('            rows.append(result)',
        '''            if side!=1:record(label,pattern,gain,names[side],e,g,R,S,result["digest"])
            rows.append(result)''')
    args=sys.argv
    try:
        sys.argv=[args[0],args[2]]
        exec(compile(code,str(path),'exec'),dict(__file__=str(path),record=record))
    finally:sys.argv=args
    assert len(results)==sum(k[-1]!='25stride' for k in prev)
    write('feedback',results)
grid()
classic()
synthetic()
