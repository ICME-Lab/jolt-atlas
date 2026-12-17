"""I0615. Complete tied rows and exact comparison lists for isolated input directions."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv,hashlib,math,statistics,struct,sys,time,urllib.request
import numpy as np
if not __debug__:raise RuntimeError('enable checks')
cache,local,fresh=map(Path,sys.argv[1:])
out=Path(__file__).resolve().parents[2]/'results/qwen35-transfer'
root=cache/'embedding'
root.mkdir(exist_ok=True)
def read(stem):return list(csv.DictReader((out/(stem+'.csv')).open()))
def save(stem,rows):
    with (out/(stem+'.csv')).open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def sha(data):return hashlib.sha256(data).hexdigest()
def rn(x,b):return np.floor(np.ldexp(x,b)+.5).astype('<i8')
def ceildiv(x,y):return -(-int(x)//int(y))
def ceilroot(x):return 1+math.isqrt(int(x)-1) if x else 0
def norm(x):return ceilroot(x@x)
def roots(s):
    r=np.sqrt(s).astype('<i8')
    r+=(r*r<s)
    assert np.all((r*r>=s)&((r==0)|((r-1)**2<s)))
    return r
def logged():
    data=fresh.read_bytes()
    assert sha(data)==next(r['digest'] for r in read('../qwen3-soundness/paired/verified') if r['case']=='vfresh')
    t=9
    for _ in range(57*1024):
        d=struct.unpack_from('<Q',data,t)[0]
        m=data[t+20]
        t+=21+(8+3*m if m else 0)+1024*int(d>2**32)
    for _ in range(28):
        for layer in range(4):
            t+=4+5*struct.unpack_from('<I',data,t)[0]+65536*(layer!=3)
        t+=160*1024
    h=np.frombuffer(data,'<i2',1024*1001,t).reshape(1001,-1).astype('<i8')
    t+=2048*1001
    t+=4+4*struct.unpack_from('<I',data,t)[0]
    steps=np.frombuffer(data,'u1',1001,t).astype(int)+1
    leads=np.frombuffer(data,[('id','<u4'),('score','<i8')],1001,t+1001)
    return h,steps,leads
prior,steps,leads=logged()
def chunks(m,n,v):
    sample=[r for r in read('tied-ranges') if r['model']==m and 'embed_tokens' in r['tensor']]
    start=int(sample[0]['offset'])
    url=sample[0]['url']
    assert int(sample[-1]['stop'])==start+v*n*2
    def fetch(i):
        j=min(i+4096,v)
        a,b=start+i*n*2,start+j*n*2
        path=root/(m+f'-{a}-{b}.bf16')
        if m=='Qwen3-0.6B':
            with (local/'model.safetensors').open('rb') as f:
                f.seek(a)
                data=f.read(b-a)
        else:
            if not path.exists():
                for k in range(4):
                    try:
                        req=urllib.request.Request(url,headers={'Range':f'bytes={a}-{b-1}','Accept-Encoding':'identity'})
                        with urllib.request.urlopen(req,timeout=90) as f:
                            assert f.status==206 and f.headers['Content-Range'].startswith(f'bytes {a}-{b-1}/')
                            data=f.read(b-a+1)
                        assert len(data)==b-a
                        path.write_bytes(data)
                        break
                    except Exception as ex:
                        if k==3:raise RuntimeError((m,i,type(ex).__name__)) from None
                        time.sleep(2**k)
            data=path.read_bytes()
        assert len(data)==b-a
        return i,j,a,b,data
    starts=range(0,v,4096)
    with ThreadPoolExecutor(3) as pool:
        h=hashlib.sha256()
        checked=0
        for i,j,a,b,data in pool.map(fetch,starts):
            h.update(data)
            for r in sample:
                if i<=int(r['first'])<j:
                    assert sha(data[int(r['offset'])-a:int(r['stop'])-a])==r['sha256']
                    checked+=1
            sources.append(dict(model=m,first=i,rows=j-i,offset=a,stop=b,sha256=sha(data),url=url))
            if j==v:
                assert checked==3
                print(m,'complete',j,h.hexdigest(),flush=True)
    yield from blocks(m,n,v)
def probes(m,n,emb):
    rng=np.random.default_rng(18961)
    def unit(x):return rn(x*(math.sqrt(n)/np.linalg.norm(x)),10)
    # Some directions align with one output row. The others have no such anchor.
    panel={f'row{i}':unit(emb[i]) for i in (11,181,322,541)}
    panel.update({f'noise{i}':unit(x) for i,x in enumerate(rng.normal(size=(4,n)))})
    panel.update({f'rotate{i}':unit(np.roll(emb[i],17)) for i in (11,181,322,541)})
    if m=='Qwen3-0.6B':
        panel.update({f'live{i}':prior[i] for i in range(0,1001,125)})
    return list(panel),np.stack(list(panel.values()))
def best(x):return np.argsort(-x,axis=0,kind='stable')[:20]
def matrix(w,x):
    val=w.astype(float)@x.astype(float).T
    assert np.array_equal(val[[0,-1]],w[[0,-1]]@x.T)
    return val.astype('<i8')
def scan(shape):
    m,n,v=shape['model'],int(shape['H']),int(shape['vocab'])
    with np.load(cache/f'{m}-tied.npz') as inp:
        gain=inp['gain']
        name,H=probes(m,n,inp['embed'])
    assert np.all(2*np.sum(H*H,axis=1)<n*(2*1024**2+2*1024+1))
    g=rn(gain,10)
    Y=g*H
    E=ceildiv(ceilroot(n),2)
    A=int(abs(g).max())*ceilroot((n*(2*1024**2+2*1024+1)-1)//2)
    assert A<2**29
    rows=len(name)
    ref=np.empty((v,rows))
    hist=np.zeros(65536,dtype='<i8')
    words=np.arange(65536,dtype='<u4')
    words[(words&0x7fff)>0x4280]=0
    bf=(words<<16).view('<f4').astype(float)
    radii=np.empty((3,v),dtype='<i8')
    code=[rn(bf,b) for b in (10,11,12)]
    for i,j,x in chunks(m,n,v):
        hist+=np.bincount(x.ravel(),minlength=65536)
        ref[i:j]=bf[x]@(gain*H).T
        for l,table in enumerate(code):
            W=table[x]
            radii[l,i:j]=roots(np.sum(W*W,axis=1))
    assert hist.sum()==n*v and hist[(bf==0)&((np.arange(len(bf))&32767)!=0)].sum()==0
    for a in np.flatnonzero(hist):counts.append(dict(model=m,bf16=a,count=hist[a]))
    label=best(np.floor(ref+.5))
    for l,table in enumerate(code):
        bits=10+l
        U=2**(10+bits)
        r=radii[l]
        R=int(r.max())
        M=min(1024,(2**23-1-U//8192)//(2*R)-E)
        jmax=ceildiv(A,(M-E)*8192)
        wc=int(abs(table[hist>0]).max())
        assert M>E and jmax<=256 and A+(1<<21)*M<2**32
        assert wc*int(abs(Y).max())*n<2**53 and wc*M*n<2**53
        err=math.sqrt((hist@((table/2**bits-bf)**2))/(hist@(bf**2)))
        summary.append(dict(model=m,bits=bits,rows=v,width=n,word=wc,radius=R,gt2048=np.sum(r>2048),
                            over_grid=np.sum(r>2**(bits+1)),M=M,E=E,A=A,worst_index=jmax,
                            max_slack=2*R*(M+E)+U//8192,relative_error=err,
                            chunks_sha256=hashlib.sha256(b''.join(bytes.fromhex(a['sha256']) for a in sources if a['model']==m)).hexdigest()))
        print(m,summary[-1],flush=True)
        raw=np.empty((v,rows),dtype='<i8')
        for i,j,x in blocks(m,n,v):raw[i:j]=matrix(table[x],Y)
        z=(raw+U//2)//U
        ids=best(z)
        choices=[]
        for t,key in enumerate(name):
            y=Y[t]
            h=H[t]
            match=int(label[0,t]==ids[0,t])
            shared=len(set(ids[:,t])&set(label[:,t]))
            loss=float(np.linalg.norm(raw[:,t]/U-ref[:,t])/np.linalg.norm(ref[:,t]))
            if key.startswith('live') and bits==10:
                u=int(key[4:])
                assert ids[0,t]==leads[u]['id'] and raw[ids[0,t],t]==leads[u]['score']
            for k in [1,20]:
                cut=int(z[ids[k-1,t],t])*U-U//2-1
                minimum=max(1,ceildiv(norm(y),(M-E)*8192))
                ap=(cut-raw[:,t])//(8192*(65536+10*r))
                guess=min(256,max(minimum,int(np.partition(ap,-257)[-257])+1))
                if key.startswith('live') and bits==10 and k==1:assert guess==steps[u]
                for arm,j in [('minimum',minimum),('hist',guess),('half',max(minimum,guess//2)),('double',min(256,guess*2)),('last',256)]:
                    s=8192*j
                    c=(y+s//2)//s
                    d=y-c*s
                    e=ceildiv(norm(d),s)
                    assert e<=E and c@c<=M*M and norm(y)<=(M+e)*s
                    choices.append((dict(model=m,bits=bits,probe=key,kept=k,top1=match,shared20=shared,
                              rel_score=loss,H_sha256=sha(h.astype('<i2').tobytes()),policy=arm,step=j,e=e,
                              norm2=c@c,distance2=d@d),t,cut//s,c))
        C,index=np.unique(np.stack([a[3] for a in choices]),axis=0,return_inverse=True)
        index=index.reshape(-1)
        pos=np.zeros(len(choices),dtype='<i8')
        neg=np.zeros_like(pos)
        peak=np.zeros_like(pos)
        for i,j,x in blocks(m,n,v):
            cw=matrix(table[x],C)
            for u,(row,t,floor,c) in enumerate(choices):
                slack=floor-row['e']*r[i:j]-cw[:,index[u]]
                delta=slack//65536
                peak[u]=max(peak[u],int(abs(slack).max()))
                pos[u]+=np.sum(delta>0)
                neg[u]+=np.sum(delta<0)
                assert np.all(z[i:j,t][delta>=0]<z[ids[row['kept']-1,t],t])
        assert np.max(peak)<2**23
        for u,(row,t,floor,c) in enumerate(choices):
            # Every leader has a strictly negative displacement.
            k=row['kept']
            assert neg[u]>=k
            costs.append(dict(**row,negative=neg[u],positive=pos[u],outsider=neg[u]-k,
                              peak=peak[u],payload=5*(neg[u]+pos[u])+8*(neg[u]-k)))
def blocks(m,n,v):
    paths=[u for u in sources if u['model']==m]
    for row in paths:
        a,b=row['offset'],row['stop']
        if m=='Qwen3-0.6B':
            with (local/'model.safetensors').open('rb') as f:
                f.seek(a)
                data=f.read(b-a)
        else:data=(root/(m+f'-{a}-{b}.bf16')).read_bytes()
        assert sha(data)==row['sha256']
        i=row['first']
        yield i,i+row['rows'],np.frombuffer(data,'<u2').reshape(-1,n)
sources,counts,summary,costs=[],[],[],[]
if __name__=='__main__':
    for shape in read('shape'):
        if shape['tied']=='1':scan(shape)
    for stem,rows in [('ranges',sources),('histogram',counts),('summary',summary),('probes',costs)]:save('cover-'+stem,rows)

    totals=[]
    for m,b in [(s['model'],s['bits']) for s in summary]:
        for kind in (['synthetic','live'] if m=='Qwen3-0.6B' else ['synthetic']):
            for k in (1,20):
                def select(a):
                    return [r for r in costs if r['model']==m and r['bits']==b and r['kept']==k
                            and r['probe'].startswith('live')==(kind=='live') and r['policy']==a]
                ref=select('hist')
                choices=[select(a) for a in ('minimum','half','hist','double','last')]
                best5=[min(q,key=lambda x:x['payload']) for q in zip(*choices,strict=True)]
                totals.append(dict(model=m,bits=b,kind=kind,k=k,n=len(ref),top1=sum(x['top1'] for x in ref),
                    shared20=sum(x['shared20'] for x in ref),rel_score=statistics.mean(x['rel_score'] for x in ref),
                    hist_negative=sum(int(x['negative']) for x in ref),hist_positive=sum(int(x['positive']) for x in ref),
                    **{arm[0]['policy']+'_B':sum(int(x['payload']) for x in arm) for arm in choices},
                    best5_B=sum(int(x['payload']) for x in best5),best5_max=max(x['payload'] for x in best5)))
    save('cover-lists',totals)
