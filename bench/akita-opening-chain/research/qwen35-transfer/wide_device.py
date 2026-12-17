"""I0634. Size the 16 to 20 bit intervals on the archived 0.6B device inputs."""
import numpy as np
import csv,lzma,hashlib
import tails
from cover import blocks,read,out,save,cache,rn,sources,roots,norm,ceildiv
if not __debug__:raise RuntimeError('enable checks')
for row in read('cover-ranges'):
    for f in ['first','rows','offset','stop']:row[f]=int(row[f])
    sources.append(row)
model='Qwen3-0.6B'
v=151936
W=np.empty((v,1024),'<i2')
end=0
for i,j,b in blocks(model,1024,v):
    assert i==end
    W[i:j]=rn((b.astype('<u4')<<16).view('<f4').astype(float),10)
    end=j
assert end==v and abs(W).max()==326
W=W.astype('i8')
gain=rn(np.load(cache/(model+'-tied.npz'))['gain'].reshape(-1),10)
R=roots((W*W).sum(axis=1))
assert R.max()==1414
WF=W.astype(float)
del W
def product(x):
    assert 326*1024*int(abs(x).max())<2**53
    r=x.astype(float)@WF.T
    assert np.array_equal(x@WF[[0,-1]].astype('i8').T,r[:,[0,-1]])
    return r.astype('i8')
def hist(g,r):
    n=g//np.maximum(1,r)
    n[(r==0)&(g>=0)]=256
    return np.bincount(n.clip(0,256),minlength=257)
def choose_steps(cut,raw,y):
    a=norm(y)
    assert a<=514068800
    g=(cut-raw)//8192
    neg=hist(g,10*R).cumsum()[:-1]
    for h in range(16,21):
        B=1<<h
        pos=hist(g,B+10*R)[::-1].cumsum()[::-1][1:]
        price=5*pos+13*neg
        for kind,m in [('static',1024),('extended',min(32767,(128*B-129)//2828-16))]:
            low=max(1,ceildiv(a,8192*(m-16)))
            j=low+int(np.argmin(price[low-1:]))
            assert low<=j<=256
            yield h,kind,j,m
base={r['case']:r for r in read('../qwen3-row-cost/run78/lists') if r['arm']=='gaps'}
sizes={r['case']:r for r in read('../qwen3-row-cost/run80/verified') if r['arm']=='cover'}
schedule={r['case']:r for r in read('../qwen3-row-cost/run80/cover-layout') if r['arm']=='cover'}
results=[];allrows=[]
def scan(case,k,H,prior):
    _,lead,_,_=prior
    Y=H*gain
    padded=int(schedule[case]['padded'])
    rows={}
    freq={(h,t):np.zeros(1<<h,dtype='i8') for h in range(16,21) for t in ('static','extended')}
    for start in range(0,len(Y),48):
        group=Y[start:start+48]
        score=product(group)
        plans={}
        for i,y in enumerate(group):
            raw=score[i]
            picks=lead['id'][start+i].astype(int)
            assert np.array_equal(lead['score'][start+i],raw[picks])
            ranks=(((raw+(1<<19))>>20)<<20)-np.arange(v)
            assert np.all(np.diff(ranks[picks])<0) and (ranks>=ranks[picks[-1]]).sum()==k
            cut=int((raw[picks[-1]]+(1<<19))>>20)*(1<<20)-(1<<19)-1
            for h,kind,j,m in choose_steps(cut,raw,y):
                plans.setdefault((i,j),[]).append((h,kind,m,cut,picks))
        jobs=list(plans)
        for skip in range(0,len(jobs),96):
            pairs=jobs[skip:skip+96]
            C=np.stack([(group[i]+j*4096)//(j*8192) for i,j in pairs])
            P=product(C)
            for u,(i,j) in enumerate(pairs):
                s=j*8192
                m=norm(C[u])
                e=ceildiv(norm(group[i]-s*C[u]),s)
                assert e<=16 and m<=32767 and 514068800+s*m<2**32
                assert np.all(abs(score[i]-s*P[u])<=s*e*R)
                for h,t,M,cut,ids in plans[i,j]:
                    B=1<<h
                    assert m<=M and 2*1414*(M+16)+128<128*B
                    z=cut//s-e*R-P[u]
                    assert np.max(abs(z))<128*B and np.all(z[ids]<0)
                    assert not np.any((z>=0)&(score[i]>cut))
                    pos=int(np.sum(z>=B));neg=int(np.sum(z<0))
                    f=freq[h,t]
                    q=z&(B-1)
                    if h<=17:f+=np.bincount(q,minlength=B)
                    else:np.add.at(f,q,1)
                    item=dict(case=case,kept=k,t=start+i,h=h,arm=t,j=j,m=m,e=e,
                        pos=pos,neg=neg,outsider=neg-k,bytes=5*pos+13*neg-8*k)
                    rows.setdefault((h,t),[]).append(item)
                    allrows.append(item)
            del C,P
    r=len(Y)
    padding=149*1024*padded-v*r
    for (h,kind),a in sorted(rows.items()):
        assert len(a)==r
        f=freq[h,kind]
        assert f.sum()==v*r
        by=lambda x:sum(row[x] for row in a)
        high=int((f>>16).sum())
        assert 65536*high<=v*r
        record=base[case]
        payload=by('bytes')
        steps=np.array([x['j']-1 for x in sorted(a,key=lambda x:x['t'])],dtype='u1')
        if h==16 and kind=='static':
            assert payload==int(record['list_B']) and by('pos')==int(record['positive']) and by('neg')==int(record['negative'])
            assert hashlib.sha256(steps.tobytes()).hexdigest()==record['step_hash']
        results.append(dict(case=case,targets=r,k=k,padded=padded,h=h,arm=kind,max_m=max(x['m'] for x in a),
            min_step=int(steps.min())+1,max_step=int(steps.max())+1,positive=by('pos'),edges=by('neg'),
            outsiders=by('outsider'),list_B=payload,max_count=f.max(),used=np.count_nonzero(f),zero=f[0],
            high_mass=high,high_keys=int((f>65535).sum()),padding=padding,hash=hashlib.sha256(steps.tobytes()).hexdigest()))
    print(case,r,*[(d['h'],d['arm'],d['list_B'],d['high_mass']) for d in results[-10:]],flush=True)
tails.copies=[]
for args in tails.data():scan(*args)
for same,original in tails.copies:
    results.extend([dict(x,case=same) for x in results if x['case']==original])
assert len(results)==180 and all(int(base[r['case']]['list_B'])==r['list_B'] for r in results if r['h']==16 and r['arm']=='static')
cost=[]
for a in results:
    h,n,key=a['h'],a['padded'],a['case']
    for b in ([0] if h==16 else [16,32]):
        c=(1<<h)*b//(1024*n)
        avail=512-470-min(32,2048//n)
        admitted=c<=avail and a['edges']<=2**18
        extra=4*(1+a['high_mass']) if b==16 else 0
        r=b.bit_length()
        app=16*(2*b+3*(h*r+h*(h-1)//2)+2*h)+32*c if b else 0
        old=int(sizes[key]['bytes']);gain=int(base[key]['list_B'])-a['list_B']
        lanes=int(schedule[key]['lanes'])
        cost.append(dict(case=key,h=h,arm=a['arm'],digits=b,admitted=int(admitted),planes=c,
            available=avail,old=old,lanes=lanes,list_saving=gain,public_B=extra,lane_B=app,
            total_B=old-gain+extra+lanes*app,net_B=gain-extra-lanes*app))
save('wide-device',results)
save('wide-budget',cost)
with lzma.open(out/'wide-steps.csv.xz','wt',preset=3) as f:
    w=csv.DictWriter(f,allrows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(allrows)
