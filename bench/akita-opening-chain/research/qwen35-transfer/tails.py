"""I0621. Price both tails with a histogram of the previously computed scores."""
from collections import defaultdict
from pathlib import Path
import csv,hashlib,math,struct,sys
import numpy as np
from cover import read,save,cache,blocks,probes,roots,rn,norm,ceilroot,ceildiv,sources,fresh
from ceiling import counts
if not __debug__:raise RuntimeError('enable assertions')
B=65536
D=8192

def positions(g,c):
    # 0 and 256 contain the constant tails on the admissible step interval.
    return np.where(c>0,g//np.maximum(1,c),np.where(g<0,0,256)).clip(0,256)
def hist(x):return np.bincount(x,minlength=257)
def tails(p,h):
    return hist(p)[::-1].cumsum()[::-1][1:],hist(h).cumsum()[:-1]

def choose(gap,r,minimum,k,e0,E):
    g=gap//D
    P=positions(g,B+e0*r)
    H=positions(g,e0*r)
    pos,neg=tails(P,H)
    far,near=tails(positions(g,B),positions(g,2*E*r))
    assert (pos<=far).all() and (neg<=near).all() and neg.min()>=k
    legacy=pos if e0==10 else hist(positions(g,B+10*r))[::-1].cumsum()[::-1][1:]
    baseline=max(minimum,1+int(np.sum(legacy[:-1]>256)))
    assert 1<=minimum<=baseline<=256
    def pick(p,h,w):
        return minimum+int(np.argmin((5*p+w*h)[minimum-1:]))
    policies={'hist':baseline,'both':pick(pos,neg,13),'edge':pick(pos,neg,65),'bound':pick(far,near,13)}
    # Check the signed recurrence and clipped thresholds independently.
    delta=13*hist(H)[1:-1]-5*hist(P)[1:-1]
    assert np.array_equal(np.diff(5*pos+13*neg),delta)
    return [(key,j,int(pos[j-1]),int(neg[j-1]),int(far[j-1]),int(near[j-1])) for key,j in policies.items()]

def control():
    rng=np.random.default_rng(87901)
    for step in range(1,257):
        e0=10 if step%2 else 15
        E=16 if step%2 else 26
        r=rng.integers(0,2049,size=44)
        r[:4]=0
        g=rng.integers(-1<<25,1<<39,size=44)
        g[:4]=[-1,0,1,D*B]
        for i in range(4,10):
            g[i]=D*step*((B if i>=7 else 0)+e0*r[i])+((i-4)%3-1)
        def brute(j):
            z=g//(j*D)
            a=z-e0*r
            return (np.count_nonzero(a>=B),np.count_nonzero(a<0),np.count_nonzero(z>=B),np.count_nonzero(z<2*E*r))
        val=[brute(j) for j in range(step,257)]
        for key,j,p,n,f,h in choose(g,r,step,1,e0,E):
            assert val[j-step]==(p,n,f,h)
            if key=='hist':continue
            def price(v):return 5*v[2]+13*v[3] if key=='bound' else 5*v[0]+(13 if key=='both' else 65)*v[1]
            assert j==step+min(range(len(val)),key=lambda i:price(val[i]))

def data():
    # Use authenticated byte boundaries to read the old final direction and leaders.
    sizes={r['case']:r for r in read('../qwen3-packet/sizes')}
    refs={r['case']:r for r in read('../qwen3-soundness/paired/verified')}
    old={hashlib.sha256(p.read_bytes()).hexdigest():p for p in fresh.parent.glob('*.proof')}
    seen={}
    for key,s in sizes.items():
        buf=old[refs[key]['digest']].read_bytes()
        assert len(buf)==int(s['total'])
        u=16 if buf.startswith(b'Q3pair02') else 0
        n,k=int(s['steps']),int(s['kept'])
        a=sum(int(s[x]) for x in 'header direction jumps direction_high qkv qk_norm attention'.split())+u
        H=np.frombuffer(buf,'<i2',n*1024,a).reshape(n,-1).astype('<i8')
        b=a+n*2048+int(s['gate_tail'])
        steps=np.frombuffer(buf,'u1',n,b).astype(int)+1
        lead=np.frombuffer(buf,[('id','<u4'),('score','<i8')],n*k,b+n).reshape(n,k)
        i=b+n+12*n*k
        pos=np.zeros(n,dtype='i8');neg=pos.copy()
        for tile in range(149):
            count=struct.unpack_from('<I',buf,i)[0];i+=4
            for _ in range(count):
                j,c=struct.unpack_from('<Ib',buf,i);i+=5
                t,col=divmod(j,1024)
                assert c and tile*1024+col<151936
                if c>0:pos[t]+=1
                else:
                    neg[t]+=1
                    if tile*1024+col not in lead['id'][t]:i+=8
        assert i-u==int(s['lead'])-256-65536*4
        assert int(5*pos.sum()+13*neg.sum()-8*n*k)==int(s['vocabulary_fix'])+int(s['outsider'])-149*4
        fingerprint=hashlib.sha256(H.tobytes()+steps.tobytes()+lead.tobytes()+pos.tobytes()+neg.tobytes()).digest()
        if fingerprint not in seen:
            seen[fingerprint]=key
            yield key,k,H,(steps,lead,pos,neg)
        else:copies.append((key,seen[fingerprint]))

def scan(meta):
    model,bits=meta['model'],int(meta['bits'])
    n,v,M,E=[int(meta[x]) for x in ['width','rows','M','E']]
    center=ceilroot(ceildiv(n,12))
    U=2**(10+bits)
    x=np.arange(65536,dtype='<u4')
    x[(x&32767)>0x4280]=0
    table=rn((x<<16).view('<f4').astype(float),bits)
    W=np.empty((v,n),dtype='<i2')
    radius=np.empty(v,dtype='i8')
    for i,j,raw in blocks(model,n,v):
        w=table[raw]
        assert abs(w).max()<=int(meta['word'])
        W[i:j]=w
        radius[i:j]=roots(np.sum(w*w,axis=1))
    assert int(radius.max())==int(meta['radius'])
    with np.load(cache/f'{model}-tied.npz') as a:
        gain=rn(a['gain'],10)
        names,S=probes(model,n,a['embed'])
    def product(X):
        assert n*int(np.max(abs(X)))*int(meta['word'])<2**53
        x=X.astype(float)
        P=np.empty((len(X),v),dtype='<i8')
        for i in range(0,v,4096):
            w=W[i:i+4096]
            tmp=w.astype(float)@x.T
            P[:,i:i+4096]=tmp.T
        assert np.array_equal(P[:,[0,-1]],X@W[[0,-1]].T)
        return P
    def panel(case,keys,k,H,prior=None):
        for start in range(0,len(H),64):
            Y=H[start:start+64]*gain
            raw=product(Y)
            todo=[]
            aux=[]
            for t,y in enumerate(Y):
                q=t+start
                z=(raw[t]+U//2)//U
                if prior:
                    steps,lead,pos,neg=prior
                    ids=lead['id'][q].astype(int)
                    assert np.array_equal(raw[t,ids],lead['score'][q])
                    chk=(z<<20)-np.arange(v)
                    assert (np.diff(chk[ids])<0).all() and np.sum(chk>=chk[ids[-1]])==k
                else:ids=np.argsort(-z,kind='stable')[:k]
                cut=int(z[ids[-1]])*U-U//2-1
                minimum=max(1,ceildiv(norm(y),(M-E)*D))
                chosen=choose(cut-raw[t],radius,minimum,k,center,E)
                if prior:assert chosen[0][1]==steps[q],(case,q,steps[q],chosen[0])
                group={}
                for policy,j,p,l,f,h in chosen:
                    if j not in group:
                        step=j*D
                        C=(y+step//2)//step
                        e=ceildiv(norm(y-step*C),step)
                        assert int(C@C)<=M*M and 0<=e<=E
                        group[j]=len(aux),e
                        aux.append(C)
                    a,e=group[j]
                    todo.append((t,keys[q],ids,cut,a,e,policy,j,p,l,f,h))
            pred=product(np.stack(aux))
            for t,key,ids,cut,a,e,policy,j,p,l,f,h in todo:
                z= cut//(D*j)-pred[a]-e*radius
                assert np.all(z[ids]<0) and np.max(abs(z))<2**23
                pp=int((z>=B).sum());nn=int((z<0).sum())
                assert pp<=f and nn<=h and k<=nn
                assert not np.any((z>=0)&(raw[t]>cut))
                cost=counts(v,k,pp,nn)
                if prior and policy=='hist':
                    q=t+start
                    assert (pp,nn)==(pos[q],neg[q]),(case,q,pp,nn,pos[q],neg[q])
                if not prior and policy=='hist':
                    assert cost==oldcost[model,bits,key,k]
                rows.append(dict(model=model,bits=bits,case=case,kept=k,target=key,policy=policy,step=j,e=e,
                         estimate=center,forecast_pos=p,forecast_neg=l,upper_pos=f,upper_neg=h,
                         positive=pp,negative=nn,outsider=nn-k,payload=cost,peak=int(abs(z).max())))
        print(model,bits,case,k,len(H),flush=True)
    for k in [1,20]:panel('synthetic',names[:12],k,S[:12])
    if model=='Qwen3-0.6B' and bits==10:
        for key,k,H,p in data():panel(key,list(range(len(H))),k,H,p)

def summarize():
    parts=defaultdict(list)
    for r in rows:
        parts[(r['model'],r['bits'],r['case'],r['kept'],r['policy'])].append(r)
    out=[]
    for (m,b,c,k,policy),rr in parts.items():
        other=parts[m,b,c,k,'hist']
        def total(name):return sum(x[name] for x in rr)
        def diff(test):return sum(test(x['payload'],y['payload']) for x,y in zip(rr,other,strict=True))
        eq=sum(x['step']==y['step'] for x,y in zip(rr,other,strict=True))
        out.append(dict(model=m,bits=b,case=c,kept=k,policy=policy,n=len(rr),unchanged=eq,
            shorter=diff(lambda x,y:x<y),longer=diff(lambda x,y:x>y),min_step=min(x['step'] for x in rr),
            max_step=max(x['step'] for x in rr),positive=total('positive'),negative=total('negative'),
            outsider=total('outsider'),max_edge=max(x['negative'] for x in rr),edges_over_capacity=int(total('negative')>2**18),
            positive_forecast=total('forecast_pos'),negative_forecast=total('forecast_neg'),
            positive_bound=total('upper_pos'),negative_bound=total('upper_neg'),payload=total('payload'),
            largest=max(x['payload'] for x in rr),peak=max(x['peak'] for x in rr)))
    save('tails-steps',rows)
    save('tails-summary',out)
    save('tails-copies',[dict(case=a,same_as=b) for a,b in copies])
    assert len(set(x['case'] for x in out)-{'synthetic'})+len(copies)==18

if __name__=='__main__':
    control()
    for x in read('cover-ranges'):
        for f in ['first','rows','offset','stop']:x[f]=int(x[f])
        sources.append(x)
    oldcost={(r['model'],int(r['bits']),r['probe'],int(r['kept'])):int(r['payload'])
         for r in read('cover-probes') if r['policy']=='hist'}
    rows=[];copies=[]
    for x in read('cover-summary'):scan(x)
    summarize()
