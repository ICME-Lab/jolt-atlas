"""I0627. Fixed integer scores and one coarse product for several parity grids."""
from collections import defaultdict
import hashlib
import numpy as np
from cover import cache,read,save,sources,blocks,rn,probes,norm,ceildiv,matrix,roots,best,ceilroot
from ceiling import lower
from tails import choose
if not __debug__:raise RuntimeError('enable checks')
profiles=('original','floor','odd','row','center')
def query(y,s,even):
    q=(y+s//2)//s
    u=y-q*s
    if even and q.sum()%2:
        i=np.argmax(abs(u))
        q[i]+=1 if u[i]>=0 else -1
    v=y-q*s
    assert (not even or q.sum()%2==0) and 4*int(v@v)<=len(y)*s*s
    return q
def control():
    # Include signed coordinates, ties at both ends and zero residual.
    rng=np.random.default_rng(192183)
    for n in (4,5,16,1024,2560):
        for t in range(128):
            s=t+1
            w=rng.integers(-128,128,size=(7,n))
            y=rng.integers(-3000,3001,size=n)
            if t<4:
                y[:]=s//2 if t%2 else 0
                y[0]-=s
            q=query(y,s,True)
            a=query(y,s,False)
            u=abs(y-a*s)
            assert int(((y-q*s)**2).sum())==int(u@u)+(int(a.sum())%2)*s*(s-2*int(u.max()))
            v=w//2
            assert np.array_equal(2*v+w%2,w) and not np.any(((2*v+1)@q)%2)
            assert (abs(2*w-(4*v+1))==1).all()
            assert (((4*v+1)@a)%4==a.sum()%4).all()
            for b in [-1,0,1,2,3]:
                # Changing the residue alone must be visible in the integer equation.
                assert (((4*v+1)@a-b)%4==0).all()==bool(b%4==a.sum()%4)
def scan(meta):
    model,b=meta['model'],int(meta['bits'])
    n,v,M,E=[int(meta[k]) for k in ('width','rows','M','E')]
    with np.load(cache/f'{model}-tied.npz') as a:
        names,H=probes(model,n,a['embed'])
        Y=H*rn(a['gain'],10)
    tab=np.arange(65536,dtype='<u4')
    tab[(tab&32767)>0x4280]=0
    lut=rn((tab<<16).view('<f4').astype(float),b)
    val=np.empty((v,len(names)),dtype='i8')
    radius=np.empty(v,dtype='i8')
    ones=radius.copy();vsum=radius.copy();vsq=radius.copy()
    wmin=0;wmax=0
    assert int(abs(Y).max())*int(meta['word'])*n<2**53
    for i,j,src in blocks(model,n,v):
        w=lut[src]
        wmin=min(wmin,int(w.min()));wmax=max(wmax,int(w.max()))
        val[i:j]=matrix(w,Y)
        radius[i:j]=roots((w*w).sum(axis=1))
        ones[i:j]=(w%2).sum(axis=1)
        V=w//2
        assert (V*2+w%2==w).all()
        vsum[i:j]=V.sum(axis=1);vsq[i:j]=(V*V).sum(axis=1)
    assert int(radius.max())==int(meta['radius']) and max(-wmin,wmax)==int(meta['word'])
    # D is the common ceiling on the norm of dW-A. A=2dV+p.
    D=dict(original=0,floor=ceilroot(ones.max()),odd=ceilroot((n-ones).max()),
           row=ceilroot(np.minimum(ones,n-ones).max()),center=ceilroot(n))
    offsets=dict(floor=0,odd=1,row=(2*ones>n).astype('i8'),center=1)
    U=2**(10+b)
    scored=(val+U//2)//U
    ids=best(scored)
    R=(radius+1)//2
    width=1+max((-wmin-1).bit_length(),wmax.bit_length())
    qwidth=1+max((-(wmin//2)-1).bit_length(),(wmax//2).bit_length())
    assert qwidth+1==width
    assert max(D.values())<=128 and R.max()<=4096
    for mode,p in offsets.items():
        d=2 if mode=='center' else 1
        A=ceilroot(((2*d)**2*vsq+4*d*p*vsum+n*p*p).max())
        assert A<=d*6800
        grids.append(dict(model=model,bits=b,mode=mode,n=n,v=v,d=d,D=D[mode],B=int(R.max()),a=A,
            exact_bits=width,quotient_bits=qwidth,odd_rows=int((p*np.ones(v,'i8')).sum()),
            one_bits=int(ones.sum()),parity_bytes=n*v//8,auxiliary_i16_bytes=2*n*v,
            shift_bitmap=ceildiv(v,8) if mode=='row' else 0))
    # Keep a fixed finite panel for every arm. Lookup never depends on the truth of the proposed response.
    forecasts={}
    steps=defaultdict(set)
    limits={}
    points={}
    unit=8192
    for t,key in enumerate(names):
        y=Y[t];a=norm(y)
        low=max(1,ceildiv(a,(M-E)*unit))
        assert low<=256
        for k in (1,20):
            cut=int(scored[ids[k-1,t],t])*U-U//2-1
            limits[t,k]=cut
            gap=cut-val[:,t]
            for mode in profiles:
                d=2 if mode=='center' else 1
                g=gap if mode=='original' else (d*gap-D[mode]*a)//(2*d)
                r=radius if mode=='original' else R
                opts=choose(g,r,low,k,ceilroot(ceildiv(n,12)),E)
                j=next(j for policy,j,*_ in opts if policy=='both')
                forecasts[t,k,mode]=j
                steps[t,k].update(max(low,min(256,(j*i+7)//16)) for i in (12,15,16,17,20))
            steps[t,k].update((low,256))
            ref=previous[model,b,key,k]
            steps[t,k].update(ref)
            # Halve the original scales as a control on the effective unit.
            steps[t,k].update(max(low,(r+1)//2) for r in ref)
            if not key.startswith('live'):
                assert forecasts[t,k,'original']==historic[model,b,key,k][0]
        for j in sorted(steps[t,1]|steps[t,20]):
            s=j*unit
            for even in (False,True):
                q=query(y,s,even)
                e=ceildiv(norm(y-s*q),s);m=norm(q)
                assert e<=E and m<=M and abs(q).max()<=1024
                points[t,j,even]=(q,e,m)
    # Block rows and targets so the full registered tables need not remain in memory.
    total=0
    for t,key in enumerate(names):
        y=Y[t]
        local=list(sorted(steps[t,1]|steps[t,20]))
        C=np.stack([points[t,j,False][0] for j in local])
        extra=[j for j in local if int(points[t,j,False][0].sum())%2]
        ext=np.stack([points[t,j,True][0] for j in extra]) if extra else C[:0]
        Q=np.vstack((C,ext))
        index={j:i for i,j in enumerate(local)}
        ix=dict(index);ix.update({j:i+len(local) for i,j in enumerate(extra)})
        assert n*int(meta['word'])*int(abs(Q).max())<2**31
        orig=np.empty((len(C),v),dtype='i4');aux=np.empty((len(Q),v),dtype='i4')
        for i,j,src in blocks(model,n,v):
            w=lut[src]
            orig[:,i:j]=matrix(w,C).T
            aux[:,i:j]=matrix(w//2,Q).T
        for k in (1,20):
            T=limits[t,k]
            old=previous[model,b,key,k]
            top=ids[:k,t]
            for mode in profiles:
                d=2 if mode=='center' else 1
                tick=forecasts[t,k,mode]
                even=mode in ('odd','row')
                trial=[]
                digest=hashlib.sha256()
                for j in sorted(steps[t,k]):
                    s=j*unit
                    q,e,m=points[t,j,even]
                    c=int(q.sum())%4 if mode=='center' else 0
                    F=T//s
                    if mode=='original':
                        p=orig[index[j]]+e*radius
                    else:
                        J=(2*d)*aux[(ix if even else index)[j]].astype('i8')+offsets[mode]*int(q.sum())
                        assert (J%(2*d)==c).all() and np.max(abs(J))<=d*6963200
                        assert (abs(d*val[:,t]-s*J)<=s*(2*d*e*R+m*D[mode])).all()
                        p=(J-c)//(2*d)+e*R
                        F=(d*T-s*(m*D[mode]+c))//(2*d*s)
                        assert abs(T)<=7000000*s and abs(F)<=4000000
                    assert np.all(p[top]>F) and not np.any((p<=F)&(val[:,t]>T))
                    raw,shift=lower(p,F,k)
                    assert min(0,F)<=shift[3]<=F
                    assert max(abs(shift[3]-int(p.max())),abs(F-int(p.min())))<2**23
                    if mode=='original' and j in old:
                        assert (*raw,*shift)==old[j]
                    if mode=='original' and j==tick and not key.startswith('live'):
                        assert (j,*raw[:3])==historic[model,b,key,k]
                    digest.update(np.array([j,F,c,e,m,*raw,*shift],'<i8').tobytes())
                    trial.append((j,c,e,m,F,raw,shift))
                for plan in ('forecast','forecast_lower','grid','grid_lower'):
                    pool=trial if plan.startswith('grid') else [z for z in trial if z[0]==tick]
                    at=6 if plan.endswith('lower') else 5
                    j,c,e,m,F,a,h=min(pool,key=lambda z:(z[at][0],z[at][2],z[0]))
                    cost,pos,neg,L=h if at==6 else a
                    rows.append(dict(model=model,bits=b,subset='live' if key.startswith('live') else 'synthetic',
                        probe=key,k=k,arm=mode,choice=plan,step=j,residue=c,e=e,m=m,D=D[mode],upper=F,
                        ceiling=L,positive=pos,negative=neg,outsider=neg-k,list_B=cost,panel=len(trial),
                        candidates_sha256=digest.hexdigest()))
                total+=len(trial)
    print(model,b,total,'candidates',flush=True)

def summarize():
    groups=defaultdict(list)
    for r in rows:
        groups[r['model'],r['bits'],r['subset'],r['k'],r['arm'],r['choice']].append(r)
    out=[]
    for (model,b,subset,k,arm,plan),data in groups.items():
        n=len(data)
        ref=groups[model,b,subset,k,'original',plan]
        same=lambda x,y:x['list_B']==y['list_B']
        old=sum(x['list_B'] for x in ref)
        size=sum(x['list_B'] for x in data)
        flags=ceildiv(n*2,8) if arm=='center' else 0
        height=n*4 if plan.endswith('lower') else 0
        out.append(dict(model=model,bits=b,subset=subset,k=k,arm=arm,choice=plan,n=n,
            positive=sum(r['positive'] for r in data),outsider=sum(r['outsider'] for r in data),
            peak_negative=max(r['negative'] for r in data),max_payload=max(r['list_B'] for r in data),
            shorter=sum(x['list_B']<y['list_B'] for x,y in zip(data,ref,strict=True)),
            tied=sum(same(x,y) for x,y in zip(data,ref,strict=True)),old=old,list_B=size,
            offset_B=flags,ceiling_B=height,total_B=size+flags+height))
    save('quotient-grid',grids)
    save('quotient-best',rows)
    save('quotient-summary',out)
if __name__=='__main__':
    control()
    for row in read('cover-ranges'):
        for field in ('first','rows','offset','stop'):row[field]=int(row[field])
        sources.append(row)
    previous=defaultdict(dict)
    for r in read('ceiling-steps'):
        vals=lambda ks:tuple(int(r[k]) for k in ks.split())
        previous[r['model'],int(r['bits']),r['probe'],int(r['kept'])][int(r['step'])]=vals(
            'ordinary positive negative floor lowered left right ceiling')
    historic={(r['model'],int(r['bits']),r['target'],int(r['kept'])):tuple(int(r[k]) for k in
        ('step','payload','positive','negative')) for r in read('tails-steps')
        if r['case']=='synthetic' and r['policy']=='both'}
    rows=[];grids=[]
    for entry in read('cover-summary'):scan(entry)
    summarize()
