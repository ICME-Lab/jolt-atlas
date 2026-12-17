"""I0618. Optimize the ceiling exactly for each chosen step on all tied rows."""
import numpy as np
from cover import cache,read,save,sources,blocks,rn,probes,norm,ceildiv,matrix,roots,best
if not __debug__:raise RuntimeError('enable checks')
def counts(v,k,pos,neg):
    assert pos>=0 and neg>=k and pos+neg<=v
    return 5*pos+13*neg-8*k

def lower(p,F,k):
    q=np.sort(p)
    def assess(x):
        pos=int(q.searchsorted(x-65536,'right'))
        neg=int(q.size-q.searchsorted(x,'right'))
        return counts(q.size,k,pos,neg),pos,neg,x
    ordinary=assess(F)
    if F<=0 or ordinary[1]==0:return ordinary,ordinary
    # At least one more negative than this bound cannot improve the initial cost.
    start=max(0,len(q)-1-(ordinary[0]+8*k)//13)
    last=len(q)-ordinary[2]
    start=max(start,int(q.searchsorted(0,'left')))
    cand=q[start:last]
    if cand.size==0:return ordinary,min(ordinary,assess(0))
    pos=q.searchsorted(cand-65536,'right')
    # Within a tied run the last occurrence has the true negative count.
    charge=5*pos+13*np.arange(len(q)-start-1,len(q)-last-1,-1)-8*k
    x=int(cand[charge.argmin()])
    alt=assess(x)
    assert alt[0]==charge.min()
    return ordinary,min(ordinary,alt,assess(0))
def check():
    rng=np.random.default_rng(437)
    for t in range(500):
        F=int(rng.integers(-50,240))
        p=rng.choice([-65536,-65535,-65534,-65530,-65430,-65300,-1,0,1,3,8,87,130,241],size=24)
        p[:2]=F+1
        a,b=lower(p,F,2)
        def price(x):
            return counts(24,2,int(np.sum(p<=x-65536)),int(np.sum(p>x)))
        assert price(F)==a[0] and b[0]==min(map(price,range(min(F,0),F+1)))
    print('500 exact interval controls',flush=True)
def pick(meta,probes):
    n=int(meta['width']);v=int(meta['rows']);m=meta['model'];bits=int(meta['bits'])
    M,E=int(meta['M']),int(meta['E'])
    U=2**(10+bits)
    name,H,Y=probes
    a=np.arange(65536,dtype='<u4')
    a[(a&32767)>0x4280]=0
    table=rn((a<<16).view('<f4').astype(float),bits)
    assert int(meta['word'])*int(abs(Y).max())*n<2**53
    raw=np.empty((v,len(name)),dtype='<i8')
    radius=np.empty(v,dtype='<i8')
    for i,j,x in blocks(m,n,v):
        w=table[x]
        radius[i:j]=roots(np.sum(w*w,axis=1))
        raw[i:j]=matrix(w,Y)
    z=(raw+U//2)//U
    ids=best(z)
    assert int(radius.max())==int(meta['radius'])
    steps=[];C=[]
    for t,key in enumerate(name):
        y=Y[t]
        minimum=max(1,ceildiv(norm(y),(M-E)*8192))
        panel={}
        for k in (1,20):
            controls={r['policy']:r for r in old if r['model']==m and r['bits']==str(bits)
                and r['probe']==key and r['kept']==str(k)}
            assert int(controls['minimum']['step'])==minimum
            cut=int(z[ids[k-1,t],t])*U-U//2-1
            hist=int(controls['hist']['step'])
            chosen={int(d['step']) for d in controls.values()}
            grid={max(minimum,(hist*i+7)//16) for i in range(4,21)}
            grid.update(np.linspace(minimum,256,10,dtype=int).tolist())
            for j in sorted(chosen|{x for x in grid if x<=256}):
                if j not in panel:
                    c=(y+4096*j)//(8192*j)
                    e=ceildiv(norm(y-c*(8192*j)),8192*j)
                    assert c@c<=M*M and e<=E and norm(y)<=(M+e)*(8192*j)
                    panel[j]=(e,len(C));C.append(c)
                e,index=panel[j]
                steps.append((key,t,k,j,e,index,cut//(8192*j),controls))
    C=np.stack(C)
    assert int(meta['word'])*M*n<2**53 and int(meta['word'])*M*n<2**31
    P=np.empty((len(C),v),dtype='<i4')
    for i,j,x in blocks(m,n,v):
        P[:,i:j]=matrix(table[x],C).T
    for key,t,k,j,e,ix,F,controls in steps:
        p=P[ix]+e*radius
        assert np.all(p[ids[:k,t]]>F)
        assert np.all(z[:,t][p<=F]<z[ids[k-1,t],t])
        reg,alt=lower(p,F,k)
        assert min(F,0)<=alt[-1]<=F
        assert max(abs(alt[-1]-int(p.min())),abs(alt[-1]-int(p.max())))<2**23
        assert reg[1]>=alt[1] and reg[2]<=alt[2]
        # The criterion for no outsider edits is independent of the search logic.
        q=p.copy()
        q[ids[:k,t]]=p.min()
        # If every p exceeds F, even the global minimum already fails the test.
        feasible=max(min(0,F),int(q.max()))<=min(F,int(q.min())+65535)
        assert feasible==(alt[0]==5*k)
        base=[policy for policy,r in controls.items() if int(r['step'])==j]
        for policy in base:
            ref=controls[policy]
            assert tuple(map(int,(ref['payload'],ref['positive'],ref['negative'])))==reg[:3]
        rows.append(dict(model=m,bits=bits,probe=key,kept=k,step=j,e=e,
             original_five=int(bool(base)),hist=int('hist' in base),floor=F,ceiling=alt[-1],
             positive=reg[1],negative=reg[2],ordinary=reg[0],
             left=alt[1],right=alt[2],lowered=alt[0],clean=int(feasible),all_negative=int(reg[2]==v)))
    print(m,bits,len(C),len(steps),'steps',flush=True)
def summarize():
    totals=[]
    for meta in read('cover-lists'):
        m,bits,kind,k=[meta[f] for f in ('model','bits','kind','k')]
        ref=[x for x in rows if x['model']==m and x['bits']==int(bits) and x['kept']==int(k)
             and x['probe'].startswith('live')==(kind=='live')]
        keys=list(dict.fromkeys(x['probe'] for x in ref))
        for panel in ('hist','original_five','grid'):
            candidates=[[x for x in ref if x['probe']==key and (panel=='grid' or x[panel])] for key in keys]
            fixed=[min(a,key=lambda x:x['ordinary']) for a in candidates]
            winners=[min(a,key=lambda x:(x['lowered'],x['right'],x['step'])) for a in candidates]
            metrics=lambda choices,field:sum(r[field] for r in choices)
            orig=metrics(fixed,'ordinary')
            if panel!='grid':
                assert orig==int(meta['hist_B' if panel=='hist' else 'best5_B'])
            delta=sum(x['floor']!=x['ceiling'] for x in winners)
            totals.append(dict(model=m,bits=bits,kind=kind,k=k,n=len(keys),panel=panel,
                ordinary=orig,lowered=metrics(winners,'lowered'),with_i32=metrics(winners,'lowered')+4*len(keys),
                moved=delta,changed_step=sum(x['step']!=y['step'] for x,y in zip(fixed,winners)),
                positive=metrics(fixed,'positive'),negative=metrics(fixed,'negative'),left=metrics(winners,'left'),
                right=metrics(winners,'right'),clean=metrics(winners,'clean'),peak=max(r['lowered'] for r in winners)))
    save('ceiling-lists',totals)
if __name__=='__main__':
    check()
    for row in read('cover-ranges'):
        for field in ('first','rows','offset','stop'):row[field]=int(row[field])
        sources.append(row)
    old=read('cover-probes')
    rows=[]
    for r in read('cover-summary'):
        m=r['model']
        with np.load(cache/f'{m}-tied.npz') as data:
            keys,H=probes(m,int(r['width']),data['embed'])
            Y=H*rn(data['gain'],10)
        pick(r,(keys,H,Y))
    save('ceiling-steps',rows)
    summarize()
