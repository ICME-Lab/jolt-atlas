# I0264. A fourth lookup and four contractions with one common source.
import attention as at
from attention import total
atTimes=[]
def initA(model):
    global rawA,lutA
    if not atTimes:
        rawA=d.upload(at.raw,'<i4')
        lut=np.full(4097,-1,dtype='<i4')
        lut[0]=0
        for j,y in enumerate(at.positive):lut[y]=32768+16*j
        lutA=ints(lut)
    model.aid=torch.empty((L,30,N),device='cuda',dtype=torch.int16)
    model.arem=torch.empty_like(model.aid)
    model.apos=torch.zeros((L,1024,64),device='cuda',dtype=torch.int16)
    model.aflag=array(1).zero_()
def saveA(model,j,outputs):
    index,rem=model.aid[j],model.arem[j]
    for g in range(8):
        s,m0,e0,z0,u=outputs[g]
        assert all(v.is_contiguous() and v.dtype==torch.int64 for v in (s,m0,e0,z0,u,outputs['o']))
        p=s.argmax(dim=-1)
        d.launch('encodeA',2048,5,g,s,m0,e0,p,rawA,index,rem,model.apos[j],model.aflag)
        d.launch('slackWordsA',512,5,g,z0,u,outputs['o'],index,rem,model.aflag)
def storeA(model,w):
    assert not model.aflag.item()
    d.launch('sealA',4096,L,w,model.aid,model.arem,model.apos,rawA)
    del model.arem,model.aflag
def countA(model,w):
    bins=torch.zeros((L,131073),device='cuda',dtype=torch.int32)
    tmp=torch.empty(2<<26,device='cuda',dtype=torch.int32)
    for s in range(0,L,2):
        d.launch('keysA',20*4096,2,w[282*s:],model.aid[s:],lutA,tmp)
        d.launch('histTyped',4096,2,tmp,bins[s:],60)
    assert not bins[:,-1].any().item() and (bins.sum(1)==at.MASS).all().item()
    d.launch('storeG',512,L,bins,w[104:])
    model.apre=bins
def pairA(a,n,L=L):
    chunks=min(512,(n//2+255)//256)
    tmp=d.alloc(L*chunks*3)
    msg=d.alloc(L*3)
    d.launch('busMsg',chunks,L,a,1,n,None,0,tmp)
    d.launch('busMsg',1,L,None,1,n,tmp,chunks,msg)
    data=d.elems(msg)
    return [data[3*s:3*s+3] for s in range(L)]
def argumentsA(w,sel,root,trees):
    # The only dense arrays with 25 axes are the value and slack factors.
    st=[at.intent(root,s,v) for s,v in enumerate(trees)]
    tapes=[bytearray() for _ in st]
    def bind(rows,start=0):
        for s,raw in enumerate(rows,start):
            st[s]=at.point(st[s],raw)
            tapes[s].extend(little(raw))
    def descend(a,length,degree,columns,indices,claims=None,params=None,initial=None,offset=0,L=L):
        pts=[[] for _ in range(L)]
        n=1<<length
        b=d.alloc(L*columns*n//2)
        for step in range(length):
            if step==0 and initial is not None:rows=initial
            elif degree==2:rows=pairA(a,n,L)
            else:
                chunks=min(128,(n//2+255)//256)
                groups=(degree+1)*L
                tmp=d.alloc(groups*chunks)
                msg=d.alloc(groups)
                d.launch('messageA',chunks,groups,a,params,n,degree,None,0,tmp)
                d.launch('messageA',1,groups,None,None,n,degree,tmp,chunks,msg)
                data=d.elems(msg)
                rows=[data[s*(degree+1):(s+1)*(degree+1)] for s in range(L)]
            next0=[]
            draw=[]
            for s,row in enumerate(rows):
                if claims is not None:
                    assert add(*row[:2])==claims[s],('attention',length,step,degree,s,add(*row[:2]),claims[s])
                raw=row[:1]+row[2:]
                st[s+offset],t=at.advance(st[s+offset],raw)
                tapes[s+offset].extend(little(raw))
                pts[s].append(t)
                draw.append(t)
                next0.append(r.evaluate(row,t) if degree==2 else q.interp(row,t))
            claims=next0
            n//=2
            d.launch('busFold',(columns*n+255)//256,L,a,columns*n,d.gpu_e(draw),b)
            a,b=b,a
        result=d.elems(a[:L*columns])
        ends=[[result[columns*s+i] for i in indices] for s in range(L)]
        bind(ends,offset)
        if degree==2:assert all(mul(*x)==y for x,y in zip(ends,claims,strict=True))
        return pts,ends,claims
    start=sync()
    score=[]
    value=[]
    for tree in trees:
        p=tree.p
        delta,lam,rho=at.roles(p)
        a,f=eq(p[10:19]),eq(p[:10])
        mass,_=at.prefix(f,a,[ZERO]*1024)
        score.append(f+a+mass+delta)
        value.append(eq(p[:7])+eq(p[10:20])+lam+rho)
    torch.cuda.empty_cache()
    v=gpu(value)
    z0=d.alloc(2*L*65536)
    d.launch('projectVA',160,L,w,v,z0)
    missing=d.alloc(L)
    d.launch('missingA',1,L,sel,v,z0,missing)
    def panel(j):
        a=d.alloc(2*6*(1<<25)).zero_()
        d.launch('valueA',40*2048,6,w[282*j:],sel[j:],v[1232*j:],z0[2*65536*j:],a)
        return a
    b=d.alloc(2*L*(1<<23)).zero_()
    d.launch('scoreA',20,L,w,sel,gpu(score),b)
    g0=pairA(b,1<<23)
    v0=[row for j in range(0,L,6) for row in pairA(panel(j),1<<25,6)]
    sums=[[add(*x[:2]),add(*y[:2]),z] for x,y,z in zip(g0,v0,d.elems(missing),strict=True)]
    bind(sums)
    ready=sync()
    G,gb,_=descend(b,23,2,2,[0,1],initial=g0)
    del b
    gend=sync()
    torch.cuda.empty_cache()
    V,vu=[],[]
    for j in range(0,L,6):
        pts,ends,_=descend(panel(j),25,2,2,[0,1],initial=v0[j:j+6],offset=j,L=6)
        V.extend(pts)
        vu.extend(ends)
    vend=sync()
    torch.cuda.empty_cache()
    coins=[at.fresh(u,b'key mix',4) for u in st]
    eqs=[at.equations(t.p,g,v,c) for t,g,v,c in zip(trees,G,V,coins,strict=True)]
    targets=[q.sub(dot(coins[s],gb[s]+[vu[s][1],sums[s][2]]),eqs[s][2]) for s in range(L)]
    cols=gpu([sum(f+h,[]) for f,h,_ in eqs])
    x=d.alloc(L*16*65536).zero_()
    d.launch('keyA',256,L,w,z0,gpu([eq(g[:7]) for g in G]),cols,x)
    d.launch('scatterKeyA',4,1,sel,cols,x)
    # Keep the original K,V projections before the in-place key descent.
    y=d.alloc(L*28*65536)
    before=x.view(L,16*65536,2)[:,:2*65536].contiguous()
    K,ends,left=descend(x,16,3,16,[0,1,10,11],targets)
    x.view(L,16*65536,2)[:,:2*65536].copy_(before)
    saved=[at.key_end(t,k,u) for t,k,u in zip(eqs,K,ends,strict=True)]
    remaining=[q.sub(l,v[0]) for l,v in zip(left,saved,strict=True)]
    rnd=[at.guard(t) for t in st]
    weights=gpu([eq(w0[:10])+eq(w0[10:16])+eq(k[10:]) for w0,k in zip(rnd,K,strict=True)])
    par=gpu([saved[s][1]+K[s][:10]+rnd[s][16:] for s in range(L)])
    kend=sync()
    d.launch('rowA',256,L,w,cols,weights,x,y)
    I,last,check=descend(y,16,12,28,[0,1,*range(8,18)],remaining,par)
    result=[]
    for s in range(L):
        assert check[s]==at.row_end(eqs[s],K[s],saved[s][1],rnd[s],I[s],last[s]),('selection endpoint',s)
        result.append(at.Proof(trees[s],st[s],sums[s],G[s],V[s],K[s],I[s],ends[s]+last[s]+[vu[s][0]]))
    done=sync()
    return tapes,result,dict(scans_s=ready-start,score_s=gend-ready,value_s=vend-gend,key_s=kend-vend,index_s=done-kend)
def attentionProof(l,model):
    start=sync()
    w,info=model.sealed
    scope=q.scope(base,l,registry[l])
    model.atable=d.alloc(at.N)
    d.launch('tableG',512,1,d.gpu_e(at.tags(scope)),rawA,model.atable)
    occurrence.L=12
    job=SimpleNamespace(gpre=model.apre,gslots=[],words=torch.empty(occurrence.L<<26,device='cuda',dtype=torch.int32))
    del model.apre
    saved=[]
    for offset in (0,12):
        d.launch('keysA',20*4096,occurrence.L,w[282*offset:],model.aid[offset:],lutA,job.words)
        saved.extend(occurrence.proveA(l,job,offset,scope,model.atable,None))
    del job.words,model.aid
    after=sync()
    leaves,tapes=walk.gcount(l,job,w[104:],model.atable)
    counted=sync()
    trees=[at.Gate(p,z,claim,c) for (p,z,claim,_),c in zip(saved,leaves,strict=True)]
    more,model.attarg,times=argumentsA(w,model.apos,scope,trees)
    del model.apos
    with (d.result/'attention.bin').open('ab') as out:
        for s,((p,z,claim,raw),tape,tail) in enumerate(zip(saved,tapes,more,strict=True)):
            packet=little([claim])+raw[32:]+tape+tail
            assert len(packet)==at.SIZE
            if s==0 and l in (0,1,47):assert at.verify(scope,s,packet)==model.attarg[s]
            out.write(packet)
    end=sync()
    info.update(attention_s=end-start)
    atTimes.append(dict(layer=l,occurrence_s=after-start,count_s=counted-after,sites=L*at.MASS,**times,**fixed.memory()))
    d.save('attention.json',atTimes)
    d.log('attention checked',l,L*at.MASS,round(end-start,3),round(atTimes[-1]['allocated']/1e9,3))
