"""Device additions for the 64-role row proof."""
import norms as nr
normTimes=[]
def normSeal(l,model,w,flag):
    global rawN
    if l==0:rawN=d.upload(nr.raw,'<i4')
    summaries=torch.empty((24,2,1024,2),dtype=torch.int64,device='cuda')
    d.launch('encodeN',1024,L,w,model.normRc,model.normW,summaries,flag)
    assert not flag.item(),('norm layout or quotient',l)
    raw=d.byte(summaries)
    labels=[raw[i*nr.LABELS:(i+1)*nr.LABELS] for i in range(L)]
    assert len(raw)==L*nr.LABELS
    rc=[]
    for row in labels:
        values=nr.decode(row,l)
        rc.extend(x for i in (2,5) for x,y in values[i])
    assert d.byte(model.normRc)==np.asarray(rc,dtype='<i8').tobytes(),('reciprocal',l)
    del model.normW,model.normRc
    model.labels=labels
    with (d.result/'rows.bin').open('ab') as f:f.write(raw)
def normCounts(l,model,w):
    bins=torch.zeros((L,131073),device='cuda',dtype=torch.int32)
    tmp=torch.empty(8<<26,device='cuda',dtype=torch.int32)
    for s in (0,8,16):
        d.launch('keysN',10*4096,8,w[228*s:],tmp)
        d.launch('histTyped',4096,8,tmp,bins[s:],64)
    assert not bins[:,-1].any().item() and (bins.sum(1)==nr.MASS).all().item()
    d.launch('storeG',512,L,bins,w[50:])
    model.npre=bins
def normProof(l,model):
    start=sync()
    w,info=model.sealed
    scope=q.scope(base,l,registry[l])
    model.normtable=d.alloc(nr.N)
    d.launch('tableG',512,1,d.gpu_e(nr.tags(scope)),rawN,model.normtable)
    occurrence.L=12
    job=SimpleNamespace(gpre=model.npre,gslots=[],words=torch.empty(occurrence.L<<26,device='cuda',dtype=torch.int32))
    del model.npre
    saved=[]
    for offset in (0,12):
        d.launch('keysN',10*4096,occurrence.L,w[228*offset:],job.words)
        saved.extend(occurrence.proveN(l,job,offset,scope,model.normtable,None))
    del job.words
    after=sync()
    leaves,tapes=walk.gcount(l,job,w[50:],model.normtable)
    model.normarg=[]
    with (d.result/'norms.bin').open('ab') as out:
        for (p,z,claim,raw),c,tape,row in zip(saved,leaves,tapes,model.labels,strict=True):
            packet=little([claim])+raw[32:]+tape
            assert len(packet)==nr.SIZE
            out.write(packet)
            model.normarg.append(nr.Norm(nr.Gate(p,z,claim,c),row,l))
    del model.labels
    end=sync()
    info.update(norm_occurrence_s=after-start,norm_count_s=end-after)
    normTimes.append(dict(layer=l,occurrence_s=after-start,count_s=end-after,rows=L*2048,sites=L*nr.MASS,**fixed.memory()))
    d.save('norm.json',normTimes)
    d.log('norms checked',l,L*2048,round(end-start,3),round(normTimes[-1]['allocated']/1e9,3))
