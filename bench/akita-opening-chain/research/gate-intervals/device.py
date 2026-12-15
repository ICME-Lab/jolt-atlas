"""Live gate argument. These functions are appended to the trace producer."""
import gate as gt
import worker as occurrence
heightG=[1024,1024]*16+[1024,0]*16
gateTimes=[]
def gateSeal(l,model,w,flag):
    global rawG
    if not l:
        assert torch.equal(model.tables.silu,ints(gt.TS).long())
        rawG=d.upload(gt.raw,'<i4')
    d.launch('sealG',16*4096,L,w,rawG,flag)
    assert not flag.item(),('gate layout or reference',l)
def gateCounts(l,model,w):
    h=ints(heightG)
    bins=torch.zeros((L,131073),device='cuda',dtype=torch.int32)
    tmp=torch.empty(8<<26,device='cuda',dtype=torch.int32)
    for s in (0,8,16):
        d.launch('keysG',16*4096,8,w[178*s:],tmp)
        d.launch('histogram',4096,8,tmp,bins[s:],h)
    assert not bins[:,-1].any().item() and (bins.sum(1)==gt.MASS).all().item()
    d.launch('storeG',512,L,bins,w)
    model.gpre=bins
    model.gslots=[]
def gateProof(l,model):
    start=sync()
    w,info=model.sealed
    scope=q.scope(base,l,registry[l])
    model.gtable=d.alloc(gt.N)
    d.launch('tableG',512,1,d.gpu_e(gt.tags(scope)),rawG,model.gtable)
    # Release the occurrence buffer between the two independent product arguments.
    torch.cuda.empty_cache()
    occurrence.L=12
    model.words=torch.empty(occurrence.L<<26,device='cuda',dtype=torch.int32)
    saved=[]
    for offset in (0,12):
        d.launch('keysG',16*4096,occurrence.L,w[178*offset:],model.words)
        saved.extend(occurrence.proveG(l,model,offset,scope,model.gtable,heightG))
    model.words=None
    after=sync()
    leaves,tapes=walk.gcount(l,model,w,model.gtable)
    result=[]
    with (d.result/'gates.bin').open('ab') as out:
        for (p,z,claim,raw),c,tape in zip(saved,leaves,tapes,strict=True):
            packet=little([claim])+raw[32:]+tape
            assert len(packet)==gt.SIZE
            out.write(packet)
            result.append(gt.Gate(p,z,claim,c))
    model.gates=result
    end=sync()
    info.update(gate_occurrence_s=after-start,gate_count_s=end-after)
    gateTimes.append(dict(layer=l,occurrence_s=after-start,count_s=end-after,sites=L*gt.MASS,**fixed.memory()))
    d.save('gate.json',gateTimes)
    d.log('gate checked',l,L*16*N,round(end-start,3),round(gateTimes[-1]['allocated']/1e9,3))
