"""Specialize the overlapping count replay for the conditional decision experiment."""
from pathlib import Path
import hashlib,io,sys,tarfile
here=Path(__file__).resolve().parent
old='b31f7fcef407cf6f3081ec225d950c170bbba4915d6ccb2da5fba3a056045367'
catalog='6b991aede0892c9cfe8f38e41e2801c209d6aa926db1b5d9a7096978bb2533b4'
def edit(raw,*edits):
    code=raw.decode()
    for a,b in edits:
        assert a in code,a
        code=code.replace(a,b)
    compile(code,'worker','exec')
    return code.encode()
def queries(raw):
    return edit(raw,('I0256','I0257'),('slot-133','slot-143'),
        ('24,200,4','24,215,4'),('140','150'),(old,catalog),
        ('import early as e, binary as bt','import early as e, binary as bt, decision as hd'),
        ('z=vals[133:]','z=vals[143:]'),('s*133','s*143'),('i<133','i<143'),('128+i-133','128+i-143'),
        ('first,q,inputs,tc):','first,q,inputs,tc,head=None):'),
        ('    v=add(v,goal)','''    v=add(v,goal)
    assert (l==47)==(head is not None)
    if head is not None:
        masks=hd.weights(head,st)
        v=add(v,masks[0])'''),
        ("    assert v==add(local,bt.terminal",'''    if head is not None:local=add(local,hd.terminal(masks,u,t,vals[133:143]))
    assert v==add(local,bt.terminal'''))
def driver(raw):
    return edit(raw,('140','150'),('import binary as bt,walk','import binary as bt,walk,decision as hd'),
        ('    assert not flag.item()', '''    if l==47:
        global choices
        x,logits=model.decision
        ids=ints(model.pred)
        top=logits.gather(1,ids.long()[:,None]).contiguous()
        choices=list(zip(model.pred,top.flatten().cpu().tolist()))
        assert len(choices)==L and x.shape==(L,5120)
        assert top.dtype==x.dtype==logits.dtype==torch.int64
        d.launch('decisionD',790,L,x,logits,ids,top,w,flag)
        (d.result/'scores.bin').write_bytes(struct.pack('<24q',*(v for _,v in choices)))
    assert not flag.item()'''),
        ('def reduce(w,coeff,tab,claims,st,routed):','''def reduce(w,coeff,tab,claims,st,routed,decision):
    if decision:
        left=d.alloc(30*L*N)
        right=d.alloc(30*L*N//2)
        vector=gpu([sum(z0[1],[]) for z0 in decision])
        d.launch('setupD',4096,L,w,vector,gpu([line[2] for line in decision]),left)'''),
        ('        row=[data[s*degree:(s+1)*degree] for s in range(L)]','''        if decision:
            d.launch('evalD',chunks,L*degree,left,size,degree,None,0,partial)
            d.launch('evalD',1,L*degree,None,size,degree,partial,chunks,output)
            data=[add(v,u) for v,u in zip(data,d.elems(output[:L*degree]),strict=True)]
        row=[data[s*degree:(s+1)*degree] for s in range(L)]'''),
        ("        d.launch('busFold',", """        if decision:
            d.launch('busFold',(30*size//2+255)//256,L,left,30*size//2,xs,right)
            left,right=right,left
        d.launch('busFold',"""),
        ('    begin=sync()\n    u,t,st,rounds=reduce(w,coeff,tab,claims,st,routed)', '''    now=sync()
    extra=[]
    if l==47:
        extra=[hd.weights(h,st) for h in model.evidence]
        claims=[add(c,z0[0]) for c,z0 in zip(claims,extra,strict=True)]
    begin=sync()
    u,t,st,rounds=reduce(w,coeff,tab,claims,st,routed,extra)'''),
        ('equation_s=begin-built','equation_s=now-built,head_masks_s=begin-now'))
def package(prior,work):
    manifest=(prior/'inputs.sha256').read_bytes()
    assert manifest==(here.parents[1]/'results/binary-trace/inputs.sha256').read_bytes()
    files={}
    for row in manifest.decode().splitlines():
        h,name=row.split()
        files[name]=(prior/name).read_bytes()
        assert hashlib.sha256(files[name]).hexdigest()==h
    files['model.ptx']=(work/'model.ptx').read_bytes()
    files['pool']=(work/'linux/pool').read_bytes()
    files['trace.akita']=(work/'local/trace.akita').read_bytes()
    assert hashlib.sha256(files['trace.akita']).hexdigest()==catalog
    files['decision.py']=(here/'decision.py').read_bytes()
    files['queries.py']=queries(files['queries.py'])
    files['live.py']=driver(files['live.py'])
    files['dense.py']=edit(files['dense.py'],('foldC".split()','foldC decisionD setupD evalD".split()'))
    files['trace.py']=edit(files['trace.py'],
        ('        worker.prove(layer,model)','        if layer<47:worker.prove(layer,model)'),
        ('    head=clock()\n    store.bank.clear()','    head=clock()'),
        ('    assert pred==tokens\n    store.bank.clear()', '''    assert pred==tokens
    model.pred=pred
    computed=clock()
    worker.prove(47,model)
    checked=clock()'''),
        ('head_s=done-head','head_s=computed-head+done-checked,vocabulary_s=computed-head,last_block_s=checked-computed'))
    files['reunite.py']=edit(files['reunite.py'],('            self.head(x,z)','            self.decision=x,z'),
        ('    model.words=torch.empty(8<<26', '''    worker.L=4 if l==47 else 6 if l%2 else 8
    model.words=torch.empty(worker.L<<26'''),
        ('for offset in (0,8,16):','for offset in range(0,24,worker.L):'),
        ("'makeKeys',1<<18,8,model.raw[offset:]", "'makeKeys',1<<18,worker.L,model.raw[offset:]"))
    files['inside.py']=edit(files['inside.py'],('import time,live','import time,live,decision as hd'),
        ('        spec=[m.headpoint(a) for a in self.caps]','''        self.caps=[hd.bind(c,a) for c,a in zip(self.caps,live.choices,strict=True)]
        spec=[m.headpoint(a) for a in self.caps]'''),
        ('        self.reduce(48,x,tags)','''        self.reduce(48,x,tags)
        q,last=self.input48
        self.evidence=[hd.Head(live.choices[s],spec[s],self.heads[s],q,last[s][0]) for s in range(L)]'''),
        ('        if l in live.layers:self.ended=(t,q,x)','''        if l==48:self.input48=q,x
        if l in live.layers:self.ended=(t,q,x)'''),
        ('    model.weights.bank.clear()', '''    if l==47:
        model.head(*model.decision)
        del model.decision
    model.weights.bank.clear()'''))
    files['early.py']=edit(files['early.py'],
        ('counts=None,return_inputs=False):','counts=None,return_inputs=False,choice=None):'),
        ('            spec=m.headpoint(cap)','''            import decision
            cap=decision.bind(cap,choice)
            spec=m.headpoint(cap)'''))
    files['h100.py']=edit(files['h100.py'],('return_inputs=True)','return_inputs=True,choice=live.choices[i])'))
    for k,v in files.items():
        if k.endswith('.py'):compile(v,k,'exec')
    files['inputs.sha256']=''.join(hashlib.sha256(v).hexdigest()+'  '+k+'\n' for k,v in files.items()).encode()
    (work/'inputs.sha256').write_bytes(files['inputs.sha256'])
    with tarfile.open(work/'bundle.tar','w:xz',preset=3) as ar:
        for name,raw in files.items():
            f=tarfile.TarInfo(name)
            f.mode=0o755 if name in ('pool','opening') else 0o644
            f.size=len(raw)
            ar.addfile(f,io.BytesIO(raw))
    print('archive',len(files),hashlib.sha256((work/'bundle.tar').read_bytes()).hexdigest())
if __name__=='__main__':package(*map(Path,sys.argv[1:]))
