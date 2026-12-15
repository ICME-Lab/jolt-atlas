"""I0264. Add the attention proof to the signed norm package."""
from pathlib import Path
import hashlib,io,re,sys,tarfile
here=Path(__file__).resolve().parent
catalog='9a416ba38eee8231c8158291d25ad936ffdfca64ec5e2043526026e25eb42610'
def edit(raw,*edits):
    code=raw.decode()
    for a,b in edits:
        assert a in code,a
        code=code.replace(a,b)
    compile(code,'worker','exec')
    return code.encode()
def widen(raw):
    data=raw.decode()
    for i,j in [(342,423),(228,282),(235,289),(236,290),(237,291),(240,294)]:
        data=re.sub(r'\b'+str(i)+r'\b',str(j),data)
    return data.encode()
def queries(raw):
    return edit(widen(raw),('I0263','I0264'),('24,423,4,4096','24,423,2,8192'),
        ('06304815818c48ac01a8b48a8ae3ad85e59a378890a19f7d42012ee4dc7cad76',catalog),
        ('norms as nr','norms as nr, attention as at'),('gates,normarg):','gates,normarg,attarg):'),
        ('nr.link(gt.link(sw.link(bt.link(cap,tc),pair),gates),normarg)',
         'at.link(nr.link(gt.link(sw.link(bt.link(cap,tc),pair),gates),normarg),attarg)'),
        ('digests=[j.digest(s,a) for s,a in enumerate(row)]','digests=[(planeDigest if i==21 else j.digest)(s,a) for s,a in enumerate(row)]'),
        ('def split(record):','''def planeDigest(s,line):
    assert 0<=s<L and len(line)==294
    return H(struct.pack('<BBH',3,s,len(line))+little(line))
def planeAbsorb(st,s,line,sibs):
    assert len(sibs)==j.path_bytes(s)
    x=planeDigest(s,line)
    for i in range(len(sibs)//32):
        bit=s>>i&1 if i<3 else s>>3&1 if i==3 and s<16 else int(s>=16)
        y=sibs[32*i:32*i+32]
        x=j.parent(y,x) if bit else j.parent(x,y)
    return j.follow(st,x)
def split(record):'''),
        ('st=j.absorb(st,s,vals,data.take(path))','st=planeAbsorb(st,s,vals,data.take(path))'),
        ('    v=add(v,add(coeffG', '''    coeffA=at.weights(st,root,attarg)
    v=add(v,coeffA[0])
    v=add(v,add(coeffG'''),
        ('    local=add(local,nr.terminal','    local=add(local,at.terminal(root,coeffA,u,t,vals))\n    local=add(local,nr.terminal'))
def capture(raw):
    return edit(raw,
        ('        self.normRc=torch.empty','        import live\n        live.initA(self)\n        self.normRc=torch.empty'),
        ("'a_w'):outputs[name]=z","'a_w','o'):outputs[name]=z\n            if name=='pair_capture':outputs[z[0]]=z[1:]"),
        ("                self.normRc[j,0]", "                live.saveA(self,j,outputs)\n                self.normRc[j,0]"),
        ('        store.load(layer)', '''        if worker.live.pending is not None:worker.live.drain()
        import profiles
        store.load(layer)
        profiles.measure(layer,store.bank)'''),
        ('    last=[]', '''    profiles.measure(48,{'Wh':store.bank['Wh']})
    last=[]'''),
        ('    assert pred==tokens','    assert pred==tokens\n    del store.bank["Wh"]'))
def panels(raw):
    return edit(raw,
        ('torch.empty(8<<26','torch.empty(2<<26'),('for s in (0,8,16):','for s in range(0,24,2):'),
        ('4096,8,','4096,2,'))
def driver(raw):
    raw=panels(widen(raw))
    i=raw.index(b'    a=d.alloc(L*109*N)')
    j=raw.index(b'    partial=d.alloc(512*L*11)',i)
    raw=raw[:i]+b'''    scratch=d.alloc(4*120*N)
    other=d.alloc(L*60*1024)
    publicA=attable.repeat((8,1))
    otherA=d.alloc(N//2)
    def panel(off):
        d.launch('factorsT',4096,4,w[282*off:],coeff[465*off:],scratch,routed)
'''+raw[j:]
    i=raw.index(b'        n1=109*size//2')
    j=raw.index(b"        d.launch('busFold',(size//2+255)//256,1,publicN",i)
    raw=raw[:i]+b'''        n1=120*size//2
        if not step:
            b=d.alloc(L*n1)
            for off in range(0,L,4):
                panel(off)
                d.launch('busFold',(n1+255)//256,4,scratch,n1,xs[off:],b[n1*off:])
            del scratch
            a=d.alloc(L*n1//2)
        else:d.launch('busFold',(n1+255)//256,L,a,n1,xs,b)
        d.launch('busFold',(size//2+255)//256,1,publicA,size//2,xs,otherA)
        publicA,otherA=otherA,publicA
'''+raw[j:]
    raw=edit(raw,('    normSeal(l,model,w,flag)','    normSeal(l,model,w,flag)\n    storeA(model,w)'),
        ('    normCounts(l,model,w)\n    made=sync()', '''    normCounts(l,model,w)
    normed=sync()
    countA(model,w)
    counted=sync()
    import profiles
    profiles.measure(l,{'trace':w})
    made=sync()'''),('histogram_s=made-encoded,norm_histogram_s=made-middle',
        'histogram_s=counted-encoded,norm_histogram_s=normed-middle,att_histogram_s=counted-normed,width_s=made-counted'),
        ('M*4*128','M*B*128'),('M,4,128,2','M,B,128,2'),("'partsT',M*2","'partsT',M"),('b[10:12]','b[10:13]'),
        ('routers,entries,nexttable):','routers,entries,nexttable,attable):'),
        ("        d.launch('mixT',chunks,L*degree,publicG,publicN,a,tab,coeff,n,time,routed,None,0,partial)",
        """        if step:
            d.launch('mixT',chunks,L*degree,publicA,publicG,publicN,a,tab,coeff,n,time,routed,None,0,partial)
        else:
            for off in range(0,L,4):
                panel(off)
                d.launch('mixT',chunks,4*degree,publicA,publicG,publicN,scratch,tab[60*1024*off:],coeff[465*off:],n,time,routed,None,0,partial[off*degree*chunks:])"""),
        ("'mixT',1,L*degree,None,None,None,None,None,n","'mixT',1,L*degree,None,None,None,None,None,None,n"),
        ('cur=SimpleNamespace(normarg=', 'cur=SimpleNamespace(attarg=model.attarg,atable=model.atable,normarg='),
        ('del model.normarg,model.normtable','del model.attarg,model.atable,model.normarg,model.normtable'),
        ('nr.link(gt.link(sw.link(bt.link(c,tc),a),g),n),ZERO) for c,tc,a,g,n in zip(model.caps,tables,pair,model.gates,model.normarg,',
         'at.link(nr.link(gt.link(sw.link(bt.link(c,tc),a),g),n),z1),ZERO) for c,tc,a,g,n,z1 in zip(model.caps,tables,pair,model.gates,model.normarg,model.attarg,'),
        ('    coeff=gpu([a+b+y[1]+z0[1]+g[1]+n[1] for a,b,y,z0,g,n in zip(ctrl,extra,routers,links,typed,norms,strict=True)])',
         '''    att=[at.weights(st,q.scope(base,l,registry[l]),g) for g in model.attarg]
    claims=[add(v,w0[0]) for v,w0 in zip(claims,att,strict=True)]
    coeff=gpu([a+b+y[1]+z0[1]+g[1]+n[1]+a0[1] for a,b,y,z0,g,n,a0 in zip(ctrl,extra,routers,links,typed,norms,att,strict=True)])'''),
        ('len(coeff)==L*372','len(coeff)==L*465'),
        ('+n[3]+n[4] for tc,y,z0,g,n in zip(tables,routers,links,typed,norms,strict=True)])',
         '+n[3]+n[4]+sum((eq(pt) for pt in a0[2]),[])+sum(a0[3],[]) for tc,y,z0,g,n,a0 in zip(tables,routers,links,typed,norms,att,strict=True)])'),
        ('len(vec)==L*26624','len(vec)==L*44032'),('L*43*1024','L*60*1024'),
        ('routers,model.gtable,model.normtable)','routers,model.gtable,model.normtable,model.atable)'))
    return raw+b'\n'+(here/'device.py').read_bytes()
def package(prior,work):
    manifest=(prior/'inputs.sha256').read_bytes()
    assert manifest==(here.parents[1]/'results/norm-sums/inputs.sha256').read_bytes()
    files={}
    for row in manifest.decode().splitlines():
        h,name=row.split()
        files[name]=(prior/name).read_bytes()
        assert hashlib.sha256(files[name]).hexdigest()==h
    files['h100.py']=edit(files['h100.py'],('import torch\n','os.environ["PYTORCH_ALLOC_CONF"]="expandable_segments:True"\nimport torch\n'))
    files['pool']=(work/'linux/pool').read_bytes()
    files['model.ptx']=(work/'model.ptx').read_bytes()
    files['trace.akita']=(work/'local/trace.akita').read_bytes()
    assert hashlib.sha256(files['trace.akita']).hexdigest()==catalog
    files['attention.py']=(here/'attention.py').read_bytes()
    files['profiles.py']=(here.parent/'low-bit-operators/profiles.py').read_bytes()
    for name,fn in [('queries',queries),('trace',capture),('router',widen),('live',driver),('walk',widen)]:
        files[name+'.py']=fn(files[name+'.py'])
    files['live.py']=edit(files['live.py'],('st=j.group(st,vals)','st=j.bind(st,[q.planeDigest(s,line) for s,line in enumerate(vals)])'))
    files['walk.py']=edit(panels(files['walk.py']),("1<<18,8,model.raw","1<<18,2,model.raw"))
    files['integer_model/model.py']=edit(files['integer_model/model.py'],
        ('            acc = acc.view(n, heads_per_group, p.dh)', '''            acc = acc.view(n, heads_per_group, p.dh)
            note('pair_capture', layer, (g,s,m,e,Z,acc))'''))
    worker=files['worker.py']
    files['worker.py']=worker+edit(worker[worker.index(b'\ndef proveN'):],('proveN','proveA'),
        ('import norms as gt','import attention as gt'),('norm-counts-','att-counts-'))
    files['source.py']=edit(files['source.py'],
        ('        self.reader.send(raw,[view],self.stage)', '''        self.reader.send(raw,[view],self.stage)
        if self.stage=="inference" and key.endswith(".ffn_up_exps.weight"):
            assert raw.numel()==3019898880
            self.compressed_up=key,raw'''),
        ('    def load(self,layer):','''    def routedUp(self,l):
        key,raw=self.compressed_up
        assert key==f'blk.{l}.ffn_up_exps.weight'
        planes=torch.from_numpy(self.planes[key].view("<i8")).cuda()
        w=torch.empty(self.shape[key],device="cuda",dtype=torch.int16)
        d.launch("matrix",planes.shape[0]*4096,1,raw,planes,self.gpu_gain,w,self.exps[key])
        return w
    def load(self,layer):'''))
    files['inside.py']=edit(files['inside.py'],
        ('    if l in live.layers:live.seal(l,model)', """    if l%2:del model.weights.bank['Wur']
    if l in live.layers:live.seal(l,model)"""),
        ('            w=self.weights.bank[b.name]',"""            w=self.weights.routedUp(l) if b.name=='Wur' else self.weights.bank[b.name]"""),
        ("        del proj","        del proj,w"),
        ("        secondscan=sync()","""        del w
        if l<48 and l%2:del self.weights.compressed_up
        secondscan=sync()"""),
        ('        del self.raw','        del self.raw\n        torch.cuda.empty_cache()'),
        ('        live.normProof(l,model)','        live.normProof(l,model)\n        live.attentionProof(l,model)'),
        ('        model.head(*model.decision)', '''        model.weights.bank.clear()
        model.weights.bank["Wh"]=model.weights.tensor("output.weight")
        model.head(*model.decision)'''))
    files['dense.py']=edit(files['dense.py'],('histTyped rootsG','histTyped encodeA slackWordsA sealA keysA scoreA projectVA valueA missingA keyA scatterKeyA rowA messageA widthA rootsG'))
    files['reunite.py']=edit(files['reunite.py'],('worker.L=2 if l==47 else 3 if l%2 else 6','worker.L=1 if l%2 else 6'),('packed[228*offset:]','packed[282*offset:]'))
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
