"""Build the independent I0261 client with explicit gate and count transcripts."""
from pathlib import Path
import sys,subprocess,package
here=Path(__file__).resolve().parent
out=Path(sys.argv[1])
subprocess.run([sys.executable,'-B',str(here.parent/'state-link/reader.py'),str(out)],check=True)
for mod,fn in [('queries.py',package.queries),('router.py',package.router)]:
    (out/mod).write_bytes(fn((out/mod).read_bytes()))
# Reproduce the frozen worker byte for byte. Only the CPU verifier uses this block.
gate=(here/'gate.py').read_text()
assert gate.count('            last=pt.pop()')==1
(out/'gate.py').write_text(gate.replace('            last=pt.pop()', '            a,b=poles\n            last=pt.pop()'))
a=(out/'read.py').read_text()
def replace(old,new):
    global a
    assert a.count(old)==1,old
    a=a.replace(old,new)
replace('state as sw','state as sw, gate as gt')
replace('tc,head,pair=args','tc,head,pair,gates=args')
replace('v+170*16+path','v+190*16+path')
replace('v+16*169,end-1','v+16*169,v+16*28,v+16*29,v+16*58,v+16*59,v+16*173,*[v+16*k for k in range(174,190)],end-1')
replace('    if head is not None:', '''    for z0 in [gates._replace(claim=add(gates.claim,ONE)),gates._replace(z=add(gates.z,ONE)),
               gates._replace(c=gates.c._replace(state=flip(gates.c.state,0))),
               gates._replace(c=gates.c._replace(value=add(gates.c.value,ONE))),
               gates._replace(c=gates.c._replace(z=add(gates.c.z,ONE)))]:
        bad(14,z0)
    for i in (0,9,10,19,20,24,25):
        d=gates.p[:]
        d[i]=add(d[i],ONE)
        bad(14,gates._replace(p=d))
    if head is not None:''')
replace('pinned,emb,values,finalrow,ids=context','''pinned,emb,values,finalrow,ids,gated=context
    assert len(gated)==48*gt.SIZE''')
replace('            args.append((edges[i],edges[i+1]))','''            args.append((edges[i],edges[i+1]))
            args.append(gt.verify(tr.scope(origin,i,reg[i]),s,gated[i*gt.SIZE:(i+1)*gt.SIZE]))''')
replace('    context=pinned,emb,read(edges),finalrow,ids',"""    gated=(work/f'gates-{s}.bin').read_bytes()
    context=pinned,emb,read(edges),finalrow,ids,gated""")
replace('return tr.verify(*cases[i0][:13],pair)','return tr.verify(*cases[i0][:13],pair,cases[i0][14])')
replace('read(edges),changed,ids))','read(edges),changed,ids,gated))')
replace('    bad=sum(tests(cases[i]',"""    rejected=0
    scope=tr.scope(cases[0][0],0,extras[0][4:260])
    d=gated[:gt.SIZE]
    at=gt.SIZE-bt.SIZE
    for k0 in (0,15,16,31,at-33,at-1,at,at+511,at+512,at+1023,at+1024,len(d)-1):
        refuse(gt.verify,scope,s,flip(d,k0))
    for bad0 in [d[:-1],d+b'x',gated[gt.SIZE:2*gt.SIZE],struct.pack('<Q',low.P)+d[8:]]:
        refuse(gt.verify,scope,s,bad0)
    refuse(gt.verify,scope,(s+1)%24,d)
    refuse(gt.verify,flip(scope,0),s,d)
    vs=read(d[at:at+1024])
    vs[0]=tr.scale(vs[0],4)
    vs[1]=tr.scale(vs[1],(low.P+1)//2)
    moved=d[:at]+tr.little(vs)+d[at+1024:]
    assert d!=moved and bt.roots(moved[at:])==bt.roots(d[at:])
    refuse(gt.verify,scope,s,moved)
    print('rejected',rejected,'gate packets including a product-preserving change')
    bad=sum(tests(cases[i]""")
replace("'embedding',len(emb),","'embedding',len(emb),'gates',len(gated),")
replace("len(finalrow)+len(emb),","len(finalrow)+len(emb)+len(gated),")
replace("    for s,(packet,side) in enumerate(e.build(root)):", """    graw=(root/'gates.bin').read_bytes()
    assert len(graw)==48*24*gt.SIZE
    summary=get('gate')
    assert [x['layer'] for x in summary]==list(range(48))
    assert all(x['sites']==24*gt.MASS for x in summary)
    for s,(packet,side) in enumerate(e.build(root)):""")
replace("        context=pinned,bundles[s],read(chain),row,ids", """        gated=b''.join(graw[(24*i+s)*gt.SIZE:(24*i+s+1)*gt.SIZE] for i in layers)
        context=pinned,bundles[s],read(chain),row,ids,gated""")
replace("            (out/f'edge-{s}.bin').write_bytes(chain)", """            (out/f'edge-{s}.bin').write_bytes(chain)
            (out/f'gates-{s}.bin').write_bytes(gated)
            l=s//23
            bins=struct.unpack('<131072I',(root/f'gate-counts-{l}-{s}.bin').read_bytes())
            assert sum(bins)==gt.MASS
            scope=tr.scope(tr.stamp(pin,layers),l,extras[l][4:260])
            _,zz=gt.begin(scope,s)
            tag=gt.tags(scope)
            def direct(pole):
                out0=ONE
                for pos,n0 in enumerate(bins):
                    if not n0:continue
                    w0=sub(pole,gt.key(tag,pos))
                    while n0:
                        if n0&1:out0=tr.mul(out0,w0)
                        n0>>=1
                        if n0:w0=tr.mul(w0,w0)
                return out0
            end0=(l+1)*gt.SIZE
            assert tuple(map(direct,zz))==bt.roots(gated[end0-bt.SIZE:end0])""")
replace("    print('matched 24 token lookups", """    print('matched',24*48*16*2**20,'gate and up pairs, 2304 gate table products, two direct CPU histogram pairs')
    print('matched 24 token lookups""")
compile(a,'reader','exec')
(out/'read.py').write_text(a)
