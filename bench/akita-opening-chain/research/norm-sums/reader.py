"""I0263. Generate the independent recipient and the all-slot recovery command."""
from pathlib import Path
import sys,subprocess,package
here=Path(__file__).resolve().parent
out=Path(sys.argv[1])
subprocess.run([sys.executable,'-B',str(here.parent/'clamp-starts/reader.py'),str(out)],check=True)
for mod,fn in [('queries.py',package.queries),('router.py',package.widen),('state.py',package.state),('gate.py',package.gate)]:
    (out/mod).write_bytes(fn((out/mod).read_bytes()))
(out/'norms.py').write_bytes((here/'norms.py').read_bytes())
a=(out/'read.py').read_text()
def replace(old,new,n=1):
    global a
    assert a.count(old)==n,(old,a.count(old))
    a=a.replace(old,new)
replace('gate as gt','gate as gt, norms as nr')
replace('v+206*16+path','v+240*16+path')
replace('*range(13),*range(174,206)','*range(28),*range(91,106),*range(174,240)')
replace('off+291*16-1','off+342*16-1')
replace('pair,gates=args','pair,gates,normarg=args')
replace('        bad(14,gates._replace(p=d))','''        bad(14,gates._replace(p=d))
    g0=normarg.tree
    for change in (g0._replace(claim=add(g0.claim,ONE)),g0._replace(z=add(g0.z,ONE)),
                   g0._replace(c=g0.c._replace(state=flip(g0.c.state,0))),
                   g0._replace(c=g0.c._replace(value=add(g0.c.value,ONE))),gates):
        bad(15,normarg._replace(tree=change))
    for i in (0,9,10,19,20,24,25):
        d=g0.p[:]
        d[i]=add(d[i],ONE)
        bad(15,normarg._replace(tree=g0._replace(p=d)))
    for i in (0,8,16376,16384,16392,32760):
        bad(15,normarg._replace(labels=flip(normarg.labels,i)))
    for row in (normarg.labels[:-1],normarg.labels+b'x',struct.pack('<Q',low.P)+normarg.labels[8:],
                struct.pack('<Qq',1<<50,-53687)+normarg.labels[16:],normarg.labels[16384:]+normarg.labels[:16384]):
        bad(15,normarg._replace(labels=row))
    bad(15,normarg._replace(layer=l^1))''')
replace('ids,gated','ids,gated,normed,labels',4)
replace('    assert len(gated)==48*gt.SIZE','''    assert len(gated)==48*gt.SIZE
    assert len(normed)==48*nr.SIZE and len(labels)==48*nr.LABELS''')
replace('            openings.append(tr.verify(*args))','''            tree=nr.verify(tr.scope(origin,i,reg[i]),s,normed[i*nr.SIZE:(i+1)*nr.SIZE])
            args.append(nr.Norm(tree,labels[i*nr.LABELS:(i+1)*nr.LABELS],i))
            openings.append(tr.verify(*args))''')
replace("    gated=(work/f'gates-{s}.bin').read_bytes()", """    gated=(work/f'gates-{s}.bin').read_bytes()
    normed=(work/f'norms-{s}.bin').read_bytes()
    labels=(work/f'rows-{s}.bin').read_bytes()""")
replace('pair,cases[i0][14])','pair,cases[i0][14],cases[i0][15])')
ix=a.index('    rejected=0\n    scope=tr.scope(cases[0]')
end=a.index('    bad=sum(tests',ix)
b=a[ix:end].replace('gated','normed').replace('gt.','nr.').replace('gate packets','norm packets')
a=a[:end]+b+a[end:]
replace("'gates',len(gated),","'gates',len(gated),'norms',len(normed),'rows',len(labels),")
replace("+len(gated),'trusted", "+len(gated)+len(normed)+len(labels),'trusted")
replace("    summary=get('gate')","""    nraw=(root/'norms.bin').read_bytes()
    yraw=(root/'rows.bin').read_bytes()
    assert len(nraw)==24*48*nr.SIZE and len(yraw)==24*48*nr.LABELS
    nsummary=get('norm')
    assert [x['layer'] for x in nsummary]==list(range(48))
    assert all(x['sites']==24*nr.MASS and x['rows']==24*2048 for x in nsummary)
    summary=get('gate')""")
replace('        context=pinned,bundles[s],','''        normed=b''.join(nraw[(24*i+s)*nr.SIZE:(24*i+s+1)*nr.SIZE] for i in layers)
        labels=b''.join(yraw[(24*i+s)*nr.LABELS:(24*i+s+1)*nr.LABELS] for i in layers)
        context=pinned,bundles[s],''')
ix=a.index("            (out/f'gates-{s}.bin').write_bytes(gated)")
end=a.index("            (out/f'last-{s}.bin').write_bytes(row)",ix)
b=a[ix:end].replace('gated','normed').replace('gt.','nr.').replace('gates-','norms-').replace('gate-counts-','norm-counts-')
a=a[:end]+b+"            (out/f'rows-{s}.bin').write_bytes(labels)\n"+a[end:]
replace("    print('matched',24*48*7*2**20","""    print('matched',24*48*2048,'norm rows, 2304 norm table products, two direct CPU histogram pairs')
    print('matched',24*48*7*2**20""")
compile(a,'reader','exec')
(out/'read.py').write_text(a)
