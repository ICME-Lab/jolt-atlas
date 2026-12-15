"""I0264. CPU-only recipient and reconstruction of each independent slot."""
from pathlib import Path
import sys,subprocess,package
here=Path(__file__).resolve().parent
out=Path(sys.argv[1])
subprocess.run([sys.executable,'-B',str(here.parent/'norm-sums/reader.py'),str(out)],check=True)
for mod,fn in [('queries.py',package.queries),('router.py',package.widen)]:
    (out/mod).write_bytes(fn((out/mod).read_bytes()))
(out/'attention.py').write_bytes((here/'attention.py').read_bytes())
a=(out/'read.py').read_text()
def replace(old,new,n=1):
    global a
    assert a.count(old)==n,(old,a.count(old))
    a=a.replace(old,new)
replace('norms as nr','norms as nr, attention as atn')
replace('v+240*16+path','v+294*16+path')
replace('*range(174,240)','*range(174,294)')
replace('off+342*16-1','off+423*16-1')
replace("traffic['inference']['bytes']==232119595520","traffic['inference']['bytes']==232119595520+848601600")
replace('gates,normarg=args','gates,normarg,attarg=args')
replace('    bad(15,normarg._replace(layer=l^1))','''    bad(15,normarg._replace(layer=l^1))
    bad(16,attarg._replace(st=flip(attarg.st,0)))
    bad(16,attarg._replace(tree=normarg.tree))
    for name in ['g','v','k','i','linear','amounts']:
        z=getattr(attarg,name)
        for position in (range(len(z)) if name in ('linear','amounts') else (0,6,7,9,10,len(z)-1)):
            d=z[:]
            d[position]=add(d[position],ONE)
            different=attarg._replace(**{name:d})
            if name=='g' and position>=7:
                # The earlier score check consumes time and head. Only the
                # channel point is forwarded to the signed trace.
                def early_equation(arg):
                    return atn.equations(arg.tree.p,arg.g,arg.v,[ONE]*4)
                assert early_equation(different)!=early_equation(attarg)
                assert atn.weights(bytes(32),origin,different)==atn.weights(bytes(32),origin,attarg)
            else:
                bad(16,different,(name,position))''')
replace('ids,gated,normed,labels','ids,gated,normed,labels,att',4)
replace('    assert len(normed)==48*nr.SIZE', '''    assert len(att)==48*atn.SIZE
    assert len(normed)==48*nr.SIZE''')
replace('            openings.append(tr.verify(*args))','''            args.append(atn.verify(tr.scope(origin,i,reg[i]),s,att[i*atn.SIZE:(i+1)*atn.SIZE]))
            openings.append(tr.verify(*args))''')
replace("    gated=(work/f'gates-{s}.bin').read_bytes()", """    gated=(work/f'gates-{s}.bin').read_bytes()
    att=(work/f'attention-{s}.bin').read_bytes()""")
replace('cases[i0][14],cases[i0][15])','cases[i0][14],cases[i0][15],cases[i0][16])')
ix=a.index('    rejected=0\n    scope=tr.scope(cases[0]',a.index("gate packets including"))
end=a.index('    bad=sum(tests',ix)
b=a[ix:end].replace('normed','att').replace('nr.','atn.').replace('norm packets','attention packets')
b=b.replace('at=atn.SIZE-bt.SIZE','at=atn.TREE-bt.SIZE').replace('bt.roots(moved[at:])==bt.roots(d[at:])',
    'bt.roots(moved[at:atn.TREE])==bt.roots(d[at:atn.TREE])')
b=b.replace('at+1024,len(d)-1','at+1024,atn.TREE-1,*[atn.TREE+16*z for z in (0,1,2,*range(3,49,2),49,51,101,103,151,155,346,347,348,357)],len(d)-1')
a=a[:end]+b+a[end:]
replace("'rows',len(labels),","'rows',len(labels),'attention',len(att),")
replace("+len(labels),'trusted", "+len(labels)+len(att),'trusted")
replace("    nraw=(root/'norms.bin').read_bytes()", """    araw=(root/'attention.bin').read_bytes()
    assert len(araw)==24*48*atn.SIZE
    asum=get('attention')
    assert [t['layer'] for t in asum]==list(range(48))
    assert all(t['sites']==24*atn.MASS for t in asum)
    nraw=(root/'norms.bin').read_bytes()""")
replace('        context=pinned,bundles[s],','''        att=b''.join(araw[(24*i+s)*atn.SIZE:(24*i+s+1)*atn.SIZE] for i in layers)
        context=pinned,bundles[s],''')
ix=a.index("            (out/f'norms-{s}.bin').write_bytes(normed)")
end=a.index("            (out/f'rows-{s}.bin').write_bytes(labels)",ix)
b=a[ix:end].replace('normed','att').replace('nr.','atn.').replace('norms-','attention-').replace('norm-counts-','att-counts-')
b=b.replace('end0=(l+1)*atn.SIZE','end0=l*atn.SIZE+atn.TREE')
a=a[:end]+b+a[end:]
replace("    print('matched',24*48*2048", """    print('matched',24*48*1024*40,'attention rows, 2304 attention table products, two direct CPU histogram pairs')
    print('matched',24*48*2048""")
compile(a,'reader','exec')
(out/'read.py').write_text(a)
