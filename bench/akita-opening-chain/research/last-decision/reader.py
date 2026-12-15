"""Adapt the binary count checker. No peer input to the client."""
from pathlib import Path
import subprocess,sys,package
here=Path(__file__).resolve().parent
out=Path(sys.argv[1])
subprocess.run([sys.executable,'-B',str(here.parent/'binary-trace/reader.py'),str(out)],check=True)
(out/'queries.py').write_bytes(package.queries((out/'queries.py').read_bytes()))
(out/'decision.py').write_bytes((here/'decision.py').read_bytes())
a=(out/'read.py').read_text()
def replace(old,new):
    global a
    assert a.count(old)==1,old
    a=a.replace(old,new)
replace('import queries as tr,binary as bt','import queries as tr,binary as bt,decision as hd')
replace('c,first,q,vals,tc=args','c,first,q,vals,tc,head=args')
replace('end=v+140*16+path','end=v+150*16+path')
replace('v+16*133,v+16*139','v+16*133,v+16*139,v+16*142,v+16*143,v+16*149')
replace('    return count','''    if head is not None:
        bad(12,head._replace(value=add(head.value,ONE)))
        bad(12,head._replace(claim=add(head.claim,ONE)))
        for name,x in [('query',head.query),('spec',head.spec)]:
            for j0 in (0,len(x)-1):
                z0=x[:]
                z0[j0]=add(z0[j0],ONE)
                bad(12,head._replace(**{name:z0}))
    return count''')
replace('layers,extras,tables,cases=None','layers,extras,tables,choice,cases=None')
replace('            spec=m.headpoint(cap)','''            cap=hd.bind(cap,choice)
            spec=m.headpoint(cap)''')
replace('''        if l in extras:
            args=origin,l,s,extras[l],cap,lowpoint,pole,c,old[:7],q,vals,tc
            openings.append(tr.verify(*args))
            if cases is not None:cases[l]=args''','''        if l<48:
            args=[origin,l,s,extras[l],cap,lowpoint,pole,c,old[:7],q,vals,tc,None]
        else:
            assert args[1]==47
            args[4]=cap
            args[-1]=hd.Head(choice,spec,head,q,vals[0])
        if l!=47:
            openings.append(tr.verify(*args))
            if cases is not None:cases[args[1]]=args''')
replace('pin,s,work,layers):','pin,s,work,layers,winner):')
replace('    cases={}','''    score=(work/f'score-{s}.bin').read_bytes()
    v,=struct.unpack('<q',score)
    choice=(winner,v)
    cases={}''')
replace('side,layers,extras,tables,cases)','side,layers,extras,tables,choice,cases)')
replace('    def reject(t):','    def reject(t,h=choice):')
replace('side,layers,extras,t)\n','side,layers,extras,t,h)\n')
replace('    # Both direct and routed terms, including the non-rotated alternative.', '''    headneg=0
    for w0,v0 in [((winner+1)%hd.V,v),(hd.V,v),(-1,v),(winner,v+1),(winner,-hd.CAP-1)]:
        headneg+=reject(tables,(w0,v0))
    # Both direct and routed terms, including the final decision.''')
replace('for i in (0,1,3))','for i in (0,1,3,47))')
replace("    remaining=16*(2+sum(1+nf(i) for i in range(48) if i not in layers))","    assert len(openings)==48 and len(score)==8")
replace("    print('slot',s,'rejected',neg", "    print('slot',s,'id',winner,'score',v,'rejected',headneg,'decision changes',neg")
replace("'total',cost+len(side)+len(tables),'trusted',remaining","'score',len(score),'total',cost+len(side)+len(tables)+len(score),'trusted projections',0")
replace("    assert len(t['tokens'])==24","""    assert len(t['tokens'])==24
    scores=struct.unpack('<24q',(root/'scores.bin').read_bytes())""")
replace('        (stmt,sig),late,opens=parse(pin,s,packet,side,layers,extras,tables)','''        choice=t['tokens'][s],scores[s]
        (stmt,sig),late,opens=parse(pin,s,packet,side,layers,extras,tables,choice)''')
replace("            (out/f'tables-{s}.bin').write_bytes(tables)","""            (out/f'tables-{s}.bin').write_bytes(tables)
            (out/f'score-{s}.bin').write_bytes(struct.pack('<q',scores[s]))""")
replace("    print('all trace openings verified, projected local claims',24*sum(1+nf(i) for i in layers))",
        "    print('all trace openings verified, projected local claims including the head',24*(2+sum(1+nf(i) for i in layers)))")
replace('pin,s,work=arg','pin,s,work,winner=arg')
replace('int(s),Path(work),\n            layers)','int(s),Path(work),\n            layers,int(winner))')
compile(a,'reader','exec')
(out/'read.py').write_text(a)
