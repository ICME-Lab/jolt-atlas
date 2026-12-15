"""Build the isolated table reader from checked-in sources, without worker executables."""
from pathlib import Path
import sys
import package
here=Path(__file__).resolve().parent
prev=here.parent/'live-trace'
out=Path(sys.argv[1])
out.mkdir(exist_ok=True)
(out/'queries.py').write_bytes(package.queries((prev/'queries.py').read_bytes()))
(out/'binary.py').write_bytes((here/'binary.py').read_bytes())
a=(prev/'verify.py').read_text()
def replace(old,new):
    global a
    assert a.count(old)==1,old
    a=a.replace(old,new)
def block(start,end,new):
    i=a.index(start)
    replace(a[i:a.index(end,i)],new)
replace('import queries as tr','import queries as tr,binary as bt')
replace('c,first,q,vals=args','c,first,q,vals,tc=args')
replace('end=v+136*16+path','end=v+140*16+path')
replace('v+16*129,v+16*135','v+16*129,v+16*130,v+16*131,v+16*132,v+16*133,v+16*139')
replace('    return count','''    bad(11,tc._replace(value=add(tc.value,ONE)))
    bad(11,tc._replace(z=add(tc.z,ONE)))
    bad(11,tc._replace(state=flip(tc.state,0)))
    return count''')
replace('layers,extras,counts=None,cases=None','layers,extras,tables,cases=None')
replace('len(side)==SIDE','len(side)==SIDE-48*64')
replace('side[48*80:]','side[48*16:]')
replace('    if counts is not None:assert len(counts)==48','    assert len(tables)==48*bt.SIZE')
block('            block=side[','            lowpoint=p','''            c=read(side[l*16:l*16+16])[0]
            d=take(16)
            tape=tables[l*bt.SIZE:(l+1)*bt.SIZE]
            _,poles=low.begin(l,s,bytes(32),20)
            packet0=tr.little(bt.roots(tape))+take(low.total(20)-32)
            p,pole,st=low.verify(l,s,bytes(32),d,packet0)
            tc=bt.verify(st,poles,tape)
''')
replace('cap,lowpoint,pole,c,old[:7],q,vals','cap,lowpoint,pole,c,old[:7],q,vals,tc')
replace('pin,s,work,l,hist,layers','pin,s,work,layers')
block('    fs=[None]*48','    # Both direct','''    tables=(work/f'tables-{s}.bin').read_bytes()
    cases={}
    (statement,proof),_,openings=parse(pin,s,packet,side,layers,extras,tables,cases)
    tr.check(pool,schedule,openings)
    def reject(t):
        try:parse(pin,s,packet,side,layers,extras,t)
        except AssertionError:return 1
        raise AssertionError('accepted malformed table')
    neg=sum(reject(flip(tables,k)) for k in [0,511,512,1023,1024,1040,bt.SIZE-32,bt.SIZE-1,bt.SIZE])
    neg+=reject(tables[:-1])+reject(tables+b'x')+reject(tables[512:1024]+tables[:512]+tables[1024:])
    neg+=reject(struct.pack('<Q',low.P)+tables[8:])
    # A balanced root change evades the two aggregate product checks.
    vs=read(tables[:1024])
    vs[0]=tr.scale(vs[0],4)
    vs[1]=tr.scale(vs[1],(low.P+1)//2)
    moved=tr.little(vs)+tables[1024:]
    assert moved!=tables and bt.roots(moved)==bt.roots(tables)
    neg+=reject(moved)
''')
block("    print('slot',s,'public layer","def audit(root",'''    print('slot',s,'rejected',neg,'table changes and',bad,'trace changes')
    print('bytes packet',len(packet),'trace',cost-len(packet),'side',len(side),'tables',len(tables),
          'total',cost+len(side)+len(tables),'trusted',remaining)

''')
replace('    for s,(packet,side) in enumerate(e.build(root)):','''    raw=(root/'tables.bin').read_bytes()
    assert len(raw)==48*24*bt.SIZE
    assert len(stats)==48
    for s,(packet,side) in enumerate(e.build(root)):''')
replace('        (stmt,sig),late,opens=parse(pin,s,packet,side,layers,extras)','''        tapes=[]
        for l in layers:
            k=(24*l+s)*bt.SIZE
            tape=raw[k:k+bt.SIZE]
            # Audit the old boundaries. Both the digest and the roots are omitted on the wire.
            assert tr.little(bt.roots(tape))==side[80*l+32:80*l+64]
            tapes.append(tape)
        tables=b''.join(tapes)
        side=b''.join(side[80*i+64:80*i+80] for i in layers)+side[48*80:]
        (stmt,sig),late,opens=parse(pin,s,packet,side,layers,extras,tables)
        if s in (0,23):
            l=s//23
            p0=(root/f'counts-{l}-{s}.bin').read_bytes()
            assert tr.H(p0)==tr1[(l*24+s)*m.RECORD:(l*24+s)*m.RECORD+32]
            _,poles=low.begin(l,s,bytes(32),20)
            assert tuple(low.table(struct.unpack('<131072I',p0),poles))==bt.roots(tapes[l])
            (out/f'tables-{s}.bin').write_bytes(tables)''')
replace("    print('24 isolated checks", """    print('matched 2304 occurrence and weighted table products, two direct CPU histogram pairs')
    print('24 isolated checks""")
block("    assert profile in", "    if cmd=='audit'", """    assert profile=='all'
    layers=list(range(48))
""")
replace('pin,s,work,l,hist=arg','pin,s,work=arg')
replace('int(l),Path(hist).read_bytes(),layers)','layers)')
compile(a,'reader','exec')
(out/'read.py').write_text(a)
