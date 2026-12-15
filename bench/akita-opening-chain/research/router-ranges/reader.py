"""Build a standalone route reader using public verifier code and the pinned sigmoid table."""
from pathlib import Path
import sys,subprocess,package
here=Path(__file__).resolve().parent
out=Path(sys.argv[1])
subprocess.run([sys.executable,'-B',str(here.parent/'last-decision/reader.py'),str(out)],check=True)
(out/'queries.py').write_bytes(package.queries((out/'queries.py').read_bytes()))
(out/'router.py').write_bytes((here/'router.py').read_bytes())
a=(out/'read.py').read_text()
def replace(old,new):
    global a
    assert a.count(old)==1,old
    a=a.replace(old,new)
replace('decision as hd','decision as hd, router as u0')
replace('v+150*16+path','v+155*16+path')
replace('v+16*149,end-1','v+16*149,v+16*150,v+16*151,v+16*152,v+16*153,v+16*154,end-1')
replace('    cases={}',"""    routes=(work/f'routes-{s}.bin').read_bytes()
    u0.load(s,routes)
    cases={}""")
replace('    # Both direct and routed terms, including the final decision.', '''    rneg=0
    for raw in (routes[:-1],routes+b'x',struct.pack('<h',-16377)+routes[2:],
            struct.pack('<h',16384)+routes[2:],flip(routes,0),flip(routes,2048),flip(routes,len(routes)-2)):
        try:u0.load(s,raw)
        except AssertionError:rneg+=1
        else:rneg+=reject(tables)
    u0.load(s,routes)
    print('rejected',rneg,'router score and framing changes')''')
replace("'score',len(score),'total',cost+len(side)+len(tables)+len(score)","'score',len(score),'routes',len(routes),'total',cost+len(side)+len(tables)+len(score)+len(routes)")
replace("'counts-0-0.bin','counts-1-23.bin'","'counts-0-0.bin'")
replace('        assert tr0[k:k+32]==tr1[k:k+32]','        assert (tr0[k:k+32]!=tr1[k:k+32])==(i//24%2==1)')
replace("    print('matched all 1152 count digests, new local transcripts',24*len(layers))", """    print('matched 576 dense count digests, 576 changed routed counts')
    sr=(root/'routes.bin').read_bytes()
    assert len(sr)==24*24*2048
    counts=[l.split('route checked ')[-1].split() for l in (root/'driver.log').read_text().splitlines() if ' route checked ' in l]
    assert len(counts)==24
    for k,(l0,n0,b0,lo,hi) in enumerate(counts):
        assert (int(l0),int(n0),int(b0))==(2*k+1,24576,24576*5120)
        block=struct.unpack_from('<24576h',sr,k*49152)
        assert min(block)==int(lo) and max(block)==int(hi)
    print('matched',len(sr)//2,'route scores and',len(sr)//2*5120,'scaled input entries during capture')""")
replace("        choice=t['tokens'][s],scores[s]","""        routes=b''.join(sr[(24*i+s)*2048:(24*i+s+1)*2048] for i in range(24))
        u0.load(s,routes)
        choice=t['tokens'][s],scores[s]""")
replace("            assert tuple(low.table(struct.unpack('<131072I',p0),poles))==bt.roots(tapes[l])", """            assert sum(struct.unpack('<131072I',p0))==low.mass(l)
            assert tuple(low.table(struct.unpack('<131072I',p0),poles))==bt.roots(tapes[l])
            (out/f'routes-{s}.bin').write_bytes(routes)""")
replace("==59265515520","==59265515520+24*24*11*(1<<20)")
compile(a,'reader','exec')
(out/'read.py').write_text(a)
