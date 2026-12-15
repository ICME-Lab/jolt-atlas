"""Build the independent I0259 client with an explicit embedding pin and request."""
from pathlib import Path
import sys,subprocess,package
here=Path(__file__).resolve().parent
out=Path(sys.argv[1])
subprocess.run([sys.executable,'-B',str(here.parent/'router-ranges/reader.py'),str(out)],check=True)
for mod,fn in [('queries.py',package.queries),('router.py',package.router)]:
    (out/mod).write_bytes(fn((out/mod).read_bytes()))
(out/'state.py').write_bytes((here/'state.py').read_bytes())
a=(out/'read.py').read_text()
def replace(old,new):
    global a
    assert a.count(old)==1,old
    a=a.replace(old,new)
replace('router as u0','router as u0, state as sw')
replace('tc,head=args','tc,head,pair=args')
replace('v+155*16+path','v+170*16+path')
replace('v+16*154,end-1','v+16*154,v+16*157,v+16*158,v+16*164,v+16*165,v+16*166,v+16*167,v+16*168,v+16*169,end-1')
replace('    if head is not None:', '''    for j0 in range(2):
        z=pair[j0]
        for change in [z._replace(value=add(z.value,ONE)),z._replace(digest=flip(z.digest,0))]:
            p0=list(pair)
            p0[j0]=change
            bad(13,p0)
    if head is not None:''')
replace('tables,choice,cases=None):','tables,choice,context,cases=None):')
replace('    openings=[]','''    pinned,emb,values,finalrow,ids=context
    assert len(values)==48
    edges=[sw.edge(sw.boundary(origin,reg,pinned,l),values[l]) for l in range(48)]
    edges.append(sw.last(origin,reg,s,finalrow))
    openings=[sw.verify(emb,pinned,edges[0],s,ids)]''')
replace('            cap=hd.bind(cap,choice)','            cap=hd.bind(sw.bind(cap,finalrow),choice)')
replace('            args[-1]=hd.Head(choice,spec,head,q,vals[0])','''            sw.head(finalrow,q,vals[0])
            args[-1]=hd.Head(choice,spec,head,q,vals[0])''')
replace('            openings.append(tr.verify(*args))','''            i=args[1]
            args.append((edges[i],edges[i+1]))
            openings.append(tr.verify(*args))''')
replace('def client(exe,pool,schedule,params,reg,pin,s,work,layers,winner):', '''def client(exe,pool,schedule,params,reg,pin,s,work,layers,winner,pinned,request):
    digests=bytes.fromhex((schedule/'requests.sha256').read_text())
    tokens=request.read_bytes()
    ids=sw.request(s,tokens,digests)
    emb=(work/f'emb-{s}.bin').read_bytes()
    finalrow=(work/f'last-{s}.bin').read_bytes()
    edges=(work/f'edge-{s}.bin').read_bytes()
    context=pinned,emb,read(edges),finalrow,ids''')
replace('tables,choice,cases)','tables,choice,context,cases)')
replace('extras,t,h)','extras,t,h,context)')
replace("    print('rejected',rneg,'router score and framing changes')", """    print('rejected',rneg,'router score and framing changes')
    rejected=0
    def refuse(fn,*args):
        nonlocal rejected
        try:fn(*args)
        except (AssertionError,struct.error):
            rejected+=1
            return
        raise AssertionError('unexpected acceptance')
    for raw0 in [flip(tokens,0),tokens[:-4],tokens+b'x'*4]:refuse(sw.request,s,raw0,digests)
    first=cases[0][13][0]
    def embfail(buf=emb,pin0=pinned,edge=first,ix=ids):
        nonlocal rejected
        try:x=sw.verify(buf,pin0,edge,s,ix)
        except AssertionError:
            rejected+=1
            return
        import subprocess
        proc=subprocess.run([str(pool.resolve()),'check'],input=b'O'+x+b'Q',cwd=schedule,capture_output=True)
        assert proc.returncode==1 and b'Error:' in proc.stderr
        rejected+=1
    off=260+19*j.path_bytes(s)+18*32
    for i0 in [0,4,259,260,260+j.path_bytes(s),off-1,off,off+159*16,off+160*16,off+237*16-1,len(emb)-1]:
        embfail(flip(emb,i0))
    embfail(emb[:-1])
    embfail(emb+b'x')
    embfail(pin0=flip(pinned,0))
    embfail(edge=first._replace(value=add(first.value,ONE)))
    k=next(i for i,t in enumerate(ids) if ids.count(t)>1)
    embfail(ix=ids[:k]+((ids[k]+1)%sw.V,)+ids[k+1:])
    # A common false scalar has to pass both independent layer reductions.
    def local(i0,pair):
        return tr.verify(*cases[i0][:13],pair)
    shared=cases[1][13][0]
    assert shared==cases[0][13][1]
    lie=shared._replace(value=add(shared.value,ONE))
    refuse(local,0,(cases[0][13][0],lie))
    refuse(local,1,(lie,cases[1][13][1]))
    for x,y in ((0,1),(1,3),(3,47)):
        args=cases[x][:]
        args[3]=args[3][:4]+cases[y][3][4:260]+args[3][260:]
        refuse(tr.verify,*args)
    # Find a nearby integer with exactly the same normalized vector.
    normal=sw.final(finalrow)
    for idx in range(0,40960,8):
        changed=flip(finalrow,idx)
        if sw.final(changed)==normal:break
    else:raise AssertionError('no equal normalized row')
    assert finalrow!=changed
    arg=cases[47]
    sw.head(changed,arg[12].query,arg[12].value)
    new=sw.last(arg[0],{47:extras[47][4:260]},s,changed)
    refuse(local,47,(arg[13][0],new))
    refuse(parse,pin,s,packet,side,layers,extras,tables,choice,(pinned,emb,read(edges),changed,ids))
    refuse(sw.final,finalrow[:-1])
    refuse(sw.head,finalrow,arg[12].query,add(arg[12].value,ONE))
    print('rejected',rejected,'token, embedding, shared scalar, registration or last-row changes, same normalized row at',idx//8)""")
replace('assert len(openings)==48','assert len(openings)==49')
replace("'routes',len(routes),'total',cost+len(side)+len(tables)+len(score)+len(routes)",
    """'routes',len(routes),'edges',len(edges),'last',len(finalrow),'embedding',len(emb),
          'total',cost+len(side)+len(tables)+len(score)+len(routes)+len(edges)+len(finalrow)+len(emb)""")
replace('def audit(root,pin,layers,pool,schedule,out):','def audit(root,pin,layers,pool,schedule,out,pinned,requests):')
replace('    for s,(packet,side) in enumerate(e.build(root)):', """    emeta=get('embedding')
    assert emeta['digest']==sw.EMB.hex() and emeta['pin']==pinned.hex()
    emb=(root/'embedding.bin').read_bytes()
    assert sw.pin(emb[:256])==pinned and emeta['archive']==len(emb)
    bundles=sw.split(emb)
    edges=(root/'edges.bin').read_bytes()
    last=(root/'final.bin').read_bytes()
    req=requests.read_bytes()
    digests=bytes.fromhex((schedule/'requests.sha256').read_text())
    assert len(last)==40960*24 and len(edges)==48*24*16 and len(req)==4096*24
    for s,(packet,side) in enumerate(e.build(root)):""")
replace('        (stmt,sig),late,opens=parse(pin,s,packet,side,layers,extras,tables,choice)', """        row=last[40960*s:40960*(s+1)]
        tokens=req[4096*s:4096*(s+1)]
        ids=sw.request(s,tokens,digests)
        chain=b''.join(edges[(24*i+s)*16:(24*i+s+1)*16] for i in layers)
        context=pinned,bundles[s],read(chain),row,ids
        (stmt,sig),late,opens=parse(pin,s,packet,side,layers,extras,tables,choice,context)
        assert opens[0][256:288].hex()==emeta['session']
        if s in (0,23):
            (out/f'edge-{s}.bin').write_bytes(chain)
            (out/f'last-{s}.bin').write_bytes(row)
            (out/f'emb-{s}.bin').write_bytes(bundles[s])
            (out/f'request-{s}.bin').write_bytes(tokens)""")
replace('zip(stats,opens,strict=True)','zip(stats,opens[1:],strict=True)')
replace('shared trace statements','shared trace and embedding statements')
replace("    print('matched 2304", """    print('matched 24 token lookups, 1128 adjacent links, 24 last rows with exact integer norms and projected head inputs')
    print('matched 2304""")
replace('    if cmd==\'audit\':','''    pin2,request=arg[-2:]
    arg=arg[:-2]
    if cmd=='audit':''')
replace('Path(schedule),Path(out))','Path(schedule),Path(out),bytes.fromhex(pin2),Path(request))')
replace('layers,int(winner))','layers,int(winner),bytes.fromhex(pin2),Path(request))')
compile(a,'reader','exec')
(out/'read.py').write_text(a)
