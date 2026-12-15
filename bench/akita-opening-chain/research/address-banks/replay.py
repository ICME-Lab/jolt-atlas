"""I0269. Reevaluate the unchanged terminal polynomial of the I0264 recipient."""
import sys,inspect,hashlib,csv,functools
from pathlib import Path
cpu,source,report=map(Path,sys.argv[1:4])
sys.path.insert(0,str(cpu))
import queries as q, read as reader
from queries import H,ZERO,ONE,add,mul,dot,sub,little,interp,j,r
if not __debug__:raise RuntimeError('assertions required')
# Keep the five additional router projections and seven bit projections as
# distinct inputs here. This is an arithmetic control after projection.
first=set(range(98))|set(range(106,122))|set(range(124,129))|set(range(158,174))|set(range(282,294))
second=set(range(294))-first
indices=[sorted(b) for b in (first,second)]
assert len(first)==len(second)==147
def halves(w):return [[w[i] for i in b] for b in indices]
def splice(a,b):
    z=[ZERO]*294
    for ix,row in zip(indices,(a,b)):
        for i,x in zip(ix,row,strict=True):z[i]=x
    return z
def mix(a,b,x):
    return [add(u,mul(x,sub(v,u))) for u,v in zip(a,b,strict=True)]
def evolve(st,batch):
    h=[j.digest(i,w) for i,w in enumerate(batch)]
    root=j.bind(st,h)
    for i,line in enumerate(batch):
        assert j.absorb(st,i,line,j.path(h,i))==root
    return root,r.draw(root)
# Reuse the exact CPU expression, including all independent trace components.
data={l:[] for l in (0,1,47)}
def capture(l,s,st,u,t,v,vals,f):
    if l not in data:return
    assert len(data[l])==s and f(vals)==v
    data[l].append((st,u,t,v,vals,f))
text=inspect.getsource(q.verify)
start=text.index('    local=terminal(')
end=text.index('    assert v==add(local',start)
body=text[start:end]+'    return add(local,bt.terminal(tc,rnd,u,t,ctrl,vals[129:133]))'
assert text.count('    st=planeAbsorb(')==1
insert='    def formula(vals):\n'+'\n'.join('    '+ln for ln in body.splitlines())
text=text.replace('    st=planeAbsorb(',insert+'\n    capture(l,s,st,u,t,v,vals,formula)\n    st=planeAbsorb(')
local=dict(vars(q),capture=capture)
turn=functools.lru_cache(maxsize=128)(q.turn)
local['turn']=lambda p,b,t:turn(tuple(p),tuple(b),tuple(t))
# turn reads scalars only. Cache only the public trigonometric factor.
local['terminal']=type(q.terminal)(q.terminal.__code__,local)
exec(text,local)
q.verify=local['verify']
def trial(l,fix):
    records=data[l]
    assert len(records)==24 and all(x[:3]==records[0][:3] for x in records)
    target=[v for _,u,t,v,w,f in records]
    source0=[w for _,u,t,v,w,f in records]
    state=H(b'I0269/replay'+bytes([l,fix])+records[0][0]+little(target)+H(little(x for w in source0 for x in w)))
    lines=[z[282:289] for z in source0]
    if fix:state,_=evolve(state,lines)
    coeff=r.elements(state+b'bits',7)
    def F(s,w):
        f=records[s][-1]
        if not fix:return f(w)
        z=w[:]
        z[282:289]=lines[s]
        return add(f(z),dot(coeff,[sub(x,y) for x,y in zip(w[282:289],lines[s])]))
    d=9 if (l%2 and not fix) else 2
    rounds=0
    msg=[[] for _ in records]
    blocks=[source0[i:i+8] for i in range(0,24,8)]
    for i in range(3):
        batch=[]
        for s,v in enumerate(target):
            block=blocks[s//8]
            k=(s%8)>>i
            line=[F(s,mix(block[k&~1],block[k|1],(j0,0))) for j0 in range(d+1)]
            assert line[k&1]==v
            msg[s]=line
            batch.append(line[:k&1]+line[(k&1)+1:])
        state,x=evolve(state,batch)
        blocks=[[mix(b0,b1,x) for b0,b1 in zip(block[::2],block[1::2],strict=True)] for block in blocks]
        target=[interp(row,x) for row in msg]
        for s,v in enumerate(target):assert F(s,blocks[s//8][s%8>>(i+1)])==v
        rounds+=len(batch[0])
    blank=[ZERO]*147
    at0=[F(s,blank*2) for s in range(24)]
    def final(s,z,x):
        a,b=F(s,splice(z,blank)),sub(F(s,splice(blank,z)),at0[s])
        return add(mul(sub(ONE,x),a),mul(x,b))
    banks=[halves(row[0]) for row in blocks]
    batch=[]
    for s,v in enumerate(target):
        a,b=banks[s//8]
        line=[final(s,mix(a,b,(i,0)),(i,0)) for i in range(d+2)]
        assert add(*line[:2])==v
        batch.append(line[:1]+line[2:])
    state,x=evolve(state,batch)
    vals=[mix(a,b,x) for a,b in banks]
    rounds+=len(batch[0])
    for s,(v,wire) in enumerate(zip(target,batch,strict=True)):
        line=[wire[0],sub(v,wire[0])]+wire[1:]
        value=interp(line,x)
        assert value==final(s,vals[s//8],x)
        assert value!=final(s,vals[(s//8+1)%3],x)
        line[-1]=add(line[-1],ONE)
        assert value!=interp(line,x)
    assert rounds==4*d+1
    return [l,int(fix),d,24,7 if fix else 0,rounds,441,48,state.hex(),H(little(x for w in vals for x in w)).hex()]
if __name__=='__main__':
    pin,pool,schedule,tmp,pinned,req=sys.argv[4:]
    reader.audit(source,bytes.fromhex(pin),list(range(48)),Path(pool),Path(schedule),Path(tmp),bytes.fromhex(pinned),Path(req))
    with report.open('w') as out:
        log=csv.writer(out,lineterminator='\n')
        log.writerow('layer fix_bits degree slots revealed address_words projected_outputs negative_checks state projected_hash'.split())
        for l in data:
            for fix in range(1+l%2):
                row=trial(l,bool(fix))
                log.writerow(row)
                print('address',*row[:8],flush=True)
                out.flush()
