"""One table tree per slot. Keep both independent comparisons down to the leaves."""
import torch
import binary as bt,dense as d,reunite as z,low
from low import ONE,ZERO,add,sub,mul,little
from reunite import sync,gpu,ints
L=24
def fill(l,model,w):
    meta=ints(z.shape(model.parameters,l))
    h=ints([t[2] for t in low.roles[l]])
    bins=torch.zeros((L,131073),device='cuda',dtype=torch.int32)
    tmp=torch.empty(8<<26,device='cuda',dtype=torch.int32)
    for s in (0,8,16):
        d.launch('makeKeys',1<<18,8,model.raw[s:],meta,model.tables.cos,model.tables.sin,tmp)
        d.launch('histogram',4096,8,tmp,bins[s:],h)
    assert not bins[:,-1].any().item() and (bins.sum(1)==low.mass(l)).all().item()
    d.launch('storeC',512,L,bins,w)
    model.pre=bins
    model.slots=[]
def prove(l,model,w):
    points=model.slots
    assert len(points)==L
    del model.pre,model.slots
    states,top,poles=map(list,zip(*points))
    zz=gpu(poles)
    storage=d.alloc(L<<23)
    roots=d.alloc(64*L)
    for n in range(22,5,-1):
        d.launch('buildC',((1<<n)+255)//256,L,n,w,zz,storage,roots)
    out=d.elems(roots)
    panels=[little(out[64*i:64*i+64]) for i in range(L)]
    assert [bt.roots(p) for p in panels]==top
    states,old,claims=map(list,zip(*(bt.join(s,b) for s,b in zip(states,panels))))
    tapes=list(map(bytearray,panels))
    def post(s,pair):
        raw=little(pair)
        tapes[s].extend(raw)
        states[s],x=low.nextcoin(states[s],raw)
        return x
    weights=d.alloc(L*8192)
    tmp=d.alloc(L*512*3)
    msg=d.alloc(L*3)
    ends=d.alloc(2*L)
    for n in range(6,23):
        assert all(len(p)==n for p in old)
        coords=gpu(old)
        point=[[] for s in range(L)]
        for step in range(n):
            size=1<<(n-step-1)
            chunks=(size+255)//256
            d.launch('suffix',min(chunks,16),L,coords,n,step,1,1,weights)
            d.launch('roundC',min(chunks,512),L,n,step,storage,w,zz,weights,None,0,tmp)
            d.launch('roundC',1,L,n,step,None,None,None,None,tmp,min(chunks,512),msg)
            raw=d.elems(msg)
            xs=[]
            for s in range(L):
                a,b,k=raw[3*s:3*s+3]
                v=old[s][step]
                assert low.line(a,b,v)==claims[s],('table',l,s,n,step)
                x=post(s,(a if v!=ZERO else b,k))
                point[s].append(x)
                xs.append(x)
                claims[s]=low.poly(a,b,k,x)
            d.launch('foldC',chunks,L,n,step,storage,w,zz,d.gpu_e(xs),ends)
        children=d.elems(ends)
        for s in range(L):
            a,b=children[2*s:2*s+2]
            assert mul(a,b)==claims[s],('children',l,s,n)
            x=post(s,(a,b))
            claims[s]=low.line(a,b,x)
            point[s].append(x)
        old=point
    with (d.result/'tables.bin').open('ab') as f:
        for t in tapes:
            assert len(t)==bt.SIZE
            f.write(t)
    return [bt.end(*row) for row in zip(states,old,poles,claims,strict=True)]
