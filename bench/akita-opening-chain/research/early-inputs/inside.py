"""Live early queries. Keep each layer's matrices until its two directional projections finish."""
import time
import torch,numpy as np
import early as e,reunite as z,merge as m,dense as d,fixed,joint as j
from early import L,ONE,ZERO,eq,mul,scale,dot,little
from reunite import ints,sync,gpu,N
def slabs():
    index=np.full((52*1024,3),-1,dtype='<i4')
    start=0
    for l in range(49):
        for at,i,t in e.grid(l):
            assert index[at,0]==-1
            index[at]=(l,t,start+i)
        start+=e.width[l]
    assert sum(index[:,0]<0)==682
    return index

def basis(v):
    out=eq(v[:10])+eq(v[10:])
    assert len(out)<=2048
    return out+[ZERO]*(2048-len(out))
def kind(l):
    return [0 if b.kind==0 else (1+(8 if b.name=='Wur' else 0) if b.kind==1 else 17)+i
        for b in e.banks[l] for i in range(b.count())]
def expand(held,weights,b):
    a=d.alloc(L*b*6*16384)
    d.launch('expandA',64*b,L,held,weights,b,a)
    return a

class Capture(z.Capture):
    def __init__(self,store):
        super().__init__(store)
        self.base=e.start(z.pin)
        self.caps=[m.begin(self.base,s) for s in range(L)]
        self.saved=[]
        self.stages=[]
        self.ctrl=ints(slabs())
        assert all(int(e.rotary(l))==int(p.rp) for l,p in enumerate(store.p.layers))
    def head(self,x,output):
        spec=[m.headpoint(a) for a in self.caps]
        tags=[p[10:] for p in spec]
        d.launch('initHeadA',4,L,output,gpu(tags),self.held[48])
        rows=d.elems(self.held[48].view(L,22,1024,2)[:,0].contiguous())
        self.heads=[]
        for s,p in enumerate(spec):
            claim=dot(eq(p[:10]),rows[s*1024:(s+1)*1024])
            self.layers[s].append((claim,p[:10],[ZERO]*21))
            self.heads.append(claim)
        self.reduce(48,x,tags)
    def local(self,l,t,role):
        d.launch('rowZ',200,L,self.raw,t,1 if e.rotary(l) else 2,(v:=d.alloc(L*51200)))
        d.launch('retainZ',4,L,v,gpu(role),l%2,self.held[l])
        self.reduce(l,t,role)
    def reduce(self,l,t,role):
        begin=sync()
        groups=e.nf(l)
        n=1<<e.bits(l)
        banks=e.banks[l]
        current=[self.layers[s][-1] for s in range(L)]
        claims=[v[0] for v in current]
        first=[m.capitem(self.caps[s],claims[s]) for s in range(L)]
        st=j.group(e.stepbase(self.base,l),first)
        weights=gpu([eq(p)+g for v,p,g in current])
        a=expand(self.held[l],weights,1)
        st,p,values,rows,_=z.bus(a,3,1<<14,14,st,claims,False)
        del a
        coeff=[e.attrs(l,current[s][1],role[s],p) for s in range(L)]
        amps=gpu([wire for main,wire in coeff])
        row=d.gpu_e(eq(p[:10]))
        formed=sync()
        data=d.alloc(L*groups*2*n).zero_()
        length=groups*2*n
        # Each column is relative to its own bank. The local expert bits come first in the slab.
        for b in banks:
            w=self.weights.bank[b.name]
            assert w.shape==(b.ne,b.ny,b.k) and w.is_contiguous() and w.dtype==torch.int16
            num=b.k*b.ne
            proj=d.alloc(num*b.count())
            d.launch('projectA',num//256,b.count(),w,b.ne,b.ny,b.k,row,proj)
            d.launch('mixA',num//256,L,proj,amps,num,b.count(),b.begin,e.width[l],length,data[2*b.family*n:])
        del proj
        firstscan=sync()
        if l==48:
            d.launch('rawHeadA',20,L,t,length,data[n:])
        else:
            ix=z.routing(np.vstack(self.routes[-4:])) if e.route(l) else None
            for i,(group,mode,k) in enumerate(e.bases(l)):
                d.launch('localA',(128 if mode>=3 else 1)*k//256,L,
                    self.compact,self.wide,t,mode,group,ix,k,length,data[(2*i+1)*n:])
        projected=sync()
        st,q,ends,cols,last=z.bus(data,groups,n,e.bits(l),st,values,False)
        direct=d.elems(last)
        x=[direct[2*groups*s+1:2*groups*(s+1):2] for s in range(L)]
        del data,last
        reduced=sync()
        query=d.gpu_e(basis(q))
        lines=d.alloc(e.width[l]*1024)
        for b in banks:
            w=self.weights.bank[b.name]
            temp=d.alloc(b.ne*b.ny)
            d.launch('projectB',b.ny,b.ne,w,b.ny,b.k,b.ne,query,temp)
            d.launch('finishB',b.count()*4,1,temp,b.ne,b.ny,lines[b.begin*1024:])
        secondscan=sync()
        # Replace this layer's output by its query against the fixed matrix.
        amounts=[e.amounts(l,coeff[s][0],x[s]) for s in range(L)]
        self.held[l].zero_()
        d.launch('retainB',4,L,lines,gpu(amounts),ints(kind(l)),e.width[l],self.held[l])
        self.saved.append((p,q,amounts,ends))
        with (d.result/'early.bin').open('ab') as file:
            for s in range(L):file.write(self.caps[s]+little([claims[s]]))
            for row0 in rows+cols:
                file.write(little([v for a in row0 for v in a]))
            for s in range(L):
                file.write(little(x[s]))
                self.caps[s]=e.finish(self.caps[s],st,ends[s],x[s])
        finish=sync()
        self.stages.append(dict(layer=l,inputs=groups,bits=e.bits(l),row_s=formed-begin,first_s=firstscan-formed,
            input_s=projected-firstscan,column_s=reduced-projected,second_s=secondscan-reduced,
            replace_s=finish-secondscan,total_s=finish-begin,**fixed.memory()))
        d.save('early.json',self.stages)
        d.log('early read',l,groups,round(finish-begin,3),round(self.stages[-1]['allocated']/1e9,3))

    def finish(self):
        assert self.sites==59265515520 and len(self.saved)==49
        del self.raw,self.compact,self.wide
        torch.cuda.empty_cache()
        start=sync()
        state=j.group(self.base,[m.capitem(a,h) for a,h in zip(self.caps,self.heads,strict=True)])
        k=m.kappa(state)
        public=[]
        for l,(p,q,weights,v) in enumerate(self.saved):
            y=eq(p[10:])
            public.extend([mul(k[l],t) for t in eq(p[:10])]+y+y[:5])
        claims=[dot(k,[a[3][s] for a in self.saved]) for s in range(L)]
        table=d.gpu_e(public*L)
        buf=expand(self.held,table,49)
        del table,self.held,public
        prepared=sync()
        state,point,values,rounds,_=z.bus(buf,49*3,1<<14,14,state,claims,False)
        del buf
        combined=sync()
        rel=gpu([basis(a[1]) for a in self.saved])
        scales=[[] for _ in range(L)]
        for l,(p,q,weights,v) in enumerate(self.saved):
            for s in range(L):scales[s].extend(e.global_factors(l,point,p,k[l],weights[s]))
        self.v=d.alloc(L*52*N)
        d.launch('restoreB',52*N//256,L,self.ctrl,rel,gpu(scales),sum(e.width),self.v)
        m.install(self.base,state,point)
        done=sync()
        d.save('common.json',dict(caps=[h.hex() for h in self.caps],head=self.heads,rounds=rounds,
             point=point,anchors=values,expand_s=prepared-start,reduce_s=combined-prepared,apply_s=done-combined,
             total_s=done-start,**fixed.memory()))
        d.log('late inputs regenerated',round(done-start,3))
        return values
def prove(l,model):
    z.prove(l,model)
    model.weights.bank.clear()
