"""Compute real normalized endpoints, then move the model point before replay."""
from pathlib import Path
import gc,time
import torch
import dense as d
import trace
import joint as j
import fixed
from integer_model import IntegerModel
from joint import r,add,sub,mul
N=1<<17
L=24
clock=time.perf_counter
shifts={'Wq':'kq','Wk':'kk','Wv':'kv','Wo':'ko','Wr':'kr','Wg':'kg','Wu':'ku',
        'Wgr':'kgR','Wur':'kuR','Wd':'kd'}

class First(trace.Trace):
    def __init__(self,store):
        IntegerModel.__init__(self,store.p,store,"cuda")
        self.attention=self.pending=None
        self.direct=set()
        self.visits=self.output_count=self.sites=self.qk=0
        self.routes=[]
        self.v=d.alloc((2*L+2)*N).zero_()
        self.parts=d.alloc(2*L*N).zero_()
        self.last=d.alloc(L*128)
        c,s=j.trig()
        assert self.tables.cos.cpu().reshape(-1).tolist()==c and self.tables.sin.cpu().reshape(-1).tolist()==s
        self.low,self.high,self.times=map(d.gpu_e,[r.eq(j.oldrow[:7]),r.eq(j.oldrow[7:]),r.eq(j.oldtime)])
        self.taps={}
        for (name,l),(tags,_) in trace.plan(store).items():
            if name=='Wdr':continue
            k=0
            mode=3
            lift=0
            if l is not None:
                p=store.p.layers[l]
                k=getattr(p,shifts[name])
                mode=(1 if p.rp else 2) if name in ('Wq','Wk') else 0
                lift=(28 if mode else 17)-k
                assert 0<=lift<17
            inv=(pow(1<<lift,-1,r.P),0)
            self.taps[name,l]=d.gpu_e(tags[:-1]),k,mode,inv

    def tap(self,x,z,name,l,e):
        self.output_count+=z.numel()
        self.visits+=1
        if name=='Wdr':return
        if name=='Wd':
            assert self.pending is None
            self.pending=z
        else:self.put(z,name,l,e)

    def _feed_forward(self,layer,x,checks,note):
        result=super()._feed_forward(layer,x,checks,note)
        # The implementation adds all routed contributions to ad in place.
        assert self.pending is not None
        self.put(self.pending,'Wd',layer,None)
        self.pending=None
        return result

    def put(self,z,name,l,e):
        tags,k,mode,inv=self.taps[name,l]
        assert z.is_contiguous() and z.dtype==torch.int64
        n,ny=z.shape
        assert tags.shape[0]==(ny+1023)//1024
        idx=None
        if e is not None:
            idx,count=self.index[e]
            assert n==count and name in ('Wgr','Wur')
        else:assert n==self.batch*(1 if name=='Wh' else 1024)
        if mode!=3:self.sites+=z.numel()
        if mode in (1,2):self.qk+=z.numel()
        d.launch('collect17',(n+1)//2,1,z,n,ny,k,mode,self.start,idx,self.tables.cos,self.tables.sin,
                 self.times,self.low,self.high,tags,j.pole,inv,self.v,self.parts,self.last)

    def finish(self):
        assert (self.sites,self.qk)==(59265515520,7247757312)
        d.launch('spread17',L*N//256,1,self.v,self.last)
        a=d.elems(self.last)
        h=r.eq(j.oldrow[:7])
        terms=trace.collapse(self.parts,L*2,N)
        return [[terms[s],terms[s+L],r.dot(h,a[s*128:(s+1)*128])] for s in range(L)]

@torch.inference_mode()
def before(store,pin):
    j.begin(pin)
    store.stage='shift'
    saved=trace.Trace
    trace.Trace=First
    a,inputs=trace.capture(store)
    trace.Trace=saved
    for name in ['trace.json','layers.csv']:
        (d.result/name).replace(d.result/('shift-'+name))
    d.save('shift-memory.json',fixed.memory())
    ticks=clock()
    state=j.group(j.origin,inputs)
    claims=[j.initial(row) for row in inputs]
    n=N
    a[2*L*N:].copy_(d.gpu_e(j.coefficients(j.origin)))
    setup=clock()
    other=d.alloc((L+1)*N)
    temporary,result=d.alloc(L*3*256),d.alloc(L*3)
    point=[]
    messages=[]
    for _ in range(17):
        threads=min(256,(n+511)//512)
        d.launch('messages17',threads,L,a,n,n//2,None,temporary)
        d.launch('messages17',1,L,a,0,threads,temporary,result)
        raw=d.elems(result)
        full=[raw[3*i:3*i+3] for i in range(L)]
        assert [add(v[0],v[1]) for v in full]==claims
        rows=[[a0,a2] for a0,_,a2 in full]
        state=j.group(state,rows)
        x=r.draw(state)
        point.append(x)
        messages.append(rows)
        claims=[r.evaluate(m,x) for m in full]
        n//=2
        a,other=d.step(a,other,2*(L+1)*n,x)
    terminal=d.elems(a[:2*L+2])
    u,v=terminal[-2:]
    assert claims==[add(mul(u,terminal[i]),mul(v,terminal[i+L])) for i in range(L)]
    reduction=clock()
    trace.timepoint=j.install(state,point,u,v)
    d.save('prefix.json',dict(inputs=inputs,rounds=messages))
    d.save('transition.json',dict(multiplier=[u,v],point=point,claims=claims,
           sites=59265515520,rotated_or_scaled=7247757312,planes_B=2*L*N*16,
           public_s=setup-ticks,rounds_s=reduction-setup,elapsed_s=clock()-ticks,**fixed.memory()))
    d.log("all low terminals passed",len(point),len(claims),round(clock()-ticks,3))
    return claims
