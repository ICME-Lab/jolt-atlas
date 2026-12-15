"""I0252. All occurrences, local rows and one common physical model pass."""
import time
import torch,numpy as np
import dense as d
import fixed,trace,sweep,worker,low,joint as j,merge as m
from integer_model import IntegerModel
from low import ONE,ZERO,P,eq,mul,add,sub,scale,dot,little
L=24
N=1<<20
clock=time.perf_counter
sync=worker.sync
def ints(a):return torch.as_tensor(a,dtype=torch.int32,device='cuda')
def gpu(a):return d.gpu_e([z for x in a for z in x])
# Raw storage has ordinary and routed halves adjacent in each 16-piece FFN output.
where=dict(Q=0,K=5,V=6,O=7,G=12,U=28,GR=20,UR=36,D=44,R=49)
inputs=dict(Wq=0,Wo=1,Wg=2,Wgr=3,Wd=4,Wdr=5)
reads=dict(Wq=0,Wk=0,Wv=0,Wo=1,Wg=2,Wu=2,Wr=2,Wd=4)
def semantic(l):
    return [where[name]+piece if height else -1 for name,piece,height,k,e in low.roles[l]]
def shape(p,l):
    v=[]
    for c,(name,piece,h,k,e) in zip(semantic(l),low.roles[l],strict=True):
        mode=(1 if p.layers[l].rp else 2) if 0<=c<6 else 0
        if h:
            n=next(n for n,t in worker.tags.items() if t==name)
            assert k==getattr(p.layers[l],sweep.shifts[n]) and e==(28 if mode else 17)-k
        v.append([c,h,k,e,mode])
    assert sorted(c for c,h,k,e,m in v if h)==list(range(49+l%2))
    return v
def layout(store):
    direct={}
    index=np.full(52*1024,-1,dtype='<i4')
    def mark(at,n,group):
        assert 0<=at<at+n<=len(index) and (index[at:at+n]==-1).all()
        index[at:at+n]=group
    for key,(name,l,_) in store.order.items():
        if name=='Emb':continue
        ne,y,k=store.shape[key]
        assert k%1024==0
        jumps=store.starts[key]
        if ne!=1:
            assert l%2==1 and ne==128
            shift=(120 if name=='Wur' else 240 if name=='Wdr' else 0)*N
            stride=24 if name=='Wdr' else 15
            assert all(j*1024==shift+N*stride*i+128*(l//2)*k for i,j in enumerate(jumps))
            if name!='Wur':
                route=name=='Wdr'
                mark((15*1024 if route else 0)+(l//2)*128*(k//1024),128*(k//1024),l*8+(7 if route else 1))
            continue
        layer=48 if name=='Wh' else l
        at=[j-360*1024+39*1024 for j in jumps]
        assert min(at)>=39*1024
        for i,a in enumerate(at):mark(a,k//1024,8*layer+(2+i if name=='Wd' else 0))
        direct[name,layer]=[v*1024 for v in at]
    assert (index<0).sum()==682
    return direct,index

class Capture(sweep.First):
    def __init__(self,store):
        IntegerModel.__init__(self,store.p,store,'cuda')
        c,s=j.trig()
        assert self.tables.cos.flatten().tolist()==c and self.tables.sin.flatten().tolist()==s
        self.attention=self.pending=None
        self.routes=[]
        self.visits=self.output_count=self.sites=0
        self.times=[]
        self.measured=[]
        self.direct=set()
        direct,index=layout(store)
        self.plan={key:ints(v) for key,v in direct.items()}
        self.which=ints(index)
        self.v=d.alloc(L*52*N).zero_()
        self.raw=torch.empty((L,50*N),dtype=torch.int64,device='cuda')
        self.compact=torch.empty((L,20480*1024),dtype=torch.int16,device='cuda')
        self.wide=torch.empty((L,16384*1024),dtype=torch.int64,device='cuda')
        self.held=d.alloc(49*L*22*1024).reshape(49,L*22*1024,2).zero_()
        self.base=m.start(pin)
        self.caps=[m.begin(self.base,s) for s in range(L)]
        self.layers=[[] for s in range(L)]
    def pack(self,x,z,group,c,e):
        n=len(z) if z is not None else len(x)
        k=x.shape[1] if x is not None else 0
        ny=z.shape[1] if z is not None else 0
        assert n>0 and (z is None or z.is_contiguous())
        assert x is None or (x.dtype==torch.int64 and x.stride(1)==1)
        pitch=x.stride(0) if x is not None else 0
        a=x.as_strided((1,),(1,)) if x is not None else None
        idx=None
        if e is None:assert n==self.batch*1024
        else:
            idx,count=self.index[e]
            assert n==count
        d.launch('packZ',(n*max(k,ny)+255)//256,1,a,z,n,k,ny,pitch,self.start,idx,group,c,
            self.compact,self.wide,self.raw)
        self.sites+=n*ny

    def tap(self,x,z,name,l,e):
        self.visits+=1
        self.output_count+=z.numel()
        if name=='Wh':
            assert x.is_contiguous() and z.is_contiguous() and z.shape==(24,202048)
            self.head(x,z)
            return
        group=inputs.get(name,-1)
        if group>=0:assert x.shape[1]==(5120 if group<4 else 8192 if l%2 else 16384)
        if name in ('Wd','Wdr'):
            self.pack(x,None,group,-1,e)
            if name=='Wd':
                assert self.pending is None
                self.pending=z
            return
        c=where[worker.tags[name]]
        self.pack(x if group>=0 else None,z,group,c,e)
    def put(self,z,name,l,e):
        assert name=='Wd' and e is None
        self.pack(None,z,-1,44,None)

    def head(self,x,z):
        points=[m.headpoint(a) for a in self.caps]
        tags=gpu([p[10:] for p in points])
        base=self.plan['Wh',48]
        assert len(base)==198
        d.launch('headZ',20,L,x,z,base,tags,self.v,self.held[48])
        rows=d.elems(self.held[48].view(L,22,1024,2)[:,0].contiguous())
        self.heads=[]
        for s,p in enumerate(points):
            a=eq(p[:10])
            h=dot(a,rows[s*1024:(s+1)*1024])
            self.layers[s].append((h,p[:10],[ZERO]*21))
            self.heads.append(h)
    def finish(self):
        assert self.sites==59265515520 and len(self.measured)==48
        del self.raw,self.compact,self.wide
        self.words=None
        torch.cuda.empty_cache()
        start=sync()
        initial=[m.capitem(h,v) for h,v in zip(self.caps,self.heads,strict=True)]
        state=j.group(self.base,initial)
        kappas=m.kappa(state)
        public=[]
        claims=[]
        for blocks in self.layers:
            assert len(blocks)==49
            claims.append(dot(kappas,[x[0] for x in blocks]))
            for k,(v,p,tag) in zip(kappas,blocks,strict=True):
                public.extend([mul(k,a) for a in eq(p)])
                public.extend(tag)
        table=d.gpu_e(public)
        buf=d.alloc(L*49*6*16384)
        d.launch('expandZ',49*64,L,self.held,table,buf)
        del table,self.held,public
        ready=sync()
        state,point,values,messages,last=bus(buf,49*3,16384,14,state,claims,False)
        mixed=sync()
        x,y=eq(point[:10]),eq(point[10:])
        factors=[]
        for blocks in self.layers:
            for k,(v,p,tag) in zip(kappas,blocks,strict=True):
                alpha=mul(k,dot(x,eq(p)))
                g=mul(alpha,dot(y,tag[:16]))
                down=mul(alpha,dot(y[:5],tag[16:]))
                factors.extend([mul(alpha,y[0]),g]+[mul(down,t) for t in y[:5]]+[down])
        d.launch('weightZ',52*N//256,L,self.v,self.which,d.gpu_e(factors))
        m.install(self.base,state,point)
        end=sync()
        d.save('common.json',dict(caps=[h.hex() for h in self.caps],head=self.heads,rounds=messages,point=point,
            anchors=values,expand_s=ready-start,reduce_s=mixed-ready,apply_s=end-mixed,total_s=end-start,**fixed.memory()))
        d.log('common rows and roles',round(end-start,3))
        return values

def bus(a,groups,n,bits,state,claims,local):
    points=[[] for _ in range(L)]
    rounds=[]
    tmp=d.alloc(L*512*3)
    msg=d.alloc(L*3)
    b=d.alloc(L*groups*n)
    for _ in range(bits):
        chunks=min(512,(groups*(n//2)+255)//256)
        d.launch('busMsg',chunks,L,a,groups,n,None,0,tmp)
        d.launch('busMsg',1,L,None,groups,n,tmp,chunks,msg)
        data=d.elems(msg)
        rows=[data[s*3:(s+1)*3] for s in range(L)]
        assert claims==[add(x,y) for x,y,c in rows],('descent',local,_,n)
        rounds.append(rows)
        if local:
            draw=[]
            for s,(x,y,c) in enumerate(rows):
                state[s],t=low.nextcoin(state[s],little([x,c]))
                draw.append(t)
        else:
            state=j.group(state,rows)
            draw=[j.r.draw(state)]*L
        for p,t in zip(points,draw,strict=True):p.append(t)
        claims=[j.r.evaluate(row,t) for row,t in zip(rows,draw,strict=True)]
        length=groups*n
        d.launch('busFold',(length+255)//256,L,a,length,d.gpu_e(draw),b)
        a,b=b,a
        n//=2
    assert n==(1024 if local else 1)
    last=a[:L*groups*n*2]
    ends=d.elems(last)
    for s,v in enumerate(claims):
        u=ZERO
        for k in range(groups):
            j0=(s*groups+k)*2*n
            u=add(u,dot(ends[j0:j0+n],ends[j0+n:j0+2*n]))
        assert v==u
    return state,points if local else points[0],claims,rounds,last

def routing(a):
    assert a.shape==(24,1024)
    return ints(np.stack([np.r_[0,np.bincount(row,minlength=128).cumsum(),row.argsort(kind='stable')] for row in a]))
def project(model,l,time,tags,mode):
    d.launch('rowZ',200,L,model.raw,time,mode,(rows:=d.alloc(L*51200)))
    d.launch('retainZ',4,L,rows,tags,l%2,model.held[l])
    for name,j0 in reads.items():
        if (name,l) not in model.plan:continue
        addr=model.plan[name,l]
        k=8192 if name=='Wd' and l%2 else 16384 if name=='Wd' else 5120
        first=where[worker.tags[name]]
        d.launch('inputZ',k//256,L,model.compact,model.wide,time,mode if name in ('Wq','Wk') else 0,
                 j0,None,l,k,len(addr),addr,tags[first:],model.v)
    if l%2:
        ix=routing(np.vstack(model.routes[-4:]))
        for code,k in [(3,5120),(4,8192)]:
            d.launch('inputZ',128*k//256,L,model.compact,model.wide,time,code,3 if code==3 else 5,ix,l,k,0,None,None,model.v)
def prove(l,model):
    start=sync()
    mode=1 if model.parameters.layers[l].rp else 2
    meta=ints(shape(model.parameters,l))
    co,si=model.tables.cos,model.tables.sin
    points=[]
    shifts=[]
    den=[]
    states=[]
    made=0
    model.words=torch.empty(12<<26,device='cuda',dtype=torch.int32)
    for offset in (0,12):
        a=sync()
        d.launch('makeKeys',1<<18,12,model.raw[offset:],meta,co,si,model.words)
        made+=sync()-a
        pp,z,v,st=worker.prove(l,model,offset)
        points.extend(pp)
        shifts.extend(z)
        den.extend(v)
        states.extend(st)
    model.words=None
    lowdone=sync()
    inv=d.gpu_e([(pow(1<<q[4],-1,P),0) for q in low.roles[l]])
    coeff=[]
    public=[]
    high=[]
    role=[]
    for s,p in enumerate(points):
        wt=eq(p[10:20])
        wr=eq([p[25]]+p[20:25])
        coeff.append(eq(p[:10])+wt+wr+[shifts[s]])
        public.append(eq(p[:7])+wt)
        tag=[ZERO]*50
        for c,w in zip(semantic(l),wr,strict=True):
            if c>=0:tag[c]=w
        role.append(tag)
        upper=eq(p[7:10])
        high.append([mul(q,u) for q in tag for u in upper])
    prepared=sync()
    tmp=d.alloc(L*2048)
    c=d.alloc(L)
    d.launch('correctZ',2048,L,model.raw,meta,co,si,inv,gpu(coeff),None,0,tmp)
    d.launch('correctZ',1,L,None,None,None,None,None,None,tmp,2048,c)
    corr=d.elems(c)
    corrected=clock()
    data=d.alloc(L*4*(1<<17))
    d.launch('localZ',512,L,model.raw,co,si,gpu(public),gpu(high),int(mode==1),data)
    st=[m.prefix(model.base,a,b,c) for a,b,c in zip(states,den,corr,strict=True)]
    claims=[sub(c,b) for c,b in zip(corr,den,strict=True)]
    st,fresh,last,rounds,end=bus(data,2,1<<17,7,st,claims,True)
    reduced=sync()
    with (d.result/'prefix.bin').open('ab') as f:
        for s,v in enumerate(last):
            model.caps[s]=m.nextcap(model.caps[s],st[s],v)
            tag=role[s]
            extra=tag[20:28]+tag[36:44] if l%2 else [ZERO]*16
            model.layers[s].append((v,fresh[s]+points[s][7:10],extra+tag[44:49]))
            f.write(little([corr[s]]+[z for row in rounds for z in (row[s][0],row[s][2])]))
    project(model,l,end,gpu(role),mode)
    finish=sync()
    model.measured.append(dict(layer=l,make_keys_s=made,low_s=lowdone-start,public_s=prepared-lowdone,
        correction_s=corrected-prepared,local_s=reduced-corrected,retain_s=finish-reduced,total_s=finish-start,
        **fixed.memory()))
    d.save('blocks.json',model.measured)
    d.log('reunite',l,round(finish-start,3),round(model.measured[-1]['allocated']/1e9,3))
