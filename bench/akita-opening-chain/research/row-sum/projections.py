"""I0247. Produce one column input during the first replay."""
import torch
import dense as d
import joint as j
from joint import r
from check import L,C,N

class Inputs:
    def __init__(self,p,plan):
        self.time=d.gpu_e(r.eq(j.oldtime)+[r.ONE])
        self.v=d.alloc(L*C*N).zero_()
        self.slot={l:i for i,l in enumerate(l for l,q in enumerate(p.layers) if q.rp)}
        assert len(self.slot)==36
        self.x=torch.empty((36,24,1024,5120),dtype=torch.int16,device='cuda')
        self.seen=set()
        self.now={}
        self.late=[]
        for (name,l),(tags,addr) in plan.items():
            if name in ('Wq','Wk'):
                if l in self.slot:continue
                tags=[j.scale(t,4096) for t in tags]
            base=None if addr is None else torch.tensor(addr,dtype=torch.int32,device='cuda')
            self.now[name,l]=d.gpu_e(tags),base
        for l in self.slot:
            (a,s),(b,t)=plan['Wq',l],plan['Wk',l]
            assert len(s)==5 and len(t)==1 and len(a)==6 and len(b)==2
            self.late.append((torch.tensor(s+t,dtype=torch.int32,device='cuda'),d.gpu_e(a[:-1]+b[:-1])))

    def tap(self,model,x,z,name,l,e):
        assert x.dtype==torch.int64 and x.stride(1)==1 and len(x)==len(z)
        if model.start==0 and l in (0,1,45,47,None) and (l,name) not in model.direct:
            w=model.weights.matrix(name,l,e)
            for k in (0,z.shape[1]-1):assert int((x[0]*w[k]).sum())==int(z[0,k])
            model.direct.add((l,name))
        if name in ('Wq','Wk') and l in self.slot:
            assert x.shape==(1024,5120) and model.batch==1
            if name=='Wq':
                assert (l,model.start) not in self.seen
                self.seen.add((l,model.start))
                self.x[self.slot[l],model.start].copy_(x)
            else:
                q=model.attention['Wq'][0]
                assert x.data_ptr()==q.data_ptr() and x.stride()==q.stride()
            return
        if name=='Wur':return
        tags,base=self.now[name,l]
        k=x.shape[1]
        route=None
        index=-1
        if e is not None:
            route,count=model.index[e]
            assert count==len(x) and name in ('Wgr','Wdr')
            index=(15*N if name=='Wdr' else 0)+((l//2)*128+e)*k
        else:assert len(x)==model.batch*(1 if name=='Wh' else 1024)
        # Launch only the input coordinates of capture. Every width is a multiple of 256.
        assert k%256==0 and k>0 and 0<x.stride(0)<1<<31
        d.launch('capture',k//256,model.batch,x.as_strided((1,),(1,)),None,k,z.shape[1],x.stride(0),
                 model.start,int(name=='Wh'),route,self.time,None,tags,base,index,self.v,None)

    def finish(self,alpha,time):
        assert len(self.seen)==36*24
        # The routed 39 vectors keep their layer tags. Their model combination takes alpha.
        d.launch('scaleDirect',13*N//256,L,self.v,alpha)
        w=d.gpu_e(time)
        for x,(base,tags) in zip(self.x,self.late,strict=True):
            d.launch('lateInput',5120//256,L,x,w,base,tags,self.v)
        torch.cuda.synchronize()
        return self.v,dict(retained_B=self.x.nbytes,projected_B=self.v.nbytes,rows=len(self.seen))
