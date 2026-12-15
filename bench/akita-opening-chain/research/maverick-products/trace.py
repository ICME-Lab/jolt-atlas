"""Project each actual unshifted model product of the first 24 public requests."""
import csv,hashlib,struct,time
from pathlib import Path
import torch
import numpy as np
import dense as d
from boundary import r,rowpoint,REQUESTS
from integer_model import IntegerModel,block_weights as bw
from integer_model.model import _RangeChecks,_record_nothing,first_argmax
from check import L,C,N
clock=time.perf_counter

def plan(store):
    lay=r.eq(r.elements(r.domain(0)+b"layer",6))
    route=r.tags(0)
    tables={}
    for key,(name,l,_) in store.order.items():
        if name=="Emb":continue
        ne,y,x=store.shape[key]
        n=(y+1023)//1024
        layer=lay[l] if l is not None else r.ONE
        if name=="Wgr":a=route[:8]
        elif name=="Wur":a=route[8:16]
        elif name in ("Wd","Wdr"):a=route[16:]
        else:a=r.elements(r.domain(0)+b"dest/"+name.encode(),n)
        assert len(a)==n
        tags=[r.mul(layer,t) for t in a]+[layer]
        address=None
        if ne==1:
            address=[39*N+(s-360*1024)*1024 for s in store.starts[key]]
            assert len(address)==n and all(39*N<=j<=C*N-x for j in address)
        else:
            assert all(s*1024==(0 if name=="Wgr" else 120*N if name=="Wur" else 240*N)
                       +i*(15 if name!="Wdr" else 24)*N+(l//2)*128*x for i,s in enumerate(store.starts[key]))
        tables[name,l]=(tags,address)
    return tables

def collapse(a,groups,n,lo=None,hi=None):
    temp=d.alloc(groups*128)
    result=d.alloc(groups)
    d.launch("collapse",128,groups,a,n,lo,hi,temp)
    d.launch("collapse",1,groups,temp,128,None,None,result)
    return d.elems(result)

class Trace(IntegerModel):
    def __init__(self,store):
        super().__init__(store.p,store,"cuda")
        self.attention=None
        self.taps={}
        self.direct=set()
        self.visits=0
        self.output_count=0
        self.routes=[]
        self.v=d.alloc(L*C*N).zero_()
        self.claims=d.alloc(L*202048).zero_()
        self.rows=d.gpu_e(r.eq(rowpoint()))
        self.times=d.gpu_e(r.eq(r.elements(r.domain(0)+b"time",10))+[r.ONE])
        for key,(a,b) in plan(store).items():
            self.taps[key]=(d.gpu_e(a),None if b is None else torch.tensor(b,device="cuda",dtype=torch.int32))

    def _product(self,x,name,outputs,layer=None,expert=None):
        z=super()._product(x,name,outputs,layer,expert)
        if self.attention is None:self.tap(x,z,name,layer,expert)
        else:self.attention[name]=(x,z,name,layer,expert)
        return z

    def tap(self,x,z,name,l,e):
        assert x.dtype==z.dtype==torch.int64 and x.stride(1)==1 and z.is_contiguous()
        assert x.shape[0]==z.shape[0] and x.stride(0)<1<<31
        k=x.shape[1]
        tags,base=self.taps[name,l]
        routed=-1
        idx=None
        if e is not None:
            idx,count=self.index[e]
            assert count==len(x)
            if name=="Wdr":routed=15*N+((l//2)*128+e)*8192
            elif name=="Wgr":routed=((l//2)*128+e)*5120
            else:
                assert name=="Wur"
                k=0
        else:
            assert len(x)==self.batch*(1 if name=="Wh" else 1024)
        ny=z.shape[1]
        d.launch("capture",(k+ny+255)//256,self.batch,x.as_strided((1,),(1,)),z,k,ny,x.stride(0),self.start,int(name=="Wh"),idx,
            self.times,self.rows,tags,base,routed,self.v,self.claims)
        self.output_count+=z.numel()
        self.visits+=1
        if self.start==0 and l in (0,1,45,47,None) and (l,name) not in self.direct:
            w=self.weights.matrix(name,l,e)
            for j in (0,ny-1):
                assert int((x[0]*w[j]).sum())==int(z[0,j])
            self.direct.add((l,name))

    def note(self,name,l,value):
        if name!="e_star":return
        a=value.cpu().numpy().astype("i4")
        assert 0<=a.min() and a.max()<128
        self.routes.append(a.reshape(self.batch,1024).astype("u1"))
        rows=np.argsort(a,kind="stable")
        chunks=[]
        meta=[]
        offset=0
        for e in np.unique(a):
            ids=rows[a[rows]==e]
            assert np.array_equal(ids,np.flatnonzero(a==e))
            ptr=np.zeros(25,dtype="i4")
            ptr[1:self.batch+1]=np.cumsum(np.bincount(ids//1024,minlength=self.batch))
            chunks.extend([ptr,(ids%1024).astype("i4")])
            meta.append((int(e),offset,len(ids)))
            offset+=25+len(ids)
        v=torch.from_numpy(np.concatenate(chunks)).cuda()
        self.index={e:(v[offset:offset+n+25],n) for e,offset,n in meta}

    def attention_pass(self,layer,x,seq):
        n=x.shape[1]
        assert seq.length==0
        def graph_call():
            self.attention={}
            checks=_RangeChecks(n,x.device)
            y=self._attention(layer,buf,seq,checks,_record_nothing)
            return y,checks
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            buf=x[0].clone()
            for _ in range(3):
                first,states=graph_call()
                assert states.first_failure() is None
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                y,checks=graph_call()
            assert set(self.attention)=={"Wq","Wk","Wv","Wo"}
            for j,v in enumerate(x):
                buf.copy_(v)
                graph.replay()
                assert checks.first_failure() is None
                if j==0:assert torch.equal(first,y)
                self.start,self.batch=j,1
                for args in self.attention.values():self.tap(*args)
                v.copy_(y)
            self.attention=None
        stream.synchronize()

def inputs():
    a=np.fromfile("requests.bin",dtype="<u4").reshape(24,1024)
    rows=list(csv.DictReader(Path("targets.csv").open()))[:24]
    digests=[]
    for i,(v,row) in enumerate(zip(a,rows,strict=True)):
        b=hashlib.sha256(v.tobytes()+struct.pack("<II",1023,1024)).digest()
        assert int(row["batch"])==0 and int(row["request"])==i and b.hex()==row["request_sha256"]
        digests.append(b)
    assert r.hash256(b"".join(digests))==REQUESTS
    return a,[int(row["token"]) for row in rows]

@torch.inference_mode()
def capture(store):
    tick=clock()
    a,tokens=inputs()
    p=store.p
    assert a.max()<p.V and p.L==48 and p.T==1024
    model=Trace(store)
    ids=torch.from_numpy(a.astype("<i8")).cuda()
    x=store.tensor("token_embd.weight")[0][ids].long()
    seq=model.new_sequence()
    phases=[]
    torch.cuda.synchronize()
    prepared=clock()-tick
    for layer in range(48):
        start=clock()
        store.load(layer)
        torch.cuda.synchronize()
        loaded=clock()
        model.attention_pass(layer,x,seq)
        attended=clock()
        for j in range(0,24,6):
            model.start,model.batch=j,6
            v=x[j:j+6]
            checks=_RangeChecks(6*1024,x.device)
            v.copy_(model._feed_forward(layer,v.flatten(0,1),checks,model.note).view_as(v))
            assert checks.first_failure() is None
        torch.cuda.synchronize()
        end=clock()
        phases.append((layer,loaded-start,attended-loaded,end-attended,torch.cuda.max_memory_allocated(),
                      torch.cuda.max_memory_reserved()))
        if layer%4==3:
            d.log("inference",layer+1,round(end-tick,3),round(phases[-1][4]/1e9,3))
    head=clock()
    store.bank.clear()
    store.bank["Wh"]=store.tensor("output.weight")
    last=[]
    for v in x:
        checks=_RangeChecks(1024,x.device)
        last.append(model._norm(v,p.MF,p.KF,p.epsF,checks,_record_nothing,None,"aF")[-1].clone())
        assert checks.first_failure() is None
    model.start,model.batch=0,24
    pred=first_argmax(model._product(torch.stack(last),"Wh",p.V)).cpu().tolist()
    assert pred==tokens
    store.bank.clear()
    anchors=collapse(model.claims,L,202048)
    done=clock()
    routes=np.concatenate(model.routes).reshape(24,24,1024)
    assert hashlib.sha256(routes.tobytes()).hexdigest()==Path("routes.sha256").read_text().strip()
    expected=24*1024*(48*(5120+2*1024+5120+2*16384+5120)+24*(128+5120))+24*202048
    assert model.output_count==expected,(model.output_count,expected)
    with (d.result/"layers.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow("layer load_s attention_s feed_s allocated reserved".split())
        w.writerows(phases)
    d.save("trace.json",dict(tokens=pred,route_sha256=hashlib.sha256(routes.tobytes()).hexdigest(),
             outputs=expected,product_calls=model.visits,direct=2*len(model.direct),prepared_s=prepared,
             load_s=sum(q[1] for q in phases),attention_s=sum(q[2] for q in phases),feed_s=sum(q[3] for q in phases),
             head_s=done-head,total_s=done-tick,compressed_bytes=sum(v[2] for v in store.ranges.values()
             )-sum(v[2] for k,v in store.ranges.items() if k not in store.shape)))
    d.log("raw products and tokens",expected,len(pred),round(done-tick,3))
    return model.v,anchors
