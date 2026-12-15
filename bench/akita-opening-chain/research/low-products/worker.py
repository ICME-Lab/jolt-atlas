"""I0251. Capture just the current layer. Release its matrices before the product descent."""
import time
import torch
import dense as d
import fixed,sweep,low
from low import ONE,ZERO,P,mul,sub,add,little,scale,eq
from integer_model import IntegerModel
L=24
clock=time.perf_counter
tags=dict(Wq='Q',Wk='K',Wv='V',Wo='O',Wg='G',Wu='U',Wgr='GR',Wur='UR',Wd='D',Wr='R')
def gpu(values):return d.gpu_e([x for v in values for x in v])
def sync():
    torch.cuda.synchronize()
    return clock()
class Capture(sweep.First):
    def __init__(self,store):
        IntegerModel.__init__(self,store.p,store,'cuda')
        self.v=self.attention=self.pending=None
        self.visits=self.output_count=self.sites=0
        self.routes=[]
        self.direct=set()
        self.words=torch.empty(L<<26,dtype=torch.int32,device='cuda')
        self.times=[]
        c,s=sweep.j.trig()
        assert self.tables.cos.cpu().reshape(-1).tolist()==c and self.tables.sin.cpu().reshape(-1).tolist()==s
        self.mapping={}
        for l,roles in enumerate(low.roles):
            for name,label in tags.items():
                v=sorted((q[1],q[3],q[4],i) for i,q in enumerate(roles) if q[0]==label)
                if not v:continue
                k=getattr(store.p.layers[l],sweep.shifts[name])
                assert [p[0] for p in v]==list(range(len(v))) and all(p[1]==k for p in v)
                mode=(1 if store.p.layers[l].rp else 2) if name in ('Wq','Wk') else 0
                e=(28 if mode else 17)-k
                assert all(q[2]==e for q in v)
                ids=[((i//2)+(i%2)*32)<<20 for _,_,_,i in v]
                self.mapping[name,l]=(torch.tensor(ids,dtype=torch.int32,device='cuda'),k,e,mode)
        assert len(self.mapping)==408

    def tap(self,x,z,name,l,e):
        if name=='Wh':
            self.output_count+=z.numel()
            self.visits+=1
        else:sweep.First.tap(self,x,z,name,l,e)
    def put(self,z,name,l,e):
        base,k,lift,mode=self.mapping[name,l]
        n,ny=z.shape
        assert z.dtype==torch.int64 and z.is_contiguous() and base.numel()==(ny+1023)//1024
        idx=None
        if e is not None:
            idx,count=self.index[e]
            assert count==n and name in ('Wgr','Wur')
        else:assert n==1024*self.batch
        d.launch('collectWords',(z.numel()+255)//256,1,z,n,ny,k,lift,mode,self.start,idx,
                self.tables.cos,self.tables.sin,base,self.words)
        self.sites+=z.numel()
    def finish(self):
        assert len(self.times)==48 and self.sites==59265515520
        return None

def prove(l,model):
    keys=model.words
    start=sync()
    roles=low.roles[l]
    heights=torch.tensor([q[2] for q in roles],device='cuda',dtype=torch.int32)
    bins=torch.zeros((L,131073),device='cuda',dtype=torch.int32)
    d.launch('histogram',4096,L,keys,bins,heights)
    host=bins.cpu().numpy()
    assert not host[:,-1].any() and (host.sum(1)==low.mass(l)).all()
    hashes=[low.hash256(row[:-1].tobytes()) for row in host]
    for a,s in [(0,0),(1,23)]:
        if a==l:(d.result/f'counts-{l}-{s}.bin').write_bytes(host[s,:-1].tobytes())
    state,poles=map(list,zip(*(low.begin(l,i,h,20) for i,h in enumerate(hashes))))
    zz=gpu(poles)
    counted=sync()
    tmp=d.alloc(512*2*L)
    roots=d.alloc(2*L)
    d.launch('countRoots',512,L,bins,zz,None,tmp)
    d.launch('countRoots',1,L,None,zz,tmp,roots)
    expected=d.elems(roots)
    checked=clock()
    buf=d.alloc(L<<27)
    for m in range(25,-1,-1):
        d.launch('products',((1<<m)+255)//256,L,keys,zz,m,buf,roots)
    top=d.elems(roots)
    assert top==expected
    built=clock()
    tapes=[bytearray() for s in range(L)]
    def post(s,pair):
        raw=little(pair)
        tapes[s].extend(raw)
        state[s],r=low.nextcoin(state[s],raw)
        return r
    old=[[post(s,top[2*s:2*s+2])] for s in range(L)]
    claims=[low.line(*top[2*s:2*s+2],old[s][0]) for s in range(L)]
    factor=low.factor(l)
    inverse=[pow(1<<row[4],-1,P) for row in roles]
    lifts=d.gpu_e([(v,0) for v in inverse])
    weights=d.alloc(L*8192)
    tmp=d.alloc(L*512*3)
    msg=d.alloc(L*3)
    for m in range(26):
        last=m==25
        if last:
            bottom=sync()
            shifts=[]
            for s,(a,b) in enumerate(poles):
                t=old[s].pop()
                shifts.append(low.line(a,b,t))
                delta=mul(sub(b,a),sub(b,a))
                corr=mul(mul(t,sub(ONE,t)),mul(delta,low.active(l,old[s],20)))
                claims[s]=sub(claims[s],corr)
            zz=d.gpu_e(shifts)
        n=m+int(not last)
        assert all(len(v)==n for v in old)
        coords=gpu(old)
        point=[[] for s in range(L)]
        for step in range(n):
            g,h=factor if last and step>=20 else (1,1)
            size=1<<(n-step-1)
            chunks=(size+255)//256
            d.launch('suffix',min(chunks,16),L,coords,n,step,g,h,weights)
            d.launch('proveRound',min(chunks,512),L,m,step,buf,keys,zz,weights,None,0,tmp)
            d.launch('proveRound',1,L,m,step,None,None,None,None,tmp,min(chunks,512),msg)
            raw=d.elems(msg)
            xs=[]
            for s in range(L):
                lo,hi,k=raw[3*s:3*s+3]
                a=old[s][step]
                u,v=sub(ONE,a),a
                if step==n-1:u,v=scale(u,g),scale(v,h)
                assert claims[s]==add(mul(u,lo),mul(v,hi)),('equation',l,s,m,step)
                r=post(s,(lo if v!=ZERO else hi,k))
                point[s].append(r)
                xs.append(r)
                claims[s]=low.poly(lo,hi,k,r)
            d.launch('reduceRound',chunks,L,m,step,buf,keys,zz,d.gpu_e(xs),lifts,roots)
        ends=d.elems(roots)
        for s in range(L):
            a,b=ends[2*s:2*s+2]
            assert mul(a,b)==claims[s],('end',l,s,m)
            r=post(s,(a,b))
            claims[s]=low.line(a,b,r)
            p=point[s]
            old[s]=p+[r] if last else p[:-1]+[r,p[-1]]
    descent=sync()
    factors=[]
    for p in old:
        assert len(p)==26
        # Convert the high six bits (side above pair) to logical role order.
        factors.extend(eq(p[:10])+eq(p[10:20]))
        factors.extend(scale(v,k) for v,k in zip(eq([p[25]]+p[20:25]),inverse,strict=True))
    coeff=d.gpu_e(factors)
    tmp=d.alloc(L*2048)
    end=d.alloc(L)
    d.launch('directWord',2048,L,keys,zz,coeff,None,0,tmp)
    d.launch('directWord',1,L,None,None,None,tmp,2048,end)
    assert d.elems(end)==claims
    direct=clock()
    with (d.result/'transcripts.bin').open('ab') as f:
        for s,tape in enumerate(tapes):
            assert len(tape)==low.total(20)
            f.write(hashes[s]+little([claims[s]])+bytes(tape))
    stats=dict(layer=l,active=L*low.mass(l),count_s=counted-start,table_s=checked-counted,
         build_s=built-checked,upper_s=bottom-built,bottom_s=descent-bottom,
         direct_s=direct-descent,write_s=clock()-direct,total_s=clock()-start,**fixed.memory())
    model.times.append(stats)
    d.save('products.json',model.times)
    d.log('low layer',l,round(stats['total_s'],3),stats['active'],round(stats['allocated']/1e9,3))
