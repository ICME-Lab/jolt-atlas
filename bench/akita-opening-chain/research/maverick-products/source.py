"""One host copy of the pinned GGUF data. Keep each tensor in its original byte extent."""
import concurrent.futures as cf
import os,sys,subprocess,csv,gc,hashlib,json,math,mmap,queue,time
from pathlib import Path
import numpy as np
import torch
from integer_model import block_weights as bw
from parts import LENGTH
import dense as d

N=1<<20
WSUM="689cd1d0e84e6c6059cd1c4056c8532a436d88f7fa3803d835d2964be33eb519"
IDENT="8eb2316c2e8b1566df6e50d11052113ba232f777aa0dd1b6c59969b0a9ffc392"
def identity():
    digests=[hashlib.sha256(Path(n).read_bytes()).digest() for n in ("source.json","pieces.csv","policy.txt","KL.bin")]
    shards=[x.split()[0] for x in Path("weights.sha256").read_text().splitlines()]
    assert hashlib.sha3_256(b"".join(digests+[bytes.fromhex(h) for h in shards+[WSUM]])).hexdigest()==IDENT
    return shards

class Store:
    def __init__(self,p):
        self.p=p
        self.ranges=json.loads(Path("source.json").read_text())["ranges"]
        self.order={}
        self.shape={}
        self.planes={}
        self.starts={}
        self.off={}
        self.runs=[[] for j in range(373)]
        self.sizes=[0]*373
        self.by_poly=np.zeros((373,1024,4),dtype="<u8")
        self.placed={}
        self.exps={}
        self.bank={}
        self.stage_bytes={}
        pieces={}
        for row in csv.DictReader(Path("pieces.csv").open()):
            pieces.setdefault(row["tensor"],[]).append([int(row[k]) for k in ("first_row","rows","first_slab","slabs")])
        g=0
        for name,l in bw.all_tensors(p):
            key=bw.tensor_name(p,name,l)
            ne,y,x=bw.tensor_shape(p,name,l)
            self.shape[key]=(ne,y,x)
            shard,a,n,kind=self.ranges[key]
            width=bw.BLOCK_BYTES[kind]
            norm=bw.GgufBlocks._norm_name(name,l)
            self.order[key]=(name,l,norm)
            self.off[key]=g
            rows=[]
            used=0
            seen=0
            self.starts[key]=[]
            self.placed[key]=[]
            for top in range(0,y,1024):
                h=min(y-top,1024)
                size=ne*(x//1024)
                if name!="Emb":
                    r,count,first,length=pieces[key][top//1024]
                    assert (r,count,length)==(top,h,size)
                    self.starts[key].append(first)
                for e in range(ne):
                    for j in range(x//1024):
                        elem=(e*y+top)*x+j*1024
                        layout=(x<<32)|(width<<16)|h
                        gam=g+j*1024
                        rows.append([used,elem,layout,gam])
                        delta=h*4*width
                        if name!="Emb":
                            poly,slab=divmod(first+e*(x//1024)+j,1024)
                            off=self.sizes[poly]
                            assert self.by_poly[poly,slab,2]==0
                            self.by_poly[poly,slab]=[off,elem,layout,gam]
                            runs=self.runs[poly]
                            if runs and runs[-1][0]==key and runs[-1][1]+runs[-1][2]==used:
                                runs[-1][2]+=delta
                            else:
                                runs.append([key,used,delta,off])
                            self.sizes[poly]+=delta
                            self.placed[key].append((poly,slab))
                        used+=delta
                        seen+=h*1024
            assert used==n and seen==ne*y*x
            self.planes[key]=np.array(rows,dtype="<u8")
            g+=x
        self.gain=np.ones(g,dtype="<f4")
        self.physical_bytes=sum(self.sizes)
        assert self.physical_bytes==231537697280 and max(self.sizes)==797507584
        assert (self.by_poly[:,:,2]&65535).astype("<i2").tobytes()==Path("heights.bin").read_bytes()
        assert set(pieces)=={k for k in self.shape if k!="token_embd.weight"}
        assert len(self.shape)==434
    def ready(self,key,cover):
        for k in (key,self.order[key][2]):
            if k is not None:
                i,a,n,t=self.ranges[k]
                if cover[i]<a+n:return False
        return True
    def raw(self,key):
        i,a,n,t=self.ranges[key]
        return self.files[i][a:a+n]
    def tensor(self,key,first=False):
        ne,y,x=self.shape[key]
        view=self.raw(key)
        src=torch.from_numpy(view)
        raw=src.cuda(non_blocking=True)
        if first:
            name,l,norm=self.order[key]
            if norm:
                factor=np.array([bw._KINDS[name].constant],dtype="<i4").view("<f4")[0]
                gamma=self.raw(norm).view("<f4")*factor
                assert len(gamma)==x and ((gamma==0)|((abs(gamma)>=2.0**-64)&(abs(gamma)<=2.0**64))).all()
                self.gain[self.off[key]:self.off[key]+x]=gamma
            kind=self.ranges[key][3]
            chunk=4*bw.BLOCK_BYTES[kind]
            # Reorder the compressed bytes in GPU scratch before replacing the host range.
            buf=torch.empty_like(raw)
            v=raw.view(ne,y,x//1024,chunk)
            top=y//1024*1024
            cut=ne*top*x//1024*chunk
            if top:
                buf[:cut].view(top//1024,ne,x//1024,1024,chunk).copy_(
                    v[:,:top].view(ne,top//1024,1024,x//1024,chunk).permute(1,0,3,2,4))
            if top<y:
                buf[cut:].view(ne,x//1024,y-top,chunk).copy_(v[:,top:].permute(0,2,1,3))
            del raw
            raw=buf
            src.copy_(raw)
            g0=torch.from_numpy(self.gain[self.off[key]:self.off[key]+x]).cuda()
            self.gpu_gain[self.off[key]:self.off[key]+x].copy_(g0)
        planes=torch.from_numpy(self.planes[key].view("<i8")).cuda()
        grid=planes.shape[0]*4096
        emb=key=="token_embd.weight"
        if first:
            values=torch.empty((ne,y,x),device="cuda",dtype=torch.float32)
            d.launch("measure",grid,1,raw,planes,self.gpu_gain,values)
            lo,hi=map(float,torch.aminmax(values))
            del values
            mx=max(abs(lo),abs(hi))
            assert math.isfinite(mx) and mx>0
            if emb:
                exp=10
                assert round(math.ldexp(mx,exp))<2**30
            else:
                exp=math.floor(math.log2(4095.5/mx))
                if round(math.ldexp(mx,exp))>4095:exp-=1
                assert 0<=exp<=40 and round(math.ldexp(mx,exp))<=4095<round(math.ldexp(mx,exp+1))
            self.exps[key]=exp
            for poly,slab in self.placed[key]:
                self.by_poly[poly,slab,3]+=np.uint64(exp<<32)
        w=torch.empty((ne,y,x),device="cuda",dtype=torch.int32 if emb else torch.int16)
        if emb:d.launch("embedding",grid,1,raw,planes,self.gpu_gain,w)
        else:d.launch("matrix",grid,1,raw,planes,self.gpu_gain,w,self.exps[key])
        return w
    def load(self,layer):
        self.bank.clear()
        for key,(name,l,_) in self.order.items():
            if l==layer:self.bank[name]=self.tensor(key)
    def matrix(self,name,layer=None,expert=None):
        return self.bank[name][0 if expert is None else expert]
    def polynomial(self,w,i):
        for key,src,n,dst in self.runs[i]:
            self.buf[dst:dst+n].copy_(torch.from_numpy(self.raw(key)[src:src+n]),non_blocking=True)
        d.launch("physical",1<<22,1,self.buf,self.map[i],self.gpu_gain,w)
        self.stage_bytes[self.stage]=self.stage_bytes.get(self.stage,0)+self.sizes[i]
    def prepare(self):
        expected=identity()
        self.files=[None]*len(LENGTH)
        self.gpu_gain=torch.empty(len(self.gain),dtype=torch.float32,device="cuda")
        tick=time.perf_counter()
        event=queue.Queue()
        def shard(i):
            n=LENGTH[i]
            try:
                fd=os.memfd_create("source")
                try:
                    os.ftruncate(fd,n)
                    self.files[i]=np.frombuffer(mmap.mmap(fd,n),dtype="u1")
                    child=subprocess.Popen([sys.executable,"-B","receive.py",str(fd),str(i)],
                                           stdout=subprocess.PIPE,pass_fds=(fd,))
                finally:os.close(fd)
                with child:
                    for a in range(0,n,192<<20):
                        b=int(child.stdout.readline())
                        assert b==min(a+(192<<20),n)
                        event.put((i,b))
                    digest=child.stdout.readline().decode().strip()
                    assert child.wait()==0 and digest==expected[i]
                    return digest
            except BaseException as e:
                event.put(e)
                raise
        raw_pool=cf.ThreadPoolExecutor(5)
        readers=[raw_pool.submit(shard,i) for i in range(5)]
        sums=cf.ThreadPoolExecutor(6)
        lines=[]
        pending=[]
        def flush():
            if not pending:return
            hashes=[hashlib.sha256() for x in pending]
            jobs=[None]*len(hashes)
            count=64<<20
            for a in range(0,max(w.numel() for k,w,t in pending),count):
                for j,(key,w,bits) in enumerate(pending):
                    if w.numel()<=a:continue
                    chunk=w.view(-1)[a:a+count].cpu().numpy()
                    if jobs[j]:jobs[j].result()
                    jobs[j]=sums.submit(hashes[j].update,chunk)
            for j,(key,w,bits) in enumerate(pending):
                jobs[j].result()
                lines.append(f"{key} {w.numel()} {self.exps[key]} {bits} {hashes[j].hexdigest()}\n")
            pending.clear()
        cover=[0]*5
        left=list(self.order)
        seen=0
        timing=[]
        while left or cover!=LENGTH:
            msg=event.get()
            if isinstance(msg,BaseException):raise msg
            i,n=msg
            cover[i]=n
            for key in list(left):
                if not self.ready(key,cover):continue
                size=math.prod(self.shape[key])*(4 if key=="token_embd.weight" else 2)
                if len(pending)>=12 or sum(w.nbytes for _,w,_ in pending)+size>33_000_000_000:flush()
                start=time.perf_counter()
                w=self.tensor(key,True)
                lo,hi=map(int,torch.aminmax(w))
                bits=1+max(max(0,hi).bit_length(),max(0,~lo).bit_length())
                assert max(abs(lo),abs(hi))<=(2**30-1 if key=="token_embd.weight" else 4095)
                pending.append((key,w,bits))
                del w
                left.remove(key)
                timing.append((key,self.exps[key],lo,hi,time.perf_counter()-start))
            if sum(cover)//(10<<30)>seen:
                seen=sum(cover)//(10<<30)
                d.log("GB hashed",round(sum(cover)/1e9,2),"tensors",434-len(left),
                      "allocated GB",round(torch.cuda.max_memory_allocated()/1e9,2))
        flush()
        files=[r.result() for r in readers]
        raw_pool.shutdown();sums.shutdown()
        with (d.result/"conversion.csv").open("w",newline="") as f:
            o=csv.writer(f,lineterminator="\n")
            o.writerow("key exponent minimum maximum seconds".split())
            o.writerows(timing)
        text="".join(sorted(lines))+"END 434\n"
        actual=hashlib.sha256(text.encode()).hexdigest()
        (d.result/"wsums.txt").write_text(text)
        assert len(lines)==434 and files==expected and actual==WSUM,(len(lines),actual)
        d.log("all five shards and 434 integer tensors verified",round(time.perf_counter()-tick,2))
        self.map=torch.from_numpy(self.by_poly.view("<i8")).cuda()
        self.buf=torch.empty(max(self.sizes),device="cuda",dtype=torch.uint8)
        gc.collect()
        torch.cuda.empty_cache()
        return dict(shards=files,wsums=actual,prepared_s=time.perf_counter()-tick,compressed=self.physical_bytes,
                    runs=sum(map(len,self.runs)))
