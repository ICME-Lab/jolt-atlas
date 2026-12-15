"""I0228. Replay 24 full integer prompts layer by layer. The projection is a separate diagnostic."""
import concurrent.futures as cf
import mmap,subprocess
import csv, hashlib, json, math, os, resource, struct, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from integer_model import IntegerModel, Parameters
from integer_model import block_weights as bw
from integer_model.model import _RangeChecks, _record_nothing, first_argmax
from parts import LENGTH

start=time.monotonic()
out=Path("results")
out.mkdir(exist_ok=True)
def log(*args):
    print(round(time.monotonic()-start,2),*args,flush=True)

def save(name,obj):
    (out/name).write_text(json.dumps(obj,indent=1,sort_keys=True)+"\n")

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def counters():
    return [torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved(),
            1024*resource.getrusage(resource.RUSAGE_SELF).ru_maxrss]

class Blocks:
    # Each request reads a separate causal prefix. Complete feed-forward rows can
    # then be processed together because the integer function is position-local.
    def __init__(self,p):
        self.p=p
        self.bank={}
        self.plan=json.loads(Path("source.json").read_text())["ranges"]
        self.parts=defaultdict(dict)
        self.hashes=[hashlib.sha256() for _ in LENGTH]
        self.pending={}
        self.loaded={}
        self.digests=[]
        self.work=[]
        self.stream=cf.ThreadPoolExecutor(1)
        self.sums=cf.ThreadPoolExecutor(5)

        self.raw_hash=[]

        cursor=[0]*5
        order=sorted((s,off,key,n) for key,(s,off,n,_) in self.plan.items())
        prev=-1
        for i,off,key,n in order:
            layer=int(key.split('.')[1]) if key.startswith('blk.') else -1
            assert layer>=prev and (cursor[i]==0 or cursor[i]==off)
            prev=layer
            a,_=self.parts[layer].get(i,(cursor[i],None))
            self.parts[layer][i]=(a,off+n)
            cursor[i]=off+n
        assert cursor==LENGTH
        for layer in range(-1,6):
            self.submit(layer)

    def submit(self,l):
        if l>=self.p.L:
            return
        jobs={}
        for i,(a,b) in self.parts[l].items():
            # A short-lived receiver fills shared pages directly. No extra GPU or local disk copy.
            fd=os.memfd_create("gguf")
            try:
                os.ftruncate(fd,b-a)
                mm=mmap.mmap(fd,b-a)
                task=subprocess.Popen([sys.executable,"-B","parts.py","fill",str(fd),str(i),str(a),str(b)],
                                      pass_fds=(fd,))
            finally:
                os.close(fd)
            jobs[i]=(a,np.frombuffer(mm,dtype="u1"),task)
        self.pending[l]=jobs

    def array(self,key):
        i,off,n,t=self.plan[key]
        base,buf=self.loaded[i]
        view=buf[off-base:off-base+n]
        assert len(view)==n
        return torch.from_numpy(view),t

    def integer(self,name,l):
        key=bw.tensor_name(self.p,name,l)
        ne,y,x=bw.tensor_shape(self.p,name,l)
        buf,t=self.array(key)
        raw=buf.view(-1,bw.BLOCK_BYTES[t]).to("cuda")
        assert raw.shape[0]*256==ne*x*y
        norm=bw.GgufBlocks._norm_name(name,l)
        gamma=None
        if norm:
            constant=torch.tensor([bw._KINDS[name].constant],dtype=torch.int32).view(torch.float32)
            g,storage=self.array(norm)
            assert storage==bw.F32
            gamma=bw._check_multipliers(g.view(torch.float32)*constant,key).cuda()
        # Search the exponent over all experts of the tensor together.
        step=(64<<20)//x
        def slices():
            for j in range(0,ne*y,step):
                block=raw[j*(x//256):(j+step)*(x//256)]
                yield j,bw.decoded_values(block,t).view(-1,x)
        emb=name=="Emb"
        if emb:
            exp=10
        else:
            maxima=[(v if gamma is None else v*gamma).abs().amax() for j,v in slices()]
            mx=float(torch.stack(maxima).max())
            assert math.isfinite(mx) and mx>0
            exp=math.floor(math.log2(4095.5/mx))
            if round(math.ldexp(mx,exp))>4095:
                exp-=1
            assert 0<=exp<=40 and round(math.ldexp(mx,exp))<=4095<round(math.ldexp(mx,exp+1))
        w=torch.empty((ne*y,x),dtype=torch.int32 if emb else torch.int16,device="cuda")
        limit=2**30-1 if emb else 4095
        for j,v in slices():
            w[j:j+step]=bw.committed_integers(v,gamma,exp,limit)
        lo,hi=map(int,torch.aminmax(w))
        bits=1+max(max(0,hi).bit_length(),max(0,~lo).bit_length())
        def finish(host):
            return f"{key} {ne*y*x} {exp} {bits} {hashlib.sha256(host).hexdigest()}\n"
        if len(self.work)>=4:
            self.digests.append(self.work.pop(0).result())
        self.work.append(self.sums.submit(finish,w.cpu().numpy()))
        return w.view(ne,y,x)

    def load(self,layer):
        self.bank.clear()
        jobs=self.pending.pop(layer)
        for i,(a,arr,task) in sorted(jobs.items()):
            assert task.wait()==0,(layer,i)
            self.loaded[i]=(a,arr)
            self.raw_hash.append(self.stream.submit(self.hashes[i].update,arr))
        self.submit(layer+7)
        l=layer if layer>=0 else None
        for name,k in bw.all_tensors(self.p):
            if l==k:
                self.bank[name]=self.integer(name,l)
        self.loaded.clear()

    def matrix(self,name,layer=None,expert=None):
        return self.bank[name][0 if expert is None else expert]

    def check(self):
        self.stream.shutdown()
        self.sums.shutdown()
        for f in self.raw_hash:
            f.result()
        self.digests.extend(f.result() for f in self.work)
        files=[h.hexdigest() for h in self.hashes]
        assert files==[row.split()[0] for row in Path("weights.sha256").read_text().splitlines()]
        assert len(self.digests)==434
        text="".join(sorted(self.digests))+"END 434\n"
        sums=hashlib.sha256(text.encode()).hexdigest()
        assert sums=="689cd1d0e84e6c6059cd1c4056c8532a436d88f7fa3803d835d2964be33eb519"
        return dict(shards=files,wsums=sums)

def project(w,height,a):
    # Two arbitrary base-field coefficients per row, split into 22, 22, 20 bits.
    # The 6 sums stop before modular combination or any PCS work.
    ne,y,x=w.shape
    assert height==y and y*4095*(2**22-1)<2**53
    weights=a[:,:y]
    group=max(1,(80<<20)//(x*y))
    left,right=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    left.record()
    values=torch.cat([torch.matmul(weights,z.double()).to(torch.int64)
                      for z in w.split(group)])
    right.record()
    right.synchronize()
    # Every limb and expert at one independently recomputed input column.
    col=(y+37)%x
    direct=(weights.long()[None,:,:]*w[:,:,col].long()[:,None,:]).sum(dim=2)
    assert torch.equal(values[:,:,col],direct)
    return (ne,x,y,ne*x*y,left.elapsed_time(right),hashlib.sha256(direct.cpu().numpy()).hexdigest())

def attention(model,layer,x,seq):
    # The query and both cache writes cover the complete prefix in each replay.
    assert seq.length==0
    n=x.shape[1]
    def call(v):
        checks=_RangeChecks(n,v.device)
        y=model._attention(layer,v,seq,checks,_record_nothing)
        return y,checks
    if not x.is_cuda:
        for v in x:
            y,checks=call(v)
            assert checks.first_failure() is None
            v.copy_(y)
        return
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        buf=x[0].clone()
        for _ in range(3):
            ref,checks=call(buf)
            assert checks.first_failure() is None
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            y,checks=call(buf)
        for j,v in enumerate(x):
            buf.copy_(v)
            graph.replay()
            assert checks.first_failure() is None
            if j==0:
                assert torch.equal(y,ref)
            v.copy_(y)
    stream.synchronize()

def compute(p,model,ids,weights,real):
    b,t=ids.shape
    x=weights.matrix("Emb")[ids].long() if real else weights.embedding_rows(ids).view(b,t,p.d).long()
    seq=model.new_sequence()
    device=x.device
    routes=[]
    phases=[]
    scans=[]
    if real:
        rng=np.random.default_rng(2228001)
        coeff=rng.integers(0,1<<22,(6,8192),dtype=np.int64)
        coeff[[2,5]]>>=2
        a=torch.from_numpy(coeff).to("cuda",torch.float64)
    for layer in range(p.L):
        begin=time.monotonic()
        if real:
            weights.load(layer)
            torch.cuda.synchronize()
        loaded=time.monotonic()
        if real and p.has_experts(layer):
            for name in ("Wgr","Wur","Wdr"):
                pos=0
                for bit in reversed(range(14)):
                    h=1<<bit
                    if weights.bank[name].shape[1]&h:
                        scans.append((layer,name,pos,*project(weights.bank[name][:,pos:pos+h],h,a)))
                        pos+=h
        projected=time.monotonic()
        attention(model,layer,x,seq)
        attended=time.monotonic()
        chosen=[]
        def note(name,l,value):
            if name=="e_star":
                assert l==layer and int(value.min())>=0 and int(value.max())<p.NE
                chosen.append(value.byte().cpu().numpy())
        for i in range(0,b,12):
            batch=x[i:i+12]
            checks=_RangeChecks(len(batch)*t,device)
            batch.copy_(model._feed_forward(layer,batch.flatten(0,1),checks,note).view_as(batch))
            assert checks.first_failure() is None
        if chosen:
            assert p.has_experts(layer)
            routes.append(np.concatenate(chosen).reshape(b,t))
        if real:
            torch.cuda.synchronize()
            phases.append((layer,loaded-begin,projected-loaded,attended-projected,time.monotonic()-attended,*counters()))
            log("layer",layer,"unions",len(np.unique(routes[-1])) if chosen else 0,
                "phases",*[round(z,2) for z in phases[-1][1:5]],
                "gpu and host GB",*[round(z/1e9,2) for z in counters()])
    rows=[]
    for v in x:
        checks=_RangeChecks(t,device)
        rows.append(model._norm(v,p.MF,p.KF,p.epsF,checks,_record_nothing,None,"aF")[-1].clone())
        assert checks.first_failure() is None
    logits=model._product(torch.stack(rows),"Wh",p.V)
    return first_argmax(logits).cpu().tolist(),np.stack(routes),phases,scans

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    if len(sys.argv)>1:
        p=Parameters.read(Path(sys.argv[1])/"policy.txt")
        weights=bw.BlockWeights(p,"cpu",blocks="synthetic")
        model=IntegerModel(p,weights,"cpu")
        keys=["roomy","example"]
        ids=torch.tensor([struct.unpack("<66I",(Path(sys.argv[2])/k/"request").read_bytes())[:64] for k in keys])
        pred,choices,_,_=compute(p,model,ids,weights,False)
        ref=json.loads(Path(sys.argv[3]).read_text())
        for i,k in enumerate(keys):
            assert pred[i]==ref[k]["last"]
            for j,row in enumerate(choices):
                assert np.bincount(row[i],minlength=p.NE).tolist()==ref[k]["routes"][str(2*j+1)]
        log("official small choices and all eight routing histograms match",pred)
        return
    assert os.geteuid()!=0 and sys.byteorder=="little"
    for line in Path("inputs.sha256").read_text().splitlines():
        h,name=line.split()
        assert sha(name)==h
    assert sha("policy.txt")=="91803480b032dc993722b50d552703024f2e78a991c7a239852855177772ee0d"
    assert sha("KL.bin")=="df29bd823d62431945c3124138ed52e1f677db9224c4196505a91663ac48ab1a"
    assert sha("source.json")=="9eca154c937f21f9a471d9aba56ab29b5c7ef0506b284b9cd46a5382e21fc02e"
    assert Path("requests.bin").stat().st_size==24*4096
    rows=list(csv.DictReader(Path("targets.csv").open()))[:24]
    data=np.fromfile("requests.bin",dtype="<u4").reshape(24,1024)
    for i,(row,v) in enumerate(zip(rows,data,strict=True)):
        assert int(row["batch"])==0 and int(row["request"])==i
        assert hashlib.sha256(v.tobytes()+struct.pack("<II",1023,1024)).hexdigest()==row["request_sha256"]
    p=Parameters.read("policy.txt")
    assert p.T==1024 and data.max()<p.V
    machine={f:Path("/sys/fs/cgroup/"+f).read_text().strip() for f in ("memory.max","cpu.max")}
    machine.update(torch=torch.__version__,gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda)
    save("machine.json",machine)
    log("machine",machine)
    weights=Blocks(p)
    model=IntegerModel(p,weights,"cuda")
    weights.load(-1)
    weights.head=weights.bank.pop("Wh")
    class Source:
        def matrix(self,name,layer=None,expert=None):
            if name=="Wh":
                return weights.head[0]
            return weights.matrix(name,layer,expert)
    model.weights=Source()
    log("header and vocabulary")
    pred,choices,phases,scans=compute(p,model,torch.tensor(data.astype("i8"),device="cuda"),weights,True)
    checks=weights.check()
    assert pred==[int(row["token"]) for row in rows]
    assert choices.shape==(24,24,1024) and len(scans)==96
    assert sum(row[6] for row in scans)==386547056640
    np.save(out/"routes.npy",choices,allow_pickle=False)
    for file,header,lines in [
        ("layers","layer load_s projection_s attention_s feed_s gpu_allocated_B gpu_reserved_B host_maxrss_B",phases),
        ("reads","layer matrix offset experts inputs height entries device_ms check_sha256",scans)]:
        with (out/(file+".csv")).open("w",newline="") as f:
            writer=csv.writer(f,lineterminator="\n")
            writer.writerow(header.split())
            writer.writerows(lines)
    checks.update(tokens=pred,inputs=sha("requests.bin"),routes=sha(out/"routes.npy"),
                  policy=sha("policy.txt"),KL=sha("KL.bin"),tensors=434,checks="passed",
                  elapsed_s=time.monotonic()-start,memory=counters())
    save("checked.json",checks)
    log("all hashes, checks, routes and 24 outputs passed")
if __name__=="__main__":
    main()
