"""Read only the gate and Q/K gain tensors from two pinned public BF16 indexes."""
import concurrent.futures as cf
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import urllib.request
import time
import numpy as np

work,out = map(Path,sys.argv[1:])
models = [("Qwen3.5-9B","c202236235762e1c871ad0ccb60c8ee5ba337b9a",24,4096),
          ("Qwen4-35B-A3B","c93e56b88723044caa5fb44d752795e41f7a0cc8",30,2048)]
keys = ["linear_attn."+s for s in ("A_log","dt_bias","in_proj_a.weight","in_proj_b.weight")]
keys += ["self_attn."+s+"_norm.weight" for s in "qk"]
prefix = "model.language_model.layers."
sha = lambda b: hashlib.sha256(b).hexdigest()


def download(file,start,end):
    assert 0<=start<end and end-start<=2**21
    path = folder/f"{file}-{start}-{end}"
    if not path.exists():
        for attempt in range(4):
            req = urllib.request.Request(url+file,headers={
                "Accept-Encoding":"identity","Range":f"bytes={start}-{end-1}"})
            try:
                with urllib.request.urlopen(req,timeout=45) as r:
                    assert r.status==206
                    assert r.headers["Content-Range"].startswith(f"bytes {start}-{end-1}/")
                    data = r.read(end-start+1)
                    assert len(data)==end-start
                    path.write_bytes(data)
                break
            except (OSError,AssertionError) as error:
                if attempt==3:
                    raise RuntimeError((file,start,end,type(error).__name__,getattr(error,"code",None))) from None
                time.sleep(1+attempt)
    raw = path.read_bytes()
    assert len(raw)==end-start
    return raw


def header(file):
    n = int.from_bytes(download(file,0,8),"little")
    assert n<2**21
    buf = download(file,8,n+8)
    return n+8,json.loads(buf),sha(buf)


def grab(job):
    file,l,r,pieces = job
    block = download(file,l,r)
    return {key:block[x-l:y-l] for key,x,y in pieces}


def values(name):
    name = prefix+str(i)+"."+name
    fmt = specs[name]
    data = raw[name]
    dtype = {"BF16":"<u2","F32":"<f4"}[fmt["dtype"]]
    a = np.frombuffer(data,dtype).reshape(fmt["shape"])
    if fmt["dtype"]=="BF16":
        a = (a.astype("<u4")<<16).view("<f4")
    assert np.isfinite(a).all()
    return a.astype(np.float64)


def stats(a):
    x = np.abs(a)
    return dict(n=x.size,zero=int(np.sum(x==0)),p50=float(np.median(x)),
                p99=float(np.quantile(x,.99)),peak=float(x.max()))


receipts,gate,norm,projection,certs,output = [],[],[],[],[],[]
for model,rev,depth,width in models:
    url = f"https://huggingface.co/Qwen/{model}/resolve/{rev}/"
    folder = work/model
    folder.mkdir(exist_ok=True,parents=True)
    index = folder/"index.json"
    if not index.exists():
        with urllib.request.urlopen(url+"model.safetensors.index.json",timeout=30) as r:
            data = r.read(1048576)
            assert len(data)<1048576
            index.write_bytes(data)
    wm = json.loads(index.read_bytes())["weight_map"]
    source = "input_layernorm.weight" if depth==24 else "attn_hyper_connection.hc_norm.weight"
    names = {k:f for k,f in wm.items() if k.startswith(prefix) and k.split(".",4)[-1] in keys}
    assert len(names)==depth*4+2*(depth//3)
    extra = [prefix+str(i)+"."+source for i in range(depth*4//3) if i%4!=3]
    normnames = [prefix+str(i)+".linear_attn.norm.weight" for i in range(depth*4//3) if i%4!=3]
    names.update((k,wm[k]) for k in extra+normnames)
    files = sorted(set(names.values()))
    assert all(re.fullmatch(r"[a-zA-Z0-9._-]+\.safetensors",f) for f in files)
    with cf.ThreadPoolExecutor(4) as ex:
        info = dict(zip(files,ex.map(header,files),strict=True))
        specs = {k:info[f][1][k] for k,f in names.items()}
        spans = []
        for k,f in names.items():
            a,b = specs[k]["data_offsets"]
            off = info[f][0]
            spans.append((f,off+a,off+b,k))
        jobs = []
        group = lambda k: 2 if k in normnames else int(k in extra)
        for f,a,b,k in sorted(spans,key=lambda j:(group(j[3]),*j)):
            if jobs and group(k)==group(jobs[-1][3][0][0]) and f==jobs[-1][0] and a==jobs[-1][2] and b-jobs[-1][1]<=2**21:
                jobs[-1][2] = b
                jobs[-1][3].append((k,a,b))
            else:
                jobs.append([f,a,b,[(k,a,b)]])
        size = sum(j[2]-j[1] for j in jobs)
        assert size<=28*1024**2
        print(model,len(files),len(jobs),len(names),size,flush=True)
        raw = {n:d for group in ex.map(grab,jobs) for n,d in group.items()}
        assert len(raw)==len(names)
    for f,a,b,k in sorted(spans):
        receipts.append(dict(model=model,revision=rev,index_sha256=sha(index.read_bytes()),
            shard=f,header_sha256=info[f][2],tensor=k,dtype=specs[k]["dtype"],
            shape="x".join(map(str,specs[k]["shape"])),start=a,end=b,sha256=sha(raw[k])))
    for i in range(depth*4//3):
        if i%4==3:
            for key in keys[4:]:
                w = values(key)+1.
                assert w.shape==(256,)
                for tag,part in (("rotary",w[:64]),("other",w[64:])):
                    norm.append(dict(model=model,layer=i,projection=key,part=tag,**stats(part),
                         q8_peak=int(np.max(abs(np.floor(part*256+.5)))),
                         q10_peak=int(np.max(abs(np.floor(part*1024+.5))))))
            continue
        output_gains = values("linear_attn.norm.weight")
        assert output_gains.shape==(128,)
        output.append(dict(model=model,layer=i,**stats(output_gains)))
        gains = (1+values(source)).reshape(-1,width)
        assert len(gains)==(1 if depth==24 else 4)
        loga,bias,A,B = map(values,keys[:4])
        assert loga.shape==bias.shape==(32,) and A.shape==B.shape==(32,width)
        lam = np.exp(loga)*np.logaddexp(0,bias)/np.log(2)
        for j,(a,b) in enumerate(zip(A,B,strict=True)):
            an,bn = np.linalg.norm(a),np.linalg.norm(b)
            rec = dict(model=model,layer=i,head=j,log_a=loga[j],dt=bias[j],bits_zero=lam[j],
                       beta_zero=.5,a_norm=an,b_norm=bn,cosine=a@b/(an*bn))
            radii = np.sqrt(width*np.sum((gains*a)**2,axis=1))
            radius = np.mean(radii)
            rec.update(a_bound=radius,radius_max=max(radii),a_l1=sum(abs(a)),
                       abs_max=max(abs(a)),source_max=np.max(abs(gains)),
                       lower=np.exp(loga[j])*np.logaddexp(0,bias[j]-radius)/np.log(2),
                       upper=np.exp(loga[j])*np.logaddexp(0,bias[j]+radius)/np.log(2))
            for k in (8,10,12,14,16,18,20):
                q = np.floor(a*(1<<k)+.5)
                rec["nonzero"+str(k)] = int(np.count_nonzero(q))
            for k in (8,12,16,20):
                rec["ticks"+str(k)] = int(np.floor(lam[j]*(1<<k)+.5))
                rec["threshold"+str(k)] = math.log(math.expm1(math.log(2)*2**(-k-1)*math.exp(-loga[j])))-bias[j]
            if not rec["nonzero10"]:
                assert model=="Qwen4-35B-A3B"
                # Every finite binary32 input is integral at denominator 2^149.
                Q = 1<<149
                def exact(x):
                    n,d = float(x).as_integer_ratio()
                    assert Q%d==0
                    return n*(Q//d)
                coeff = list(map(exact,a))
                assert all(-Q<=2048*z<Q for z in coeff)
                A0,T = exact(loga[j]),exact(bias[j])
                assert ((100*A0>=459*Q and 12000*T>=(1000-1342*12)*Q) or
                        (10*A0>=43*Q and 12*T>=Q))
                for stream,w in enumerate(values(source).reshape(-1,width)):
                    energy = sum((x*(Q+exact(y)))**2 for x,y in zip(coeff,w,strict=True))
                    assert 144*width*energy<=Q**4
                    certs.append(dict(layer=i,head=j,stream=stream,A_log=loga[j],dt=bias[j],
                         peak_q149=max(map(abs,coeff)),sum_q596=energy,scaled=144*width*energy/Q**4))
            gate.append(rec)
        for tag,X in (("a",A),("b",B)):
            n2 = (X*X).sum()
            for k in (8,10,12,14,16):
                code = np.floor(X*(1<<k)+.5)
                rel = np.sqrt(np.sum((X-code*(2.**-k))**2)/n2)
                projection.append(dict(model=model,layer=i,projection=tag,bits=k,**stats(code),
                                       energy=n2,relative=rel))
    matched = [r for r in gate if r["model"]==model]
    for key in ("bits_zero","a_norm","b_norm","cosine"):
        print(key,np.round(np.quantile([r[key] for r in matched],[0,.1,.5,.9,1]),7))
    print("reset",sum(r["lower"]>=13 for r in matched),"empty A",
          *(sum(r["nonzero"+str(k)]==0 for r in matched) for k in (8,10,12,14,16,18,20)))
    print("zero ticks",*(sum(r["ticks"+str(k)]==0 for r in matched) for k in (8,12,16,20)),flush=True)
for p,rows in (("slices",receipts),("reset",certs),("output",output),("heads",gate),("norms",norm),("projections",projection)):
    with (out/(p+".csv")).open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
