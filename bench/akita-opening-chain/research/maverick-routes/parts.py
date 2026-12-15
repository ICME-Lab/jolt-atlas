"""Pinned, public source ranges for I0228. No weights leave the worker."""
import concurrent.futures as cf
import hashlib, json, time, urllib.request, urllib.error
from pathlib import Path

BASE = ("https://huggingface.co/unsloth/Llama-4-Maverick-17B-128E-Instruct-GGUF/resolve/"
        "41032e5471dd6ea5b349062d978626215d6c5bba/UD-Q4_K_XL/")
LENGTH = [49807659968,49830263808,49832905856,49508645760,33155199296]

def get(i, start, dest):
    path=f"Llama-4-Maverick-17B-128E-Instruct-UD-Q4_K_XL-{i+1:05d}-of-00005.gguf"
    end=start+len(dest)
    assert 0<=start<end<=LENGTH[i]
    for attempt in range(6):
        try:
            req=urllib.request.Request(BASE+path,headers={"Range":f"bytes={start}-{end-1}"})
            with urllib.request.urlopen(req,timeout=45) as f:
                if f.status!=206 or f.headers.get("Content-Range")!=f"bytes {start}-{end-1}/{LENGTH[i]}":
                    raise OSError("wrong range")
                while dest:
                    n=f.readinto(dest[:4<<20])
                    if not n:
                        raise OSError("short read")
                    start+=n
                    dest=dest[n:]
            return
        except (OSError,urllib.error.URLError) as exc:
            code=getattr(exc,"code",type(exc).__name__)
            if attempt==5 or code in [401,403,404]:
                raise RuntimeError((i,start,end,code)) from None
            time.sleep(2**attempt)

def headers(p, folder):
    from integer_model import block_weights as bw
    def one(i):
        buf=bytearray(16<<20 if i==0 else 256<<10)
        get(i,0,memoryview(buf))
        path=folder/f"prefix{i}"
        path.write_bytes(buf)
        _,table=bw._read_shard(path,i)
        path.unlink()
        # Record the header without adjoining tensor bytes.
        n=min(t.offset for t in table.values())
        assert 0<n<=len(buf)
        return hashlib.sha256(buf[:n]).hexdigest(),table
    with cf.ThreadPoolExecutor(5) as pool:
        files=list(pool.map(one,range(5)))
    entries={k:v for _,table in files for k,v in table.items()}
    assert sum(len(table) for _,table in files)==len(entries)
    rows={}
    for name,layer in bw.all_tensors(p):
        key=bw.tensor_name(p,name,layer)
        t=entries[key]
        experts,y,x=bw.tensor_shape(p,name,layer)
        assert t.elements==experts*y*x and t.dims[:2]==(x,y)
        assert t.offset+t.nbytes<=LENGTH[t.shard]
        norm=bw.GgufBlocks._norm_name(name,layer)
        if norm is not None:
            g=entries[norm]
            assert g.storage_type==bw.F32 and g.elements==x and g.offset+4*x<=LENGTH[g.shard]
            rows[norm]=[g.shard,g.offset,4*x,g.storage_type]
        rows[key]=[t.shard,t.offset,t.nbytes,t.storage_type]
    assert len(rows)==531
    return {"header_sha256":[h for h,_ in files],"ranges":rows}

if __name__=="__main__":
    import sys
    if sys.argv[1:2]==["fill"]:
        import mmap
        fd,i,a,b=map(int,sys.argv[2:])
        step=192<<20
        with mmap.mmap(fd,b-a) as dest, cf.ThreadPoolExecutor(9) as pool:
            tasks=[pool.submit(get,i,j,memoryview(dest)[j-a:j-a+step]) for j in range(a,b,step)]
            for task in tasks:
                task.result()
        sys.exit(0)
    from integer_model import Parameters
    p=Parameters.read("policy.txt")
    plan=headers(p,Path("."))
    Path("source.json").write_text(json.dumps(plan,sort_keys=True,indent=1)+"\n")
    print("tensors",len(plan["ranges"]),"bytes",sum(v[2] for v in plan["ranges"].values()))
