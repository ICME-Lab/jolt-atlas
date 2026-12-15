"""I0232. Map each source piece to whole 1024-column runs, in polynomial order."""
from pathlib import Path
import subprocess,os,csv,hashlib,io,json,sys,tarfile
import numpy as np

def layout(source,out):
    tensors=json.loads(source.read_text())["ranges"]
    seen={}
    table=[]
    heights=np.zeros(373*1024,dtype="<i2")
    cursor=0
    def add(name,y,x,ne=1,piece=None):
        nonlocal cursor
        n,kind=tensors[name][2:]
        assert n==(y*x*ne//256)*{0:1024,12:144,13:176,14:210}[kind] and x%1024==0
        for r in (range(0,y,1024) if piece is None else [piece*1024]):
            h=min(1024,y-r)
            assert h>0
            ranges=seen.setdefault(name,[])
            assert r==sum(ranges)
            ranges.append(h)
            size=ne*x//1024
            table.append([name,ne,x,y,r,h,cursor,size])
            heights[cursor:cursor+size]=h
            cursor+=size
    for op,pieces,y,x in [("gate",8,8192,5120),("up",8,8192,5120),("down",5,5120,8192)]:
        for piece in range(pieces):
            start=cursor
            for l in range(1,48,2):
                add(f"blk.{l}.ffn_{op}_exps.weight",y,x,128,piece)
            assert cursor-start==(15 if op!="down" else 24)*1024
    assert cursor==360*1024
    for l in range(48):
        for k,y in [("q",5120),("k",1024),("v",1024),("output",5120)]:
            add(f"blk.{l}.attn_{k}.weight",y,5120)
        n,suffix=(8192,"_shexp") if l%2 else (16384,"")
        for k in ["gate","up"]:
            add(f"blk.{l}.ffn_{k}{suffix}.weight",n,5120)
        add(f"blk.{l}.ffn_down{suffix}.weight",5120,n)
        if l%2:
            add(f"blk.{l}.ffn_gate_inp.weight",128,5120)
    add("output.weight",202048,5120)
    assert set(seen)=={k for k,v in tensors.items() if k!="token_embd.weight" and (v[-1] or ".ffn_gate_inp." in k)}
    assert len(seen)==433 and cursor==(373*1024-682)
    assert all(sum(seen[name])==y for name,_,_,y,*_ in table)
    assert int(heights.sum())*1024==399676866560
    with (out/"pieces.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow("tensor experts inputs outputs first_row rows first_slab slabs".split())
        w.writerows(table)
    return heights.tobytes()

if __name__=="__main__":
    home=Path(__file__).resolve().parent
    base=home.parents[1]/"results"
    work=Path(sys.argv[1])
    files={"heights.bin":layout(base/"maverick-routes/source.json",base/"single-root")}
    for name in ["row.bin","point.bin","shifts.bin"]:
        files[name]=(work/"build"/name).read_bytes()
    files["control.log"]=(base/"single-root/control.log").read_bytes()
    for name in ["h100.py","dense.cu","check.py"]:
        files[name]=(home/name).read_bytes()
    compiler=os.environ.get("CXX","clang++")
    subprocess.run([compiler,"--cuda-device-only","-O3","-std=c++17","-x","cuda","--cuda-gpu-arch=sm_90",
                    "-S","-nocudalib","-nocudainc","-Wall","-Werror","dense.cu","-o",work.resolve()/"dense.ptx"],
                   check=True,cwd=home)
    files["dense.ptx"]=(work/"dense.ptx").read_bytes()
    files["compiler.txt"]=subprocess.check_output([compiler,"--version"]).splitlines()[0]+b"\n"
    manifest="".join(hashlib.sha256(x).hexdigest()+"  "+n+"\n" for n,x in files.items()).encode()
    files["inputs.sha256"]=manifest
    (work/"inputs.sha256").write_bytes(manifest)
    with tarfile.open(work/"bundle.tar","w:xz") as ar:
        for n,x in files.items():
            item=tarfile.TarInfo(n)
            item.size=len(x)
            ar.addfile(item,io.BytesIO(x))
    print("packed",len(files),hashlib.sha256((work/"bundle.tar").read_bytes()).hexdigest())
