"""I0236. Count both independent and grouped model openings for consecutive layers."""
import csv,sys,math,io,subprocess
from pathlib import Path
from collections import Counter
ex,out=Path(sys.argv[1]),Path(sys.argv[2])
ceil=lambda x,y:(x+y-1)//y
measure="group count n polys digits partials packed images responses first recursive setup commitment_B payload_B catalog_B geometry".split()
columns="k n mode groups blocks singletons routed_gate routed_down model_polys families pad_entries projection_B local_B simultaneous_B max_weights_B max_raw_B messages_B".split()
costs="proofs single_digit groups_live max_response words_first words_recursive setup_max setup_sum commitment_B payload_B catalog_B partial_B image_B response_B per_slot_B".split()
def rows(name,fields):
    writer=csv.writer((out/(name+".csv")).open("w",newline="",buffering=1),lineterminator="\n")
    writer.writerow(fields)
    return writer
plans=rows("plans",["k"]+measure)
points=rows("choices",columns+costs)
refused=rows("refused","k n reason".split())
source=list(csv.DictReader((out.parent/"single-root/pieces.csv").open()))
def check(k):
    items=[]
    for j in range(0,48,2*k):
        count=Counter()
        actual=0
        for row in source:
            name=row["tensor"]
            l=int(name.split('.')[1]) if name!="output.weight" else 47
            if l not in range(j,j+2*k):continue
            slabs=int(row['slabs'])
            actual+=int(row["rows"])*1024*slabs
            if int(row["experts"])==1:count["single"]+=slabs
            else:
                assert l%2==1 and int(row["experts"])==128
                piece=int(row["first_row"])//1024
                op=name.split(".")[2].split("_")[1]
                count[op,piece]+=slabs
        last=j+2*k==48
        assert count["single"]==485*k+990*last
        for op,m,x in [("gate",8,640),("up",8,640),("down",5,1024)]:
            assert all(count[op,i]==k*x for i in range(m))
        words=1024*(2*k*(5120+2048+5120+32768+5120)+128*k)+202048*last
        items.append((count["single"],actual,words))
    assert sum(a for _,a,_ in items)==399676866560
    assert sum(x for _,_,x in items)==2469598528
    return items

def screen(k,n):
    size=1<<(n-20)
    source=check(k)
    c=len(source)
    q,w=divmod(k*640,size)
    repeat=math.gcd(size,w)
    inner=size//repeat
    assert 16%inner==0 and 1024*k%size==0
    gate=16*(k*640)//size
    cols=q+w//repeat
    down=5*1024*k//size
    single=[ceil(x,size) for x,_,_ in source]
    polys=[gate+down+y for y in single]
    fam=[cols+down//5+y for y in single]
    assert gate*size==16*k*640 and down*size==5*k*1024
    N=1<<(n-10)
    proj=max(polys)*N*16
    local=max(fam)*N*16*24
    live=proj+local+max(fam)*N*16
    msg=16*sum(1+3*(n-10)+p for p in polys)+32*23*c*(n-10+1)
    args=list(map(str,(ex,n,polys[0],polys[-1],c)))
    job=subprocess.run(args,capture_output=True,text=True,timeout=1200)
    records={}
    for r in csv.DictReader(io.StringIO(job.stdout),fieldnames=measure):
        plans.writerow([k]+list(r.values()))
        records[r["group"]]={f:int(r[f]) for f in measure[1:-1]}
    if job.returncode:
        assert "panicked" not in job.stderr,job.stderr[:320]
        refused.writerow([k,n," ".join(job.stderr.split())[:400]])
    for mode in ["separate","grouped"]:
        if c==1 and mode=="grouped":continue
        keys=(["base"]*(c-1)+["head"]) if mode=="separate" else ["all"]
        if not set(keys)<=records.keys():continue
        data=[records[t] for t in keys]
        total=lambda f:sum(t[f] for t in data)
        largest=lambda f:max(t[f] for t in data)
        assert total("polys")==sum(polys) and total("count")==c
        assert len(set(polys[:-1]))<=1 and total("digits")>=sum(polys)*(1<<n)
        meta=[k,n,mode,c,inner,single[-1],gate,down,sum(polys),sum(fam),
              sum(polys)*(1<<n)-399676866560,proj,local,live,2*max(y for x,y,z in source),24*8*max(z for x,y,z in source),msg]
        geometry=set(keys)
        price=[len(data),int(total("digits")==sum(polys)*(1<<n)),largest("count"),
               largest("responses"),total("first"),total("recursive"),largest("setup"),total("setup"),
               total("commitment_B"),total("payload_B"),sum(records[i]["catalog_B"] for i in geometry),
               total("partials")*16,total("images")*8,total("responses")*4,msg+total("payload_B")]
        points.writerow(meta+price)
    print("done",k,n,sorted(records),flush=True)
for k in [24,1,2,3,4,6,8,12]:
    for n in [30,29,28,27,26]:
        screen(k,n)
