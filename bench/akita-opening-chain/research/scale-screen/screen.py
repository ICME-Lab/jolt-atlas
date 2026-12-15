"""I0226. Deterministic counts, pinned policy files and standalone model catalogs."""
import csv, hashlib, json, subprocess, sys, tarfile
from collections import Counter
from pathlib import Path

flash, planner, results = map(Path, sys.argv[1:])
out = results / "scale-screen"
out.mkdir(exist_ok=True)
omega = results / "omega"
metrics = json.loads((omega / "unseen/metrics.json").read_text())
storage = json.loads((omega / "unseen/storage.json").read_text())
refs = json.loads((results / "roomy/reference.json").read_text())
native = metrics["native"]
small = (flash / "prover/examples/target_small_f2_roomy/policy.txt").read_bytes()
with tarfile.open(omega / "maverick.tar.xz") as archive:
    large = archive.extractfile("config/policy.txt").read()
assert hashlib.sha256(small).hexdigest() == "8d9ae1dda2e503550cafade93c54c1b8ecc8eb4b6dab3b843c72a478bb892d2f"
assert hashlib.sha256(large).hexdigest() == "91803480b032dc993722b50d552703024f2e78a991c7a239852855177772ee0d"

def save(name, fields, rows):
    with (out / (name + ".csv")).open("w", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(fields.split())
        w.writerows(rows)

def parts(y, h, mode):
    for _ in range(y // h):
        yield h
    if y % h:
        if mode == "uniform":
            yield h
        else:
            yield from (1 << i for i in reversed(range(h.bit_length()-1)) if y & (1 << i))

counts, trace, planes, layouts, support, routes, traffic = [], [], [], [], [], [], []
for fixture, raw, clients in [("roomy", small, 2), ("maverick", large, metrics["comparison"]["batch"])]:
    need = "L d H G dh f fe NE V lt".split()
    p = {k:int(v) for k,v,*_ in map(str.split, raw.decode().splitlines()) if k in need}
    l,d,h,g,dh,f,e,n,v,lt = map(p.get,need)
    t, half = 1 << lt, l//2
    assert l == 2*half and h*dh == d and f == 2*e
    # Name, multiplicity, input columns, output rows. All embeddings kept separate.
    mats = [("q_o",2*l,d,d),("k_v",2*l,d,g*dh),("dense_gu",2*half,d,f),
            ("dense_down",half,f,d),("shared_gu",2*half,d,e),("shared_down",half,e,d),
            ("router",half,d,n),("routed_gu",2*half*n,d,e),("routed_down",half*n,e,d),
            ("output",1,d,v)]
    total = sum(m*x*y for _,m,x,y in mats)
    routed = 3*d*e*half*n
    assert total == l*(2*d+2*g*dh)*d + half*d*(3*f+3*e+n) + routed + d*v
    for name,m,x,y in [*mats,("embedding",1,v,d)]:
        counts.append((fixture,name,m,x,y,m*x*y))
    # One final down sum per layer and selected gate/up rows per token.
    public = t*(l*(2*d + 2*g*dh + d) + half*(2*f + 4*e + n))
    trace.append((fixture,t,clients,total,routed,d*v,total*13//8,public,clients*public))
    if fixture == "roomy":
        assert total == 28581888
        for layer in range(1,l,2):
            rows = [refs[k]["routes"][str(layer)] for k in ["roomy","example"]]
            assert all(len(a) == n and sum(a) == t for a in rows)
            for key,row in zip(["roomy","example","union"],[*rows,[sum(col) for col in zip(*rows)]]):
                routes.append((key,layer,sum(row),min(row),max(row),sum(c>0 for c in row)))
    else:
        assert t == metrics["comparison"]["tokens"]
        for passes in [1,2,3,clients]:
            for name,cost in [("source_files",storage["files"]["model shards"]["bytes"]),
                              ("w13_packed",total*13//8),("w16",total*2)]:
                traffic.append((name,passes,cost*passes,round(cost*passes/native["mean_interval_s"],2)))
    for union in [1 << i for i in range(n.bit_length())]:
        touched = total - routed + (routed//n)*union
        support.append((fixture,union,touched,13*touched//8,total,13*total//8))
    for mode in ["uniform","dyadic"]:
        for height in [512,1024,2048,4096,8192,16384]:
            by = Counter()
            for _,m,x,y in mats:
                for j in parts(y,height,mode):
                    by[j] += m*x
            padded = sum(j*u for j,u in by.items())
            size = sum(by.values())*16
            assert padded >= total and (mode!="dyadic" or padded==total)
            if mode=="uniform" and height==512 and fixture=="roomy":
                assert padded==121*512**2
            layouts.append((fixture,mode,height,padded,size,clients*size,(clients+1)*size,len(by)))
            for j,u in sorted(by.items()):
                planes.append((fixture,mode,height,j,u,j*u,u*16))
save("matrices","fixture name copies inputs outputs entries",counts)
save("trace","fixture positions clients non_embedding routed embedding packed13_B product_values_per_client product_values_per_batch",trace)
save("routes","case layer rows min_count max_count experts",routes)
save("support","fixture union_per_layer used_entries used_packed13_B dense_entries dense_packed13_B",support)
save("traffic","representation passes bytes conditional_Bps",traffic)
save("layouts","fixture layout cap padded_entries projection_B all_local_B combined_B heights",layouts)
save("planes","fixture layout cap height columns entries projection_B",planes)
print(*trace,flush=True)

# Plan independent roots. Never allocate the model. Include the exact last width.
shapes, grid = {(18,121)}, []
for bits in (18,21,24,26,28,29,30,31,32,33,34,36,38,39):
    for width in (1,8,64,512,4096):
        if (1<<bits)*width > (1<<40):
            continue
        for fixture,mode,cap,j,u,entries,_ in planes:
            if fixture!="maverick" or (mode,cap) not in [("uniform",512),("uniform",8192),("dyadic",8192)]:
                continue
            polys = (entries+(1<<bits)-1)>>bits
            full,tail = divmod(polys,width)
            if full:
                shapes.add((bits,width))
            if tail:
                shapes.add((bits,tail))
            grid.append((mode,cap,bits,width,j,entries,polys,full,tail))
save("shards","layout cap variables max_width height entries polynomials full_roots tail_width",grid)
catalogs, refused = {}, []
cache = planner.parent / ("screen-" + hashlib.sha256(planner.read_bytes()).hexdigest())
cache.mkdir(exist_ok=True)
for i,key in enumerate(sorted(shapes,key=lambda pair:(abs(pair[0]-30),pair))):
    file = cache / ("%d-%d.csv" % key)
    if file.exists():
        row = list(map(int,file.read_text().strip().split(",")))
        assert tuple(row[:2]) == key and len(row)==18
        catalogs[key]=row
        continue
    try:
        run = subprocess.run([planner,*map(str,key)],capture_output=True,text=True,timeout=60)
    except subprocess.TimeoutExpired:
        refused.append((*key,"local 60 s cutoff"))
        continue
    if run.returncode:
        refused.append((*key," ".join(run.stderr.split())[:600]))
        continue
    row = list(map(int,run.stdout.strip().split(",")))
    assert tuple(row[:2]) == key and len(row)==18
    catalogs[key]=row
    file.with_suffix(".tmp").write_text(run.stdout)
    file.with_suffix(".tmp").replace(file)
    if i%5==0:
        print(i+1,len(shapes),key,flush=True)
save("catalogs","variables width ring positions blocks physical inner_digits a_rows ext_partials z e t first recursive setup_fields commitment_B payload_B catalog_B",catalogs.values())
save("refused","variables width message",refused)
summary = {}
for mode,cap,bits,width,j,entries,m,full,tail in grid:
    rec = summary.setdefault((mode,cap,bits,width),Counter())
    rec.update(dict(entries=m<<bits,terminals=m))
    for size,k in [(width,full),(tail,int(tail!=0))]:
        if not k:
            continue
        rec["roots"]+=k
        if (bits,size) not in catalogs:
            rec["missing"]+=k
            continue
        row = catalogs[bits,size]
        rec["peak_first"]=max(rec["peak_first"],row[12])
        rec.update(dict(first=row[12]*k,recursive=row[13]*k,partials=row[8]*k,
                        setup=row[14]*k,commitment=row[15]*k,payload=row[16]*k))
fields = "entries terminals roots peak_first first recursive partials setup commitment payload".split()
save("screen","layout cap variables max_width padded_entries terminals roots max_first first recursive ext_partials setup_fields_sum commitment_B payload_B",
     [(*key,*(v[col] for col in fields)) for key,v in summary.items() if not v["missing"]])
print("valid",len(catalogs),"refused",len(refused),"complete grids",sum(not v["missing"] for v in summary.values()))
