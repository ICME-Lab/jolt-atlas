"""Independent public verifications of archived proofs with optional locally derived pages."""
import csv
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys

exe, standard, base, data, out = map(lambda s: Path(s).resolve(), sys.argv[1:6])
scheme=sys.argv[6]
source = {r["case"]:r for r in csv.DictReader((data/"compare.csv").open())}
baseline = {k:v for k,v in os.environ.items() if not k.startswith("AKITA_")}
for flag in ("AKITA_TREE_EDGE","AKITA_TREE_SUFFIX","AKITA_SHIFT_WORK","AKITA_COVER"):
    if flag in os.environ:
        baseline[flag]=os.environ[flag]
baseline.update(AKITA_STATE="1",AKITA_QA=scheme,AKITA_ATTN="host",AKITA_BASIS="shared",AKITA_PUBLIC_SETUP="prefix",
                AKITA_QA_READER=os.environ.get("AKITA_QA_READER","terminal"),RAYON_NUM_THREADS="4",RUST_MIN_STACK="67108864",AKITA_PHASES="1")
out.mkdir(parents=True,exist_ok=True)
cases=sys.argv[7:] or list(source)
pairs=[("direct","fold"),("direct","terminal"),("on","terminal"),("on","fold")]

def one(case,block,pos,setup,digits):
    folder=base/case/"public"
    row=source[case]
    env=dict(baseline,AKITA_PANELS=row["panel"],AKITA_DIGIT_READER=digits)
    if setup in ("on","audit"):
        env["AKITA_PAGES"]=setup
    if setup=="reference":
        env["AKITA_SCAN_VALUES"]="1"
    r=subprocess.run(["/usr/bin/time","-l",standard if setup=="stock" else exe,"verify","six","request"],cwd=folder,
                     env=env,capture_output=True,text=True)
    s=r.stderr
    assert r.returncode==0 and f"accepted {row['R']} greedy" in r.stdout,(case,setup,digits,r.stdout[-350:],s[-1300:])
    assert "verified 448 attention heads" in s and "verified 57 normalized" in s
    assert ("page closed 7 " in s)==(setup in ("on","audit")), (case,setup)
    runs=re.findall(r"^digit runs (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)",s,re.M)
    assert len(runs)==int(digits!="fold")
    if runs:
        live,polys,num,cache,reps,elapsed,check=map(int,runs[0])
        short=int(env.get("AKITA_COVER")=="folded")
        assert num==28*12+149+short
        assert live==28*42*int(row["T"])+149*9*(reps or int(row["R"]))+short*9*(int(row["R"])-reps)
        assert live<=polys*16384 and cache>0 and check==int(digits=="compare")
    else:
        live,polys,num,cache,reps,elapsed=[""]*6
    records=[list(map(int,x)) for x in re.findall("^page claim "+" ".join([r"(\d+)"]*9),s,re.M)]
    match=re.findall(r"^page setup (\d+) (\d+) (\d+) (\d+)",s,re.M)
    assert len(match)==int(setup in ("on","audit"))
    if match:
        direct,compression,terminal,ntt=map(int,match[0])
        assert [x[0] for x in records]==list(range(1,8))
        assert all(x[1]>=x[2] and x[2]<=direct and x[-1]==int(setup=="audit") for x in records)
        for x in records:
            if setup=="audit":
                claims.writerow([case,*x[:-1]])
        total=sum(x[2] for x in records)
        retained=max(x[5] for x in records)
        work=sum(x[7] for x in records)
    else:
        direct,compression,terminal,ntt,total,retained,work=[""]*7
    peak=int(re.search(r"(\d+)  peak memory footprint",s)[1])
    wall=re.search(r"([0-9.]+) real",s)[1]
    results.writerow([case,scheme,block,pos,setup,digits,live,polys,num,cache,reps,elapsed,direct,compression,terminal,ntt,total,retained,work,peak,wall])
    dst.flush()
    if not block:
        print(case,setup,digits,live,polys,peak,wall,flush=True)
    return re.findall(r"^(?:page|direct) value (.+)$",s,re.M)

with (out/"reader.csv").open("x") as dst, (out/"claims.csv").open("x") as checks:
    results=csv.writer(dst,lineterminator="\n")
    results.writerow(("case scheme block order setup digits live_planes tables runs carry_vectors selected digit_ns "
                      "direct_fields compression_fields terminal_fields cache_B sampled_fields max_compiler_B claims_ns peak_B verifier_s").split())
    claims=csv.writer(checks,lineterminator="\n")
    claims.writerow("case level local_domain fields terms max_stride compiler_B compile_ns total_ns".split())
    for case in cases:
        folder=base/case/"public"
        assert all(p.is_file() and not p.is_symlink() for p in folder.iterdir()) and not list(folder.glob("w*.i16"))
        for k,v in source[case].items():
            if k.endswith("_sha256"):
                assert hashlib.sha256((folder/k.removesuffix("_sha256")).read_bytes()).hexdigest()==v,k
        assert not one(case,0,1,"stock","compare")
        a=one(case,0,2,"reference","compare")
        b=one(case,0,3,"audit","compare")
        assert len(a)==(7 if scheme in ("single","lateall","joined","wideall","linearall","cutall","windowall","compactall","stageall","scoresall") else 14) and len(b)==7 and a[-7:]==b,case
        for i in range(4 if case in ("p1001","wiki00") else 1):
            for order,(setup,digits) in enumerate(pairs[i:]+pairs[:i],1):
                one(case,i+1,order,setup,digits)
