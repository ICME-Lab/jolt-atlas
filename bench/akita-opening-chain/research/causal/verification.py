"""One verifier process per transcript and mode. Neither model weights nor hints from a prior proof are used."""
import csv
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys

exe, base, data, out = map(lambda p:Path(p).resolve(),sys.argv[1:5])
mode = sys.argv[5]
cases = sys.argv[6:]
env = {k:v for k,v in os.environ.items() if not k.startswith("AKITA_")}
env.update(AKITA_STATE="1",AKITA_QA=mode,AKITA_ATTN="host",AKITA_BASIS="shared",AKITA_PHASES="1",
           RAYON_NUM_THREADS="4",RUST_MIN_STACK="67108864")
out.mkdir(exist_ok=True,parents=True)
with (data/"compare.csv").open() as table:
    original={r["case"]:r for r in csv.DictReader(table)}
modes=[("full","fold"),("prefix","fold"),("prefix","terminal"),("full","terminal")]
groups={"packed":[2,1,2],"reciprocals":[2,1,2],"batched":[2,3],"single":[5],"late":[2,4],"lateall":[6],"joined":[6],"split":[2,4],"wide":[2,4],"wideall":[6],"linear":[2,4],"linearall":[6],"cut":[2,4],"cutall":[6],"window":[2,4],"windowall":[6],"compact":[2,4],"compactall":[6],"stage":[2,4],"stageall":[6],"scores":[2,4],"scoresall":[6],"paired":[2,4],"chunked":[2,4]}[mode]
with (out/"verification.csv").open("x") as dest:
    w=csv.writer(dest,lineterminator="\n")
    w.writerow(("case scheme block order setup reader groups full_fields used_fields setup_ns "
                "terms distinct_time distinct_col rotations terminal_ns range_ns gap_ns fraction_ns read_ns "
                "first_B forms_B state_B peak_B verifier_s").split())
    for case in cases or original:
        d=base/case/"public"
        row=original[case]
        for key in row:
            if key.endswith("_sha256"):
                assert hashlib.sha256((d/key.removesuffix("_sha256")).read_bytes()).hexdigest()==row[key]
        assert all(p.is_file() and not p.is_symlink() for p in d.iterdir())
        assert not list(d.glob("w*.i16"))
        tight=case in ("p1001","wiki00")
        for block in range(5 if tight else 2):
            order=[("compare","compare")] if block==0 else modes[block-1:]+modes[:block-1]
            for pos,(setup,reader) in enumerate(order,1):
                opts=dict(env,AKITA_PANELS=row["panel"],AKITA_PUBLIC_SETUP=setup,AKITA_QA_READER=reader)
                r=subprocess.run(["/usr/bin/time","-l",exe,"verify","six","request"],cwd=d,
                                 env=opts,capture_output=True,text=True)
                t=r.stderr
                assert r.returncode==0 and f"accepted {row['R']} greedy" in r.stdout,(case,setup,reader,r.stdout[-320:],t[-1300:])
                assert "verified 448 attention heads" in t and "verified 57 normalized" in t
                prefixes=[list(map(int,a)) for a in re.findall(r"^direct setup (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)",t,re.M)]
                assert [a[0] for a in prefixes]==(groups if setup!="full" else [])
                assert all(a[2]>=a[3]>0 and a[-1]==int(block==0) for a in prefixes)
                details=re.search(r"^terminal factors (\d+) (\d+) (\d+) rotations (\d+) elapsed (\d+)",t,re.M)
                assert bool(details)==(reader!="fold")
                end=details.groups() if details else [""]*5
                if details:
                    assert int(end[3])<=8 and int(end[1])<int(end[0]) and int(end[2])<int(end[0])
                qa=re.search(r"^qa ranges (\d+) gap (\d+) fractions (\d+) reads (\d+)",t,re.M)
                def sample(stage):
                    m=re.search(r"^footprint,"+stage+r",0,(\d+),",t,re.M)
                    return m[1] if m else ""
                peak=int(re.search(r"(\d+)  peak memory footprint",t)[1])
                elapsed=re.search(r"([0-9.]+) real",t)[1]
                summary=["+".join(str(a[k]) for a in prefixes) for k in [2,3]]
                w.writerow([case,mode,block,pos,setup,reader,"+".join(map(str,groups)),*summary,
                            sum(a[4] for a in prefixes),*end,*qa.groups(),sample("attention_projection"),
                            sample("qa_forms"),sample("state_tree"),peak,elapsed])
                dest.flush()
                if block==0:
                    print(case,mode,"checked",*summary,*end[:-1],flush=True)
