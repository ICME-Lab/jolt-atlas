"""Three proof formats in rotating order on a single executable."""
import csv
from pathlib import Path
import os
import re
import shutil
import subprocess
import sys

slots = sys.argv[-1:] == ["slots"]
exe, root, first, second, third, out = (Path(arg).resolve() for arg in sys.argv[1:7])
modes = ("selected","counts","slots") if slots else ("grouped","rows","selected")
if sys.argv[-1:]==["packed"]:
    modes = ("counts","slots","packed")
if sys.argv[-1:]==["reciprocals"]:
    modes = ("slots","packed","reciprocals")
if sys.argv[-1:]==["single"]:
    modes = ("reciprocals","batched","single")
if sys.argv[-1:]==["late"]:
    modes=("reciprocals","batched","late")
if sys.argv[-1:]==["lateall"]:
    modes=("single","late","lateall")
if sys.argv[-1:]==["joined"]:
    modes=("late","lateall","joined")
if sys.argv[-1:]==["split"]:
    modes=("late","split","joined")
if sys.argv[-1:]==["wide"]:
    modes=("split","retain","wide")
if sys.argv[-1:]==["paired"]:
    modes=("wide","linear","paired")
if sys.argv[-1:]==["chunked"]:
    modes=("linear","paired","chunked")
if sys.argv[-1:]==["cut"]:
    modes=("wide","linear","cut")
if sys.argv[-1:]==["cutall"]:
    modes=("wideall","linearall","cutall")
if sys.argv[-1:]==["linearall"]:
    modes=("wideall","linearall","linear")
sources = dict(zip(modes,(first,second,third)))
cols="T R packet_B prover_s prover_peak_B verifier_s verifier_peak_B trace_ns bind_ns application_ns write_ns qa_prepare_ns qa_commit_ns qa_ranges_ns qa_gap_ns qa_fractions_ns qa_reads_ns qa_open_ns".split()
here=Path(__file__).resolve().parent
work=third/"matched"
work.mkdir()
with (out/"matched.csv").open("x") as f:
    writer=csv.writer(f, lineterminator="\n")
    writer.writerow(["block","order","variant","case","identical_files",*cols,"select_ns","check_select_ns","state_tree_ns","state_forms_ns","state_open_ns"])
    for block,order in enumerate((modes[i:]+modes[:i] for i in range(3)),1):
        for k,variant in enumerate(order,1):
            p=work/f"{block}-{variant}"
            src=sources[variant]
            shutil.copytree(src/"keys",p/"keys")
            (p/"result").mkdir()
            subprocess.run([sys.executable,here/"compare.py",exe,root,p,p/"result","wide" if variant=="retain" else variant,"wiki00","p1001"],
                           env=dict(os.environ, AKITA_HOLD="full", AKITA_PAIR_LEVEL="retain" if variant=="retain" else "resume"),check=True)
            with (p/"result/compare.csv").open() as m:
                for r in csv.DictReader(m):
                    c=r["case"]
                    d=p/c/"public"
                    files=list(d.iterdir())
                    assert len(files)=={"batched":14, "single":13, "late":14, "lateall":13, "joined":13, "split":14, "wide":14, "wideall":13, "retain":14, "linear":14, "linearall":13,"cut":14,"cutall":13, "paired":14, "chunked":14}.get(variant,16)
                    for v in files:
                        assert v.read_bytes()==(src/c/"public"/v.name).read_bytes(),(block,variant,c,v.name)
                    s,v=((p/c/(name+".log")).read_text() for name in ("infer","verify"))
                    extra=[re.search(r"^qa selection (\d+)",text,re.M)[1] for text in (s,v)] if variant in ("selected","counts","slots","packed","reciprocals","batched","single","late","lateall","joined","split","wide","wideall","linear","linearall","cut","cutall","retain","paired","chunked") else [0,0]
                    tree=re.search(r"^state trees (\d+) sumcheck (\d+)",s,re.M)
                    opening=re.search(r"^state opening (\d+)",s,re.M)
                    writer.writerow([block,k,variant,c,len(files),*(r[a] for a in cols),*extra,*tree.groups(),opening[1]])
                    f.flush()
