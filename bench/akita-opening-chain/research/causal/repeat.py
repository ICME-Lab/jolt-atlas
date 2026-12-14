"""Replay interval or grouped cases and require matching public files, including all proofs."""
import csv
from pathlib import Path
import re
import shutil
import subprocess
import sys

exe, root, work, out, old = (Path(t).resolve() for t in sys.argv[1:6])
scheme = "grouped" if sys.argv[6:7] == ["grouped"] else "interval"
cases = sys.argv[7 if scheme == "grouped" else 6:] or ["p54", "p216", "wiki00", "p1001"]
here = Path(__file__).resolve().parent
source = here.parents[1] / "results" / scheme / "compare.csv"
with source.open() as f:
    archived = {r["case"]: r for r in csv.DictReader(f)}
shutil.copytree(old / "keys", work / "keys")
subprocess.run([sys.executable, here / "compare.py", exe, root, work, out, scheme, *cases], check=True)


def clocks(log):
    text = log.read_text()
    state = re.search(r"state trees (\d+) sumcheck (\d+)", text)
    qa = re.search(r"qa ranges (\d+) gap (\d+) fractions (\d+) reads (\d+)", text)
    wall = re.search(r"([0-9.]+) real", text)[1]
    memory = re.search(r"(\d+)  peak memory footprint", text)[1]
    return [wall, memory, *state.groups(), *qa.groups()]


with (out / "compare.csv").open() as src, (out / "paired.csv").open("x") as dest:
    tab = csv.writer(dest, lineterminator="\n")
    tab.writerow("case files bytes stage wall_s peak_B state_tree_ns state_forms_ns qa_ranges_ns qa_gap_ns qa_fractions_ns qa_reads_ns".split())
    for row in csv.DictReader(src):
        case = row["case"]
        a, b = (folder / case for folder in (old, work))
        files = sorted(p.name for p in (a / "public").iterdir())
        assert files == sorted(p.name for p in (b / "public").iterdir())
        for f in files:
            assert (a / "public" / f).read_bytes() == (b / "public" / f).read_bytes(), (case, f)
        assert all(row[k] == v for k, v in archived[case].items()
                   if k.endswith(("_sha256", "_B")) and "peak" not in k)
        for stage, folder in [("before", a), ("after", b)]:
            tab.writerow([case, len(files), row["packet_B"], stage, *clocks(folder / "infer.log")])
        print(case, len(files), "identical files", flush=True)
