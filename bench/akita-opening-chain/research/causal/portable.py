"""Verify exported requests with a standalone build and record file hashes."""

import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tarfile

FILES = "hints bits reduction opening state products state-opening qa qa-products qa-opening".split()
EXAMPLES = {"causal": {"p54", "p54-jp"}, "interval": {"p54", "p54-jp", "wiki00", "wiki23", "p1001"}}


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(exe, directory, row, name):
    env = {k: v for k, v in os.environ.items() if not k.startswith("AKITA_") or k in ("AKITA_PUBLIC_SETUP","AKITA_QA_READER","AKITA_DIGIT_READER","AKITA_PAGES","AKITA_TREE_EDGE","AKITA_TREE_SUFFIX","AKITA_SHIFT_WORK","AKITA_COVER")}
    env.update(AKITA_QA=name if name in ("interval","weighted","linked","grouped","rows","selected","counts","slots","packed","reciprocals","batched","single","late","lateall","joined","split","wide","wideall","linear","linearall","cut","cutall","window","windowall","compact","compactall","stage","stageall","scores","scoresall","paired","chunked") else "1",
               AKITA_STATE="1", AKITA_ATTN="host", AKITA_BASIS="shared",
               AKITA_PANELS=row["panel"], RAYON_NUM_THREADS="4", RUST_MIN_STACK="67108864")
    n = {"54": 16, "216": 18}.get(row["panel"], 20)
    fixed = ["model", "registered", "joint.akita", f"state-{n}.akita", f"qa-{n-1}.akita"]
    files = list(FILES)
    if name in ("batched", "single", "late","lateall","joined","split","wide","wideall","linear","linearall","cut","cutall","window","windowall","compact","compactall","stage","stageall","scores","scoresall","paired","chunked"):
        env["AKITA_CHECK_ORDER"]="1"
        fixed.pop()
        files.remove("qa-opening")
    if name in ("single","lateall","joined","wideall","linearall","cutall","windowall","compactall","stageall","scoresall"):
        files.remove("opening")
    supplied = [*fixed, "request", *files]
    assert sorted(supplied) == sorted(f.name for f in directory.iterdir())
    assert all(f.is_file() and not f.is_symlink() for f in directory.iterdir())
    for f in ["request", *files]:
        assert sha(directory / f) == row[f + "_sha256"], (directory, f)
    assert sum((directory / f).stat().st_size for f in files) == int(row["packet_B"])
    result = subprocess.run([exe, "verify", "six", "request"], env=env, cwd=directory,
                            capture_output=True, text=True)
    assert result.returncode == 0, (directory, result.stderr[-1000:])
    assert f"accepted {row['R']} greedy prediction(s), 28 layers, 151936 candidates each" in result.stdout
    assert "verified 448 attention heads" in result.stderr and "verified 57 normalized" in result.stderr
    if "AKITA_CHECK_ORDER" in env:
        groups = {"batched":3, "single":5, "late":4, "lateall":6,"joined":6, "split":4, "wide":4, "wideall":6, "linear":4, "linearall":6, "cut":4, "cutall":6, "window":4, "windowall":6, "compact":4, "compactall":6, "stage":4, "stageall":6, "scores":4, "scoresall":6, "paired":4, "chunked":4}[name]
        assert f"rejected point, evaluation and order for each of {groups} groups" in result.stderr
        print("checked point, value and order for",groups,"groups", flush=True)
    print(name, row["case"], row["T"], row["R"], "accepted", flush=True)
    return [name, row["case"], row["T"], row["R"], "accepted", *[sha(directory / f) for f in fixed], *([] if len(fixed)==5 else [""])]


def main():
    exe, base = (Path(p).resolve() for p in sys.argv[1:3])
    results = Path(__file__).resolve().parents[2] / "results"
    export = len(sys.argv) == 4 and sys.argv[3] == "export"
    records = []
    paths = {}
    for name, cases in EXAMPLES.items():
        src = base if name == "causal" else base / "short-label"
        with (results / name / "compare.csv").open() as f:
            rows = {row["case"]: row for row in csv.DictReader(f)}
        assert cases <= rows.keys()
        for case in sorted(rows if export else cases):
            directory = (src / case / "public" if export else base / name / case / "public")
            record = verify(exe, directory, rows[case], name)
            if name == "interval" and export and (base / case / "public").exists():
                other = base / case / "public"
                for file in ["bits", "request", "model", "registered", "state", "hints",
                             *[p.name for p in directory.glob("*.akita")]]:
                    assert sha(other / file) == sha(directory / file), (case, file)
                assert (other / "qa").read_bytes()[-256:] == (directory / "qa").read_bytes()[-256:]
            records.append(record)
            if case in cases:
                paths[f"{name}/{case}/public"] = directory
    table = results / "interval" / "portable.csv"
    if export:
        with table.open("x") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow("scheme case T R result model_sha256 registered_sha256 joint_sha256 state_plan_sha256 qa_plan_sha256".split())
            writer.writerows(records)
        target = table.with_name("public.tar.xz")
        with tarfile.open(target, "x:xz", preset=3) as tar:
            for prefix, d in paths.items():
                for p in sorted(d.iterdir()):
                    info = tarfile.TarInfo(f"{prefix}/{p.name}")
                    info.size = p.stat().st_size
                    with p.open("rb") as src:
                        tar.addfile(info, src)
        print(target.name, target.stat().st_size, sha(target))
    else:
        with table.open() as f:
            header, *expected = csv.reader(f)
        assert records == [row for row in expected if row[1] in EXAMPLES[row[0]]]


if __name__ == "__main__":
    main()
