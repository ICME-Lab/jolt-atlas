"""Check fresh packets and export just the files that replace interval examples."""
import csv
from pathlib import Path
import sys
import tarfile

from portable import FILES, sha, verify

exe, root, out = (Path(arg).resolve() for arg in sys.argv[1:4])
scheme = sys.argv[4]
assert scheme in ("weighted", "linked", "grouped", "rows", "selected", "counts", "slots", "packed", "reciprocals", "batched", "single", "late","lateall","joined","split","wide","wideall","linear","linearall","cut","cutall","window","windowall","compact","compactall","stage","stageall","scores","scoresall","paired","chunked")
cases = {"p54", "p54-jp", "p1001"}
if scheme in ("linked", "grouped", "rows", "selected", "counts", "slots", "packed", "reciprocals", "batched", "single", "late","lateall","joined","split","wide","wideall","linear","linearall","cut","cutall","window","windowall","compact","compactall","stage","stageall","scores","scoresall","paired","chunked"):
    cases.add("wiki00")
export = sys.argv[5:] == ["export"]
with (out / "compare.csv").open() as src:
    rows = {r["case"]: r for r in csv.DictReader(src)}
assert cases <= rows.keys()
records = []
replace = {}
for name in sorted(rows if export else cases):
    here = root / scheme / name / "public"
    base = root / "short-label" / name / "public" if export else root / "interval" / name / "public"
    records.append(verify(exe, here, rows[name], scheme))
    changed = {p.name for p in here.iterdir() if p.read_bytes() != (base / p.name).read_bytes()}
    common = {"bits"} if scheme in ("rows", "selected", "counts", "slots", "packed", "reciprocals", "batched", "single", "late","lateall","joined","split","wide","wideall","linear","linearall","cut","cutall","window","windowall","compact","compactall","stage","stageall","scores","scoresall","paired","chunked") else {"state", "qa", "bits"}
    if scheme in ("linked", "grouped", "rows", "selected", "counts", "slots", "packed", "reciprocals", "batched", "single", "late","lateall","joined","split","wide","wideall","linear","linearall","cut","cutall","window","windowall","compact","compactall","stage","stageall","scores","scoresall","paired","chunked") and rows[name]["panel"] != "cover":
        assert (base / "hints").read_bytes()[int(rows[name]["T"]) * 2048:] == (here / "hints").read_bytes()
    else:
        common.add("hints")
    expected = set(FILES) - common
    if scheme in ("rows", "selected", "counts", "slots", "packed", "reciprocals", "batched", "single", "late","lateall","joined","split","wide","wideall","linear","linearall","cut","cutall","window","windowall","compact","compactall","stage","stageall","scores","scoresall","paired","chunked"):
        n = {"54": 16, "216": 18}.get(rows[name]["panel"], 20)
        expected.add(f"state-{n}.akita")
    if scheme in ("batched","single","late","lateall","joined","split","wide","wideall","linear","linearall","cut","cutall","window","windowall","compact","compactall","stage","stageall","scores","scoresall","paired","chunked"):
        removed = {"qa-opening", f"qa-{n-1}.akita"}
        if scheme in ("single","lateall","joined","wideall","linearall","cutall","windowall","compactall","stageall","scoresall"):
            removed.add("opening")
        assert {f.name for f in base.iterdir()} - {f.name for f in here.iterdir()} == removed
        expected -= removed
    assert changed == expected, (name, changed ^ expected)
    if name in cases:
        for f in sorted(changed):
            replace[f"{scheme}/{name}/public/{f}"] = here / f

table = out / "portable.csv"
target = out / "delta.tar.xz"
if export:
    with table.open("x") as dst:
        writer = csv.writer(dst, lineterminator="\n")
        writer.writerow("scheme case T R result model_sha256 registered_sha256 joint_sha256 state_plan_sha256 qa_plan_sha256".split())
        writer.writerows(records)
    with tarfile.open(target, "x:xz", preset=3) as tar:
        for path, f in replace.items():
            info = tarfile.TarInfo(path)
            info.size = f.stat().st_size
            with f.open("rb") as src:
                tar.addfile(info, src)
else:
    with table.open() as src:
        header, *expected = csv.reader(src)
    assert records == [r for r in expected if r[1] in cases]
    with tarfile.open(target) as tar:
        assert list(replace) == tar.getnames()
print(scheme, target.name, target.stat().st_size, sha(target))
