"""Package only the public sources, pinned executables and registered synthetic model."""

import hashlib, sys, tarfile, shutil
from pathlib import Path as P

here = P(__file__).resolve().parent
base = here.parent.parent
omega = base / "results/omega"
bundle, src, work, dest, exe = map(P, sys.argv[1:])
dst = dest / "trial"
dst.mkdir(parents=True)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


assert sha(bundle) == (omega / "package.sha256").read_text().split()[0]
check = {
    name: h
    for h, name in (
        r.split() for r in (omega / "executed.sha256").read_text().splitlines()
    )
}
names = ["public-seed.bin", "native/cp_prove", "native/cp_verify", "native/cp_commit"]
names.extend("kits/small/" + s for s in ["policy.txt", "KL.bin", "layout.txt"])
with tarfile.open(bundle) as ar:
    for f in names:
        to = dst / f.replace("kits/small/", "kit/")
        to.parent.mkdir(exist_ok=True)
        to.write_bytes(ar.extractfile("./" + f).read())
        assert sha(to) == check[f]
        to.chmod(0o700 if f.startswith("native/") else 0o600)
for x in ["model.py", "layout.py", "client.py", "gpu.py"]:
    shutil.copyfile(here / x, dst / x)
(dest / "trial/integer_model").mkdir()
for f in (src / "integer_model").glob("*.py"):
    shutil.copyfile(f, dst / "integer_model" / f.name)
shutil.copyfile(base / "results/roomy/manifest.json", dst / "manifest.json")
shutil.copyfile(exe, dst / "roomy")
(dst / "roomy").chmod(0o700)
for d in ["keys", "public"]:
    (dst / d).mkdir()
    for f in ["joint.akita", "registered"] + (
        ["matrix.akita", "matrix.i16"] if d == "keys" else []
    ):
        shutil.copyfile(work / d / f, dst / d / f)
for name in ["roomy", "example", "constant", "new", "full"]:
    a = dst / "inputs" / name
    a.mkdir(parents=True)
    for f in ["request", "answer"]:
        shutil.copyfile(work / "cases" / name / f, a / f)
# Extract the existing memory sampler and spool naming functions without its CLI.
old = (base / "omega/compare.py").read_text()
probes = (
    old[: old.index("root = Q.cwd()")]
    + old[old.index("def sha(path)") : old.index("def run(name, cmd")]
)
(dst / "probe.py").write_text(probes)
for f in dst.rglob("*.py"):
    compile(f.read_text(), f.name, "exec")
files = [f for f in sorted(dst.rglob("*")) if f.is_file()]
(dst / "inputs.sha256").write_text(
    "".join(f"{sha(f)}  {f.relative_to(dst)}\n" for f in files)
)
path = dest / "trial.tar.gz"
with tarfile.open(path, "w:gz", compresslevel=2) as out:
    out.add(dst, "trial")
print(len(files), path.stat().st_size, sha(path))
