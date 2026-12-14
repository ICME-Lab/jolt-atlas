"""Compare existing compact Qwen traces to the panel verifier, without new model code.

Use fresh copies of the two source trees, each with its own generated manifest.
The segment copy needs the patched Akita, the panel copy uses upstream Akita.
"""
import csv
import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

segment, panel, checkpoint, root, output = (Path(p).resolve() for p in sys.argv[1:6])
export = Path(__file__).resolve().parents[2] / "qwen3_segment_input.py"
env = {k: v for k, v in os.environ.items() if not k.startswith("AKITA_")}
env.update(RAYON_NUM_THREADS="4", RUST_MIN_STACK="67108864")
probes = [("segment/qwen/circuit.rs", """        Ok(result)
    }

    pub(super) fn gated_silu(""", """
        if self.witness.is_some() {
            use std::io::Write;
            let mut sink = std::io::BufWriter::new(std::fs::OpenOptions::new()
                .append(true).create(true).open(std::env::var("QA_FILE")?)?);
            for col in [q, k, v, result.as_slice()] {
                for &cell in col {
                    sink.write_all(&i32::try_from(self.read(cell.into()))?.to_le_bytes())?;
                }
            }
            sink.flush()?;
        }"""),
          ("attention.rs", """    Ok(out)
}

#[cfg(test)]""", """
    use std::io::Write;
    let mut sink = std::io::BufWriter::new(std::fs::OpenOptions::new()
        .append(true).create(true).open(std::env::var("QA_FILE")?)?);
    for col in [&batch.q, &batch.k, &batch.v] {
        for &x in col.iter().flatten() {
            sink.write_all(&x.to_le_bytes())?;
        }
    }
    for &x in &out {
        sink.write_all(&i32::try_from(x)?.to_le_bytes())?;
    }
    sink.flush()?;""")]


def observe(tmp, source, target, probe):
    new = tmp / target
    new.mkdir()
    for path in ("Cargo.toml", "Cargo.lock"):
        shutil.copyfile(source / path, new / path)
    shutil.copytree(source / "src", new / "src")
    if target == "qwen3-layer":
        (new / "results").mkdir()
        shutil.copy(source / "results/qwen3-v16-schedule-1024.akita", new / "results")
    rel, before, code = probe
    src = new / "src" / rel
    text = src.read_text()
    assert text.count(before) == 1
    src.write_text(text.replace(before, code + "\n" + before))
    build = tmp / (target + "-build")
    subprocess.run(["cargo", "+1.99.1", "build", "--release", "--locked", "--bin", target,
                    "--jobs", "3"], cwd=new, env=dict(env, CARGO_TARGET_DIR=str(build)), check=True)
    return build / "release" / target


with TemporaryDirectory() as d:
    tmp = Path(d)
    old = observe(tmp, segment, "qwen3-layer", probes[0])
    new = observe(tmp, panel, "akita-fold-check", probes[1])
    with (output / "views.csv").open("x") as table:
        dst = csv.writer(table, lineterminator="\n")
        dst.writerow(["case", "layer", "tensor", "count", "segment_sha256", "panel_sha256"])
        for case in ("p54", "p216"):
            src = root / case
            request = (src / "request").read_bytes()
            p, r = struct.unpack_from("<II", request)
            tokens = struct.unpack(f"<{p+r}I", request[8:])[:-1]
            t = len(tokens)
            a, b = tmp / (case+"-segment"), tmp / (case+"-panel")
            subprocess.run([new, "verify", "six", "request"], cwd=src, check=True,
                           env=dict(env, QA_FILE=str(b), AKITA_PANELS=str(t),
                                    AKITA_BASIS="shared", AKITA_ATTN="host"))
            cmd = [sys.executable, export, checkpoint, "-", "--compact-nonlinear", "--layers", "28"]
            with subprocess.Popen(cmd+list(map(str, tokens)), stdout=subprocess.PIPE) as child:
                subprocess.run([old, "--trace-chain", "28"], stdin=child.stdout,
                               env=dict(env, QA_FILE=str(a)), check=True)
                assert child.wait() == 0
            with a.open("rb") as left, b.open("rb") as right:
                for j in range(28):
                    for key, width in zip(("q", "kx", "v", "o"), (2048, 1024, 1024, 2048)):
                        n = t * width
                        x, y = left.read(4*n), right.read(4*n)
                        assert len(x) == 4*n and x == y, (case, j, key)
                        dst.writerow([case, j, key, n, hashlib.sha256(x).hexdigest(), hashlib.sha256(y).hexdigest()])
                assert not left.read(1) and not right.read(1)
            table.flush()
            print(case, "matched all", t*28*6144, "integers", flush=True)
