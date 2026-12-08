#!/usr/bin/env python3
"""Export the CPU oracle and B300 workload from a pinned Akita checkout."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


REVISION = "b2a2506e0f3b4f86321106d253c4a8521c434e99"
JOLT = "25d87ba68bde9f4a85ac986f5487b2e7b7db2699"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("akita", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--toolchain", default="1.99.1")
    args = parser.parse_args()
    root = args.akita.resolve()
    actual = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if actual != REVISION:
        parser.error(f"Expected Akita {REVISION}, found {actual}")
    files = ("oracle.akcommit", "workload.akcommit", "binding.akcommit")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as task:
        project = Path(task)
        (project / "src").mkdir()
        shutil.copyfile(Path(__file__).with_suffix(".rs"), project / "src/main.rs")
        crates = ["akita-config", "akita-params", "akita-types", "akita-cpu-backend", "akita-pcs"]
        deps = "\n".join(f'{name} = {{ path = {json.dumps(str(root / "crates" / name))} }}' for name in crates)
        (project / "Cargo.toml").write_text(f"""[package]
name = "akita-cuda-commitment-fixture"
version = "0.1.0"
edition = "2024"

[dependencies]
{deps}
akita-transcript = {{ path = {json.dumps(str(root / "crates/akita-transcript"))}, features = ["prover"] }}
jolt-transcript = {{ git = "https://github.com/a16z/jolt", rev = "{JOLT}", features = ["prover-grinding"] }}
jolt-field = {{ git = "https://github.com/a16z/jolt", rev = "{JOLT}", default-features = false }}
""")
        staged = [project / filename for filename in files]
        subprocess.run([
            "cargo", f"+{args.toolchain}", "run", "--quiet",
            "--manifest-path", str(project / "Cargo.toml"),
            "--target-dir", str(root / "target"), "--", str(root),
            *(str(path) for path in staged),
        ], check=True)
        for path in staged:
            shutil.copyfile(path, output / path.name)


if __name__ == "__main__":
    main()
