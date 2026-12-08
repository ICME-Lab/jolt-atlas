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
    parser.add_argument("--target-dir", type=Path)
    proof_mode = parser.add_mutually_exclusive_group()
    proof_mode.add_argument("--verify-opening", type=Path, metavar="PROOF")
    proof_mode.add_argument("--write-opening-reference", type=Path, metavar="PROOF")
    proof_mode.add_argument("--write-opening-case", type=Path, metavar="CASE")
    proof_mode.add_argument("--write-opening-layout", type=Path, metavar="LAYOUT")
    parser.add_argument("--variables", type=int, default=21)
    parser.add_argument("--onehot", action="store_true", help="use the upstream fp64 onehot schedule")
    parser.add_argument("--matched-dense", action="store_true",
                        help="use the direct dense schedule and the same indicator table as --onehot")
    args = parser.parse_args()
    if args.onehot and args.matched_dense:
        parser.error("choose --onehot or --matched-dense")
    root = args.akita.resolve()
    actual = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if actual != REVISION:
        parser.error(f"Expected Akita {REVISION}, found {actual}")
    files = ("oracle.akcommit", "workload.akcommit", "binding.akcommit")
    output = args.output.resolve()
    opening = args.verify_opening or args.write_opening_reference or args.write_opening_case
    layout = args.write_opening_layout
    if not (opening or layout):
        output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as task:
        project = Path(task)
        (project / "src").mkdir()
        source = Path(__file__).with_name("opening-oracle.rs") if opening else Path(__file__).with_suffix(".rs")
        if layout:
            source = source.with_name("opening-layout.rs")
        shutil.copyfile(source, project / "src/main.rs")
        crates = ["akita-config", "akita-params", "akita-types", "akita-cpu-backend", "akita-pcs"]
        if opening or layout:
            crates.remove("akita-pcs")
        if opening:
            crates.extend(["akita-prover", "akita-verifier", "akita-serialization"])
        if layout:
            crates.append("akita-serialization")
        deps = "\n".join(f'{name} = {{ path = {json.dumps(str(root / "crates" / name))} }}' for name in crates)
        if opening or layout:
            deps += f'\nakita-pcs = {{ path = {json.dumps(str(root / "crates/akita-pcs"))}, features = ["cuda-sumcheck-no-pow"] }}'
        (project / "Cargo.toml").write_text(f"""[package]
name = "akita-cuda-commitment-fixture"
version = "0.1.0"
edition = "2024"

[dependencies]
{deps}
akita-transcript = {{ path = {json.dumps(str(root / "crates/akita-transcript"))}, features = ["prover"] }}
jolt-transcript = {{ git = "https://github.com/a16z/jolt", rev = "{JOLT}", features = ["prover-grinding"] }}
spongefish = {{ version = "=0.8.0", default-features = false }}
jolt-field = {{ git = "https://github.com/a16z/jolt", rev = "{JOLT}", default-features = false }}
""")
        staged = [project / filename for filename in files]
        arguments = [str(path) for path in staged]
        if opening:
            mode = "verify" if args.verify_opening else "case" if args.write_opening_case else "reference"
            arguments = [str(opening.resolve()), mode, str(args.variables)]
        if layout:
            arguments = [str(layout.resolve()), str(args.variables)]
        if args.onehot or args.matched_dense:
            if not (opening or layout):
                parser.error("select an opening fixture or layout action")
            arguments.append("onehot" if args.onehot else "matched-dense")
        command = ["cargo", f"+{args.toolchain}", "run", "--quiet"]
        if opening:
            command.append("--release")
        subprocess.run([
            *command, "--manifest-path", str(project / "Cargo.toml"),
            "--target-dir", str((args.target_dir or root / "target").resolve()), "--", str(root), *arguments,
        ], check=True)
        if not (opening or layout):
            for path in staged:
                shutil.copyfile(path, output / path.name)


if __name__ == "__main__":
    main()
