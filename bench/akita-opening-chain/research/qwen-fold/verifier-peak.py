"""Isolate verifier process footprints using only verifier inputs and no model weights."""
import csv
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

exe, output, jp, en = map(Path.resolve, map(Path, sys.argv[1:]))
with tempfile.TemporaryDirectory() as tmp, output.open("w") as f:
    root = Path(tmp)
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["trial", "order", "mode", "input", "rss_bytes", "peak_bytes"])
    for ref, lang in [(jp, "jp"), (en, "en")]:
        dest = root / lang
        dest.mkdir()
        for name in ["request", "model", "registered", "joint.akita", "hints", "bits", "reduction", "opening"]:
            shutil.copyfile(ref / name, dest / name)
    for trial in range(6):
        for k, mode in enumerate(["stock", "shared"][::1 if trial%2 == 0 else -1]):
            for lang in ["jp", "en"]:
                run = subprocess.run(["/usr/bin/time", "-l", exe, "verify", "six", "request"],
                                     cwd=root / lang, check=True, text=True, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, env=dict(os.environ, AKITA_BASIS=mode,
                                     RAYON_NUM_THREADS="4", RUST_MIN_STACK="67108864"))
                assert "two Akita groups" in run.stdout
                sizes = [int(re.search(r"(\d+)\s+" + s, run.stdout)[1]) for s in
                         ["maximum resident set size", "peak memory footprint"]]
                writer.writerow([trial, k, mode, lang, *sizes])
