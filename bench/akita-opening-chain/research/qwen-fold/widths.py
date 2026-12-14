"""Create reference proofs for the fixed-policy crossover on the original two inputs."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

gpu, keys, plans, out, jp, en = map(lambda x: Path(x).resolve(), sys.argv[1:])
out.mkdir()
base = {k:v for k,v in os.environ.items() if not k.startswith("AKITA_")}
base.update(AKITA_KEYS=str(keys), AKITA_RESIDENT="1", AKITA_WEIGHT_FOLD="check", AKITA_DIGIT_FOLD="check",
            AKITA_PARTIALS="check", AKITA_LOW="metal", AKITA_GATE="metal", AKITA_BASIS="check",
            AKITA_ROW_SPLIT="7", AKITA_DIGIT_DEPTH="7", RAYON_NUM_THREADS="4", RUST_MIN_STACK="67108864")
for variant in ["3", "4", "5", "6", "tail5", "tail6"]:
    b = 3 if variant.startswith("tail") else int(variant)
    root = out / variant
    env = dict(base, AKITA_OPENING=variant)
    for name, source in [("jp",jp), ("en",en), ("duo",jp)]:
        d = root/name
        d.mkdir(parents=True)
        joint = name == "duo"
        n = 2 if joint else 1
        plan = f"opening-3-{variant[-1]}-{n}.akita" if b == 3 else f"rebuilt-{b}-{n}.akita"
        shutil.copyfile(plans/plan, d/("bundle.akita" if joint else "joint.akita"))
        shutil.copyfile(plans/f"producer-w-{b}.akita", d/"matrix.akita")
        shutil.copyfile(source/"model", d/"model")
        if name == "jp" and b > 3:
            subprocess.run([gpu,"register","six"],env=env,cwd=d,check=True)
        else:
            shutil.copyfile((jp if b==3 else root/"jp")/"registered", d/"registered")
        if joint:
            shutil.copyfile(plans/f"producer-d-{b}.akita", d/"digit.akita")
        else:
            for f in ["digits.i8","hints","request"]:
                os.link(source/f, d/f)
    subprocess.run([gpu,"prove","six","request",root/"en"],cwd=root/"jp",env=env,check=True)
    subprocess.run([gpu,"prove","duo",root/"jp",root/"en"],cwd=root/"duo",env=env,check=True)
