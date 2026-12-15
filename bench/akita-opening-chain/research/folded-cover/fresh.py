"""Recompute commitments and transcripts for false claims, plus an honest stream control."""
import csv
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

exe, root, case, result = [Path(x).resolve() for x in sys.argv[1:5]]
src = case / "public"
env = {k: v for k, v in os.environ.items() if not k.startswith("AKITA_")}
env.update(
    RAYON_NUM_THREADS="4", RUST_MIN_STACK="67108864", VECLIB_MAXIMUM_THREADS="4",
    AKITA_PANELS="cover", AKITA_KEYS=str(root / "keys"), AKITA_BASIS="shared",
    AKITA_RESIDENT="1", AKITA_WEIGHT_FOLD="short", AKITA_DIGIT_FOLD="packed",
    AKITA_PARTIALS="reuse", AKITA_ROW_SPLIT="7", AKITA_DIGIT_DEPTH="7",
    AKITA_LOW="metal", AKITA_GATE="metal", AKITA_ATTN="metal",
    AKITA_ALGEBRA="both", AKITA_BINS="wide", AKITA_PHASES="1",
    AKITA_QA="scoresall", AKITA_COVER="folded", AKITA_STATE="1",
    AKITA_INNER="probe", AKITA_GRID="both", AKITA_HOLD="full", AKITA_PAIR_LEVEL="resume")
p,r,*tokens = struct.unpack("<II1025I",(src/"request").read_bytes())
labels = tokens[p:]
known = sorted(set(tokens[:-1]))
evidence = (src/"hints").read_bytes()
owner = struct.unpack_from("<1001H",evidence)
rest = [i for i,j in enumerate(owner) if i != j]
roots = [i for i,j in enumerate(owner) if i == j]
needed = sorted(set(rest) | {owner[i] for i in rest})
assert len(evidence)==6*r+8*(len(needed)+len(rest))
result.mkdir(parents=True,exist_ok=True)
with TemporaryDirectory(dir=case) as name, (result/"fresh.csv").open("x") as log:
    out = csv.writer(log, lineterminator="\n")
    out.writerow(["change","offset","digit_commit","new_transcript","outcome","identical"])
    d = Path(name)
    src_files = ["joint.akita","request","model","registered","state-20.akita"]
    for k in src_files:
        shutil.copyfile(src/k,d/k)
    shutil.copyfile(root/"pmax/matrix.akita",d/"matrix.akita")
    for w in (root/"p54").glob("w??.i16"):
        (d/w.name).symlink_to(w)
    packed = d/"input.bin"
    shutil.copyfile(case/"input.bin",packed)
    start = packed.stat().st_size-len(evidence)
    with packed.open("rb") as f:
        f.seek(start)
        assert f.read() == evidence
    def attempt(label, pos, expected):
        print("starting",label,flush=True)
        with packed.open("rb") as f:
            job = subprocess.run([exe,"stream","six","request"], stdin=f, cwd=d,
                                 env=env, text=True, capture_output=True, timeout=360)
        end = job.stderr.strip().splitlines()[-1]
        assert "phase,commit_digits," in job.stderr and "phase,bind," in job.stderr, (label,job.stderr[-1100:])
        written = sorted(k.name for k in src.iterdir() if k.name not in src_files and (d/k.name).exists())
        if expected is not None:
            assert job.returncode==1 and expected in end and not written, (label,written,end,job.stderr[-1100:])
        else:
            assert job.returncode==0 and len(written)==8, (written,job.stderr[-1100:])
            for k in written:
                assert (d/k).read_bytes()==(src/k).read_bytes(), k
        out.writerow([label,pos,1,1,expected or "accept",len(written)])
        log.flush()
        print(label,expected or "identical honest packet",flush=True)
    def patch(label, pos, data, why, file=packed):
        with file.open("r+b") as f:
            f.seek(pos)
            orig = f.read(len(data))
            assert len(orig)==len(data) and data!=orig
            f.seek(pos)
            f.write(data)
            f.flush()
            try:
                attempt(label,pos,why)
            finally:
                f.seek(pos)
                f.write(orig)
                f.flush()
    def digit(label, plane, word):
        bit = (plane*1024+word)*3
        with packed.open("rb") as f:
            f.seek(bit//8)
            before = f.read(1)[0]
        patch(label,bit//8,bytes([before^(1<<(bit%8))]),"terminal identity")
    def word_change(label, offset, fmt, delta, why):
        v = struct.unpack_from(fmt,evidence,offset)[0]
        patch(label,start+offset,struct.pack(fmt,v+delta),why)
    gram = "exception or cover Gram product"
    i = rest[0]
    word_change("nonroot norm",6*r+8*needed.index(i),"<q",1,gram)
    word_change("owner product",6*r+8*len(needed),"<q",-1,gram)
    for label,idx in [("full winner",roots[0]),("short winner",i)]:
        pos = 2*r+4*idx
        score = struct.unpack_from("<i",evidence,pos)[0]
        # Make the rounded score identical. Only the exact equality should catch it.
        delta = -1 if (score+512)%1024==1023 else 1
        assert ((score+512)//1024)==((score+512+delta)//1024)
        word_change(label,pos,"<i",delta,"terminal identity")
    body = 28*42*1024
    c = len(roots)
    word = next(x for x in known if x != labels[roots[0]])
    digit("known full gap",body+9*(word//1024*c),word%1024)
    digit("known short gap",body+9*149*c,known.index(next(x for x in known if x!=labels[i])))
    j = max(x for x in range(151936) if x not in known)
    digit("unknown full gap",body+9*(j//1024*c+c-1),j%1024)
    patch("last label",4*(len(tokens)+1),struct.pack("<I",next(x for x in known if x!=tokens[-1])),
          "terminal identity", d/"request")
    attempt("honest",0,None)
