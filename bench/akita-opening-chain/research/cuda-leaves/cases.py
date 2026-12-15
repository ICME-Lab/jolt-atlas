"""Make public inputs from scratch. Only inputs and the session prefix go to the GPU."""
import csv
import json
from pathlib import Path
import struct
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"warp-grid"))
from arithmetic import E, encode, setup

root=Path(sys.argv[1]).resolve()
kind=sys.argv[2]
small=[(13,1,0),(14,2,1),(15,4,2),(13,1,3),(14,1,0x12345),(15,2,0x7654321),
       (15,4,0xdeadbeef),(16,1,0xabc123)]
large=[(n,g,0xa17a0000+n*8+g) for n,g in [(22,4),(23,4),(24,4),(27,2),(27,4),(28,1)]]
verify=kind in ("control","check")
cases=small if kind in ("small","control") else small+large
assert kind in ("small","control","all","check")
statements=[]
subprocess.run([root/"check","cuda-level","prefix",root],check=True)
if kind=="check":
    result=Path(sys.argv[3])
    actual=list(csv.DictReader((result/"checks.csv").open()))
    assert len(actual)==len(cases)
report=[]
for i,(n,g,salt) in enumerate(cases):
    d=root/f"case-{i:02d}"
    d.mkdir(exist_ok=True)
    old,new,z=setup(n,g,salt)
    if salt<4:
        old[3]=E(salt&1)
    header=struct.pack("<QQQ",n,g,salt)+encode(old+z)
    cmd=[root/"check","cuda-level"]
    if not (d/"ordinary").exists() or not (d/"reader").exists():
        assert not verify
        (d/"statement").write_bytes(header+bytes(32))
        subprocess.run(cmd+["prepare",d],check=True)
    statement=(d/"statement").read_bytes()
    assert statement[:-32]==header
    assert (d/"ordinary").stat().st_size==16*(2*n-1)
    assert (d/"reader").stat().st_size==16*(n+1)
    statements.append(statement.hex())
    if verify:
        if kind=="control":
            (d/"cuda").write_bytes((d/"ordinary").read_bytes())
            (d/"device").write_bytes((d/"reader").read_bytes())
        else:
            row=actual[i]
            assert tuple(int(row[k]) for k in ("depth","shifts","salt"))==(n,g,salt)
            (d/"cuda").write_bytes(bytes.fromhex(row["proof"]))
            (d/"device").write_bytes(bytes.fromhex(row["receipt"]))
        line=subprocess.check_output(cmd+["check",d],text=True).strip()
        report.append(line)
        print(line,flush=True)
    else:
        print(i,n,g,salt,(d/"ordinary").stat().st_size,flush=True)

config={"prefix":(root/"prefix.bin").read_bytes().hex(),"cases":statements}
if not verify:
    (root/"cases.json").write_text(json.dumps(config,indent=2)+"\n")
if kind=="check":
    assert config==json.loads((result/"cases.json").read_text())
    (result/"verification.csv").write_text("depth,shifts,salt,proof_B,draws,rejected,ordered_reads,external_header\n"+"\n".join(report)+"\n")
