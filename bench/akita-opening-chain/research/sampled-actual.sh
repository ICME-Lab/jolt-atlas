#!/bin/sh
# Run after sampled-published.sh. This experiment has a direct public matrix
# oracle in place of Akita. It is independent of the archived CUDA packets.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
a=$(cd ../../cuda/qwen/build/akita-grouped && pwd)
flash=$(cd "$1" && pwd)
cd "$2"
c++ -std=c++17 -O3 -I"$a" "$here/sampled-data.cpp" -o oracle
c++ -std=c++17 -O3 -DBLK_FIELD=2 -I"$a" -I"$flash/blocks" "$here/sampled-actual.cpp" -o actual
./oracle model
python3 - <<'PY'
from pathlib import Path
from hashlib import sha256
Path("model-id").write_bytes(sha256(Path("cycles").read_bytes()).digest())
Path("input-id").write_bytes(sha256(Path("weights").read_bytes()+Path("model-id").read_bytes()).digest())
PY
./actual
python3 - "$here" <<'PY'
from pathlib import Path
import runpy,sys
a=runpy.run_path(sys.argv[1]+"/sampled-paired.py")
req=a["pair"](0,13)+Path("digest").read_bytes()
seal=a["sha"](a["header"](1)+a["api"]["inclusion"](0,req,b""))
Path("columns").write_bytes(a["selected"](seal)[0])
print("input digest",Path("input-id").read_bytes().hex(),"probe seed",seal.hex())
PY
./actual repeat
