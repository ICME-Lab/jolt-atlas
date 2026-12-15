#!/bin/sh
set -eu
cd "$(dirname "$0")"
out=$1
test -s "$out/device/prefix.bin"
sh ../cuda-duplex/build.sh "$out/device"
SOURCE=../count-descent/count.cu sh ../warp-grid/build.sh "$out/device"
sed '/^def save/,$d' ../cuda-duplex/driver.py >"$out/device/common.py"
cp ../device-tags/cases.py driver.py corpus.py "$out/device/"
python3 - "$out" <<'PY'
from pathlib import Path
import sys, tarfile
out=Path(sys.argv[1])
with tarfile.open(out/'bundle.tar','w:gz') as tar:
    for f in 'grid.ptx prefix.bin cases.py corpus.py driver.py common.py arithmetic.py cuda_api.py'.split():
        if f.endswith('.py'): compile((out/'device'/f).read_bytes(),f,'exec')
        tar.add(out/'device'/f,f)
PY
