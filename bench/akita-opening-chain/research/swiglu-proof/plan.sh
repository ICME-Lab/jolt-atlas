#!/usr/bin/env bash
# Generate an early group of one or four columns, and one signed late column.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=$2
bits=$3
source <(sed '/^python3 /,$d;s/common-layout/swiglu-layout/g;s/let \[n,m\]/let [n,m,k]/;s/"pair",20/"pair",k/' "$here/../common-layout/plan.sh")
python3 -Bu - "$CARGO_TARGET_DIR/release/swiglu-layout" "$here/../../results/swiglu-proof" "$work" "$bits" <<'PY'
from pathlib import Path
import csv,hashlib,subprocess,sys
binary,out,work=map(Path,sys.argv[1:4])
k=int(sys.argv[4])
assert 19<=k<=23
rows=[]
for n in (24,23,25):
    for label,m,limbs in [('virtual',1,3),('activation',4,1)]:
        dest=work/f'{n}-{label}-{k}'
        dest.mkdir(exist_ok=True)
        log=dest/'plan'
        if not log.exists():
            proc=subprocess.run([binary,str(n),str(m),str(k+limbs)],cwd=dest,capture_output=True,text=True)
            assert proc.returncode==0,proc.stderr
            log.write_text(proc.stdout)
        fields='stage groups n columns digits partial packed images z root recursive setup commit payload catalog geometry'.split()
        for line in log.read_text().strip().splitlines():
            data=dict(zip(fields,line.split(','),strict=True))
            blob=(dest/(data['stage']+'.akita')).read_bytes()
            assert len(blob)==int(data['catalog'])
            rows.append(dict(height=n-15,mode=label,dictionary=k,early=n,width=m,late=k+limbs,
                            sha256=hashlib.sha256(blob).hexdigest(),**data))
        assert int(rows[-1]['n'])==k+limbs and rows[-1]['stage']=='pair'
        print(n,label,k,rows[-1]['digits'],rows[-1]['payload'],flush=True)
        with (out/f'plans-{k}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
assert len(rows)==12
PY
