#!/bin/bash
# Same sealed catalog driver. Increase the number of polynomials before rustfmt.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base="$here/../live-trace"
bash -c "$(sed '/^rustfmt/i\
sed "s/const M: usize = 194;/const M: usize = 200;/" "$w/src/bin/pool.rs" >"$w/new.rs"\
grep -q "const M: usize = 200;" "$w/new.rs"\
mv "$w/new.rs" "$w/src/bin/pool.rs"
' "$base/build.sh")" "$base/build.sh" "$1" "$2"
if [[ ! ${ZIG:-} ]];then
    sed -e 's/194/200/g' -e "s|here=Path(__file__).*|here=Path('$base')|" "$base/sparse.py" >"$2/sparse.py"
fi
