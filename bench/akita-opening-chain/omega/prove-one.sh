#!/usr/bin/env bash
# Run in the prepared public Maverick package. Both the input and output are public.
set -euo pipefail
umask 077
tokens=$1
[[ $(wc -c < "$tokens") -eq 4096 ]]
id=c7982f8a090b5e47c2f04e3b10bda65600d53322480cdd8f3ded328529271f46
root=$(pwd -P)
[[ $(cat "$root/model/ID") == "$id" ]]
mkdir "$2"
d=$(cd "$2" && pwd -P)
mkdir "$d/in" "$d/home" "$d/tmp"
export HOME="$d/home" TMPDIR="$d/tmp" OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
python3 "$root/make_request.py" "$root/model/config/policy.txt" "$d/in/query.req" "$tokens"
"$root/akita/cp_prove" -isk "$root/model/isk" -public-weights "$root/public-seed.bin" \
    -in "$d/in" -out "$d/out" -in-step 1 -memory lean > "$d/prove.log" 2>&1
"$root/akita/cp_verify" "$root/model/config" "$root/model/ivk" \
    "$d/in/query.req" "$d/out/query.y" "$d/out/query.proof" -id "$id" -next-token -j 2 \
    > "$d/verify.log" 2>&1
grep -qx YES "$d/verify.log"
grep -q "status=0 claim=next-token id=$id protocol=akita-omega-v1 overall-bits=unassessed " "$d/verify.log"
grep -q ' r=1023 e=1024 T=1024 tokens=none y=yes policy=exact-match ' "$d/verify.log"
grep -E '^result-v1 |^YES$' "$d/verify.log"
od -An -tu4 "$d/out/query.y"
