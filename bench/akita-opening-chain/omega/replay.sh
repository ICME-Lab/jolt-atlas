#!/usr/bin/env bash
# Only mount the public statement, the local verifier and that verifier's own answer and proof.
set -euo pipefail
d=$(cd "$1" && pwd)
id=$2
[[ $id =~ ^[0-9a-f]{64}$ ]]
for side in native akita; do
    docker run --rm -i --network none --platform linux/amd64 --user "$(id -u):$(id -g)" \
      --entrypoint bash -v "$d/config:/case/config:ro" -v "$d/ivk:/case/ivk:ro" \
      -v "$d/example.req:/case/example.req:ro" -v "$d/$side:/case/response:ro" \
      -w /case -e RAYON_NUM_THREADS=1 nvidia/cuda:13.3.0-devel-ubuntu24.04 -s "$id" "$side" <<'IN'
set -euo pipefail
tokens=$(( $(wc -c < example.req) / 4 - 2 ))
read -r first end < <(tail -c 8 example.req | od -An -tu4)
((first < end && end == tokens))
claim=exact-match
if ((first + 1 == end)); then claim=next-token; fi
./response/cp_verify config ivk example.req response/output.y response/output.proof -id "$1" -j 2 | tee /tmp/result
grep -qx YES /tmp/result
grep -q "status=0 claim=$claim id=$1 " /tmp/result
grep -q " r=$first e=$end T=$tokens " /tmp/result
grep -q ' y=yes policy=exact-match ' /tmp/result
if [[ $2 == akita ]]; then grep -q 'protocol=akita-omega-v1 overall-bits=unassessed' /tmp/result; fi
IN
done
cmp "$d/native/output.y" "$d/akita/output.y"
echo "Identical verified token"
od -An -tu4 "$d/akita/output.y"
