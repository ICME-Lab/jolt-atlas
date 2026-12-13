#!/usr/bin/env bash
# No GPU, network, model weights, secret key or other request is mounted.
set -euo pipefail
d=$(cd "$1" && pwd)
id=$2
[[ $id =~ ^[0-9a-f]{64}$ ]]
docker run --rm -i --network none --platform linux/amd64 --user "$(id -u):$(id -g)" \
  --entrypoint bash -v "$d:/case:ro" -w /case -e RAYON_NUM_THREADS=1 \
  nvidia/cuda:13.3.0-devel-ubuntu24.04 -s "$id" <<'IN'
set -euo pipefail
tokens=$(( $(wc -c < example.req) / 4 - 2 ))
read -r first end < <(tail -c 8 example.req | od -An -tu4)
((first < end && end == tokens))
claim=exact-match
if ((first + 1 == end)); then claim=next-token; fi
for side in native akita; do
    "./$side/cp_verify" config ivk example.req "$side/output.y" "$side/output.proof" -id "$1" -j 2 | tee /tmp/result
    grep -qx YES /tmp/result
    grep -q "status=0 claim=$claim id=$1 " /tmp/result
    grep -q " r=$first e=$end T=$tokens " /tmp/result
    grep -q ' y=yes policy=exact-match ' /tmp/result
    if [[ $side == akita ]]; then grep -q 'protocol=akita-omega-v1' /tmp/result; fi
done
cmp native/output.y akita/output.y
echo "Identical verified token"
od -An -tu4 akita/output.y
IN
