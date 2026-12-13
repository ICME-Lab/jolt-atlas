#!/usr/bin/env bash
# Run in the prepared public Maverick package. Both the input and output are public.
set -euo pipefail
umask 077
tokens=$1
kind=${3:-next-token}
id=c7982f8a090b5e47c2f04e3b10bda65600d53322480cdd8f3ded328529271f46
root=$(pwd -P)
[[ $(cat "$root/model/ID") == "$id" ]]
mkdir "$2"
d=$(cd "$2" && pwd -P)
mkdir "$d/in" "$d/home" "$d/tmp"
export HOME="$d/home" TMPDIR="$d/tmp" OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
if [[ $kind == reply ]]; then
    # Let the decoder process exit and release all weights before starting the prover.
    python3 -B "$root/decoder/decode.py" "$tokens" "$d" > "$d/generation.json" 2> "$d/decode.log"
    p=$(( $(wc -c < "$tokens") / 4 ))
    e=$(( p + $(wc -c < "$d/reply.bin") / 4 - 1 ))
    claim=exact-match
    cover="r=$((p-1)) e=$e T=1024 tokens=$p..$e y=no"
    opts=()
    y="$d/zero.y"
    printf '\0\0\0\0' > "$y"
else
    [[ $kind == next-token && $(wc -c < "$tokens") -eq 4096 ]]
    python3 "$root/make_request.py" "$root/model/config/policy.txt" "$d/in/query.req" "$tokens"
    claim=next-token
    cover="r=1023 e=1024 T=1024 tokens=none y=yes"
    opts=(-next-token)
    y="$d/out/query.y"
fi
"$root/akita/cp_prove" -isk "$root/model/isk" -public-weights "$root/public-seed.bin" \
    -in "$d/in" -out "$d/out" -in-step 1 -memory lean > "$d/prove.log" 2>&1
if [[ $kind == reply ]]; then cmp "$y" "$d/out/query.y"; fi
"$root/akita/cp_verify" "$root/model/config" "$root/model/ivk" \
    "$d/in/query.req" "$y" "$d/out/query.proof" -id "$id" "${opts[@]}" -j 2 \
    > "$d/verify.log" 2>&1
grep -qx YES "$d/verify.log"
grep -Fq "status=0 claim=$claim id=$id protocol=akita-omega-v1 overall-bits=unassessed " "$d/verify.log"
grep -Fq " $cover policy=exact-match " "$d/verify.log"
grep -E '^result-v1 |^YES$' "$d/verify.log"
if [[ $kind == reply ]]; then cat "$d/generation.json"; else od -An -tu4 "$y"; fi
