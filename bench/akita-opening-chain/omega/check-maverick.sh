#!/usr/bin/env bash
# Check the published request with the local verifier, without trust in any program in the archive.
set -euo pipefail
verifier=$(cd "$1/package/akita" && pwd)/cp_verify
test -x "$verifier"
cd "$(dirname "$0")/../results/omega"
shasum -a 256 -c maverick.sha256
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
tar -xf maverick.tar.xz -C "$d"
# Pin the upstream anchors, the 1,024 formula tokens plus (1023, 1024), and the claimed token 197.
(cd "$d" && shasum -a 256 -c -) <<'INPUTS'
df29bd823d62431945c3124138ed52e1f677db9224c4196505a91663ac48ab1a  config/KL.bin
178d8814def56f88fae45f273c7f70152dac887ddc9075b6aca2f895c24c7c38  ivk/key.bin
e9dea311bb78bba70e6ec5db0196d5c4eba57498b0e8e4321d313025896c8dd0  ivk/leaf/0.bin
47ca8d71e4e564fafd918dc1113a0f0f16648e21d4e8e1fcb9b546037ad6556c  example.req
07dd57edb8ef184746f22a86c95ec63c3fe27f0ba7b28bc07b82244710dce234  output.y
INPUTS
id=c7982f8a090b5e47c2f04e3b10bda65600d53322480cdd8f3ded328529271f46
docker run --rm --network none --platform linux/amd64 --user "$(id -u):$(id -g)" \
    -v "$d:/case:ro" -v "$verifier:/cp_verify:ro" -w /case -e RAYON_NUM_THREADS=1 \
    ubuntu:24.04 /cp_verify config ivk example.req output.y output.proof -id "$id" -next-token -j 2 \
    | tee "$d/verdict"
grep -qx YES "$d/verdict"
grep -q "status=0 claim=next-token id=$id protocol=akita-omega-v1 overall-bits=unassessed " "$d/verdict"
grep -q "r=1023 e=1024 T=1024 tokens=none y=yes policy=exact-match " "$d/verdict"
od -An -tu4 "$d/output.y"
