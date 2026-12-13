#!/usr/bin/env bash
# The verifier and request belong to the client. The provider supplies only the answer and proof.
set -euo pipefail
[[ $# == 1 || $# == 2 || $# == 5 ]]
verifier=$(cd "$1/package/akita" && pwd)/cp_verify
test -x "$verifier"
mode=${2:-formula}
[[ $mode == formula || $mode == ja || $mode == reply ]]
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
if [[ $# == 5 ]]; then
    [[ $mode != formula ]]
    cp "$3" "$d/prompt.bin"
    cp "$4" "$d/answer.bin"
    cp "$5" "$d/output.proof"
fi
cd "$(dirname "$0")/../results/omega"
shasum -a 256 -c maverick.sha256
if [[ $mode == formula ]]; then
    tar -xf maverick.tar.xz -C "$d"
    (cd "$d" && shasum -a 256 -c -) <<'INPUTS'
47ca8d71e4e564fafd918dc1113a0f0f16648e21d4e8e1fcb9b546037ad6556c  example.req
07dd57edb8ef184746f22a86c95ec63c3fe27f0ba7b28bc07b82244710dce234  output.y
INPUTS
else
    tar -xf maverick.tar.xz -C "$d" config/{KL.bin,policy.txt,layout.txt} ivk/{key.bin,leaf/0.bin}
    if [[ $# == 2 ]]; then
        shasum -a 256 -c "$mode/response.sha256"
        if [[ $mode == ja ]]; then cp ja/tokens.bin "$d/prompt.bin"; else cp reply/prompt.bin "$d/prompt.bin"; fi
        cp "$mode"/{answer.bin,output.proof} "$d/"
    fi
    python3 - "$d" "$mode" <<'PY'
from pathlib import Path
import struct, sys

case = Path(sys.argv[1])
def ids(name):
    return [x for x, in struct.iter_unpack("<I", (case / name).read_bytes())]

prompt, answer = ids("prompt.bin"), ids("answer.bin")
p, n = len(prompt), len(answer)
if not p or not n or max(prompt + answer) >= 202048:
    raise SystemExit("Expected nonempty Maverick token sequences")
if sys.argv[2] == "ja":
    if (p, n) != (1024, 1):
        raise SystemExit("Expected one next token after 1024 inputs")
    words = prompt
    y = answer[0]
else:
    stops = {200001, 200007, 200008}
    limit = min(96, 1024 - p)
    if n > limit or stops.intersection(answer[:-1]) or (n < limit and answer[-1] not in stops):
        raise SystemExit("Expected a reply up to its first stop token or the agreed length limit")
    print("Reply stop", answer[-1] if answer[-1] in stops else "length limit")
    words = prompt + answer + [0] * (1024 - p - n)
    y = 0
(case / "example.req").write_bytes(struct.pack("<1026I", *words, p-1, p+n-1))
(case / "output.y").write_bytes(struct.pack("<I", y))
(case / "range").write_text(f"{p} {p+n-1}\n")
PY
fi
(cd "$d" && shasum -a 256 -c -) <<'INPUTS'
df29bd823d62431945c3124138ed52e1f677db9224c4196505a91663ac48ab1a  config/KL.bin
91803480b032dc993722b50d552703024f2e78a991c7a239852855177772ee0d  config/policy.txt
a99b964bbd3648d6e3b4007fc9370b5c70c7e9668848daa039820bc9e03e8f80  config/layout.txt
178d8814def56f88fae45f273c7f70152dac887ddc9075b6aca2f895c24c7c38  ivk/key.bin
e9dea311bb78bba70e6ec5db0196d5c4eba57498b0e8e4321d313025896c8dd0  ivk/leaf/0.bin
INPUTS
if [[ $mode == reply ]]; then
    read -r p e < "$d/range"
    scope="r=$((p-1)) e=$e T=1024 tokens=$p..$e y=no"
    claim=exact-match
    set --
else
    scope='r=1023 e=1024 T=1024 tokens=none y=yes'
    claim=next-token
    set -- -next-token
fi
id=c7982f8a090b5e47c2f04e3b10bda65600d53322480cdd8f3ded328529271f46
docker run --rm --network none --platform linux/amd64 --user "$(id -u):$(id -g)" \
    -v "$d:/case:ro" -v "$verifier:/cp_verify:ro" -w /case -e RAYON_NUM_THREADS=1 \
    ubuntu:24.04 /cp_verify config ivk example.req output.y output.proof -id "$id" "$@" -j 2 \
    | tee "$d/verdict"
grep -qx YES "$d/verdict"
grep -Fq "status=0 claim=$claim id=$id protocol=akita-omega-v1 overall-bits=unassessed " "$d/verdict"
grep -Fq " $scope policy=exact-match " "$d/verdict"
grep -Fq ' stages=key,leaf,request ' "$d/verdict"
if [[ $mode != reply ]]; then od -An -tu4 "$d/output.y"; fi
