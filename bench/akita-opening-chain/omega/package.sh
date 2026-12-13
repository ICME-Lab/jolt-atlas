#!/usr/bin/env bash
# Only public inputs and the two builds are packaged. Do not include credentials or the working tree.
set -euo pipefail
t=$(cd "$1" && pwd)
p="$t/package"
up="$t/upstream"
mkdir -p "$p"/{native,akita/setup,kits/small,kits/full,scales}
cp "$t"/builds/{cp_verify,cp_commit,cp_prove} "$p/native/"
cp "$t"/verify_akita "$p/akita/cp_verify"
cp "$t"/prove_akita "$p/akita/cp_prove"
cp -R "$t"/setup/{26,28,29} "$p/akita/setup/"
cp "$up"/prover/examples/target_small_f2_roomy/{KL.bin,policy.txt,layout.txt,own_choices.req} "$p/kits/small/"
cp "$up"/prover/examples/target_full_f2/{KL.bin,policy.txt,layout.txt,own_choices.req} "$p/kits/full/"
cp "$up"/examples/maverick/{weights.sha256,expected.txt,public-seed.bin} "$p/"
cp "$up"/scales/*.py "$p/scales/"
cp "$up"/prover/tools/make_request.py "$p/"
cp "$t"/{compiler_sample,weight_sums} omega/{bundle,compare,maverick}.py omega/prove-one.sh "$p/"
mkdir -p "$p/decoder"
cp -R "$up/integrations/vllm/integer_model/." "$p/decoder/"
cp "$up/integrations/spool.py" omega/decode.py "$p/decoder/"
cp results/omega/reply/prompt.bin "$p/question.tokens"
cp results/omega/ja/tokens.bin "$p/ja.tokens"
cp "$t"/calib/{calibration_set.npy,validation.bin,unseen.bin} "$p/"
cd "$p"
find . -type f ! -name SHA256SUMS | LC_ALL=C sort | xargs shasum -a 256 > SHA256SUMS
COPYFILE_DISABLE=1 tar -cf - . | gzip -1 > "$t/package.tar.gz"
