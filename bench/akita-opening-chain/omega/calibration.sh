#!/usr/bin/env bash
# Run locally. Only the resulting public calibration windows go to the GPU.
set -euo pipefail
upstream=$(cd "$1" && pwd)
mkdir -p "$2"
cd "$2"
hf=https://huggingface.co
curl -fsSL --retry 3 "$hf/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/train-00000-of-00001.parquet" -o train.parquet
curl -fsSL --retry 3 "$hf/NousResearch/Llama-2-7b-hf/resolve/8efe6c9b93655b934e27bd9981e3ec13e55aee9d/tokenizer.json" -o first.json
curl -fsSL --retry 3 "$hf/unsloth/Llama-4-Maverick-17B-128E-Instruct/resolve/86c5ecb6f2fbddf604c60120125fb202e09f2556/tokenizer.json" -o second.json
shasum -a 256 -c - <<'DIGESTS'
e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7  train.parquet
f7b50bcf6d6672eade5e43514d48e9c1e4e63a56aef7b14acdaca94ce93436f7  first.json
172c9eb4beafc72601690da3ccfcede5c2e6806a8d5ec1fca33e22acea8023a4  second.json
DIGESTS
uv run --no-project --python 3.13 --with numpy==2.3.5 --with pyarrow==23.0.1 --with tokenizers==0.22.2 \
  python -Bs "$upstream/scales/make_calibration_set.py" train.parquet first.json second.json calibration_set.npy --any-files | tee calibration.log
grep -q 8cd63f617d474124a50ee052eae2fd0be603ea45f191ec8ccb4f443f676fb58c calibration.log
echo "a2ce04bd55b1b6fa2b9148744e087f5a2a484c1b3d525ea9fb2fc1ab8c6c2c02  calibration_set.npy" | shasum -a 256 -c -
curl -fsSL --retry 3 "$hf/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/validation-00000-of-00001.parquet" -o validation.parquet
echo "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c  validation.parquet" | shasum -a 256 -c -
uv run --no-project --python 3.13 --with numpy==2.3.5 --with pyarrow==23.0.1 --with tokenizers==0.22.2 python - <<'PY'
import pyarrow.parquet as pq
import struct
from tokenizers import Tokenizer
text = "\n\n".join(pq.read_table("validation.parquet",columns=["text"])["text"].to_pylist())
ids = Tokenizer.from_file("second.json").encode(text,add_special_tokens=False).ids
# The original Maverick experiment used blocks [0,23). Each fresh request
# takes a distinct, subsequent block. The last word is held out in both sets.
for name,blocks in [("validation.bin",range(63)),("unseen.bin",range(23,143))]:
    with open(name,"wb") as out:
        for i in blocks:
            out.write(struct.pack("<1025I",200000,*ids[i*1024:(i+1)*1024]))
PY
shasum -a 256 validation.bin unseen.bin
