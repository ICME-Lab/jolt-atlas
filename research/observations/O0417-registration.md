---
id: O0417
from: [I0782, F5855, E05516, E05517, E05518, E05519]
keywords: [Qwen3-4B-Instruct-2507, device.reg, model commitment, registration replay, integer envelope, matrix bounds]
---

# Registration replay and integer envelopes

A local replay used the four SHA-256 checked files from [revision cdbee75](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) and the shipped conversion. The signed 8 GiB source digest and the 911356 public bytes matched. A fresh locked native commit produced the same 911660-byte record as [device.reg](../../qwen3-4b-proof/demo/device.reg), including the 256-byte final root. See the [root result](../../bench/akita-opening-chain/results/qwen3-4b/soundness/native.log).

A separate [integer pass](../../bench/akita-opening-chain/research/qwen3-4b/soundness/bounds.py) checked all 151936 tied radii, 128 padding rows, all logical rows of each of the 36 layers, 54 indexed Up corrections, all 4769 activation runs and the mass table. It uses integer square roots and sums 24-bit pieces of the final absolute products, recombining the partial results in arbitrary precision. The [per-layer data](../../bench/akita-opening-chain/results/qwen3-4b/soundness/registration.json) agree with all overlapping fields in [run122](../../bench/akita-opening-chain/results/qwen3-4b/run122/registration.json).

| Quantity | Largest bound |
| --- | ---: |
| Final gain magnitude | 9984 |
| Tied radius | 6575 |
| QKV raw inner product | 2146966313 |
| Restored Q, K, V magnitudes | 810528, 583744, 479824 |
| Restored Q or K head squared length | 11611063214080 |
| Per-head exponent | 5 |
| Rotary gain magnitude | 3585 |
| Squared phase length | 65889 |
| Gate and Up magnitudes | 140197165, 685282967 |
| Product magnitude | 63435395721751 |
| Attention update after scaling | 59301929775267840 |
| Down update | 8932348962852928754 |

The last nonzero mass is at 17229. The SiLU bound on each constant interval follows by checking the member closest to zero. Below −3829760 the value is zero. Above 4194304 the registered rule switches to an affine rounding formula. The data pass concerns the fixed model with the two direction energy caps, even on inputs outside the observed histories. It does not certify the reader, pin a unique preimage by logic alone, verify the arithmetic of the conversion in Lean or prove equivalence to floating inference.

## Reproduction

Run from the checkout with Python 3.12, NumPy 2.5.5, curl, and sufficient space for the source and tiles. Use a private empty scratch directory. The [fetcher](../../bench/akita-opening-chain/research/qwen3-4b/soundness/source.py) requests the public revision.

```sh
set -eo pipefail
scratch=$(mktemp -d)
scripts=bench/akita-opening-chain/research/qwen3-4b/soundness
results=bench/akita-opening-chain/results/qwen3-4b/soundness
python3 -B "$scripts/source.py" "$scratch"
python3 -B "$scripts/bounds.py" "$scratch/tiles/weights.bin" > "$scratch/checked.json"
cmp "$scratch/checked.json" "$results/registration.json"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/qwen3-4b-proof/target}"
qwen3-4b-proof/demo.sh build
cat "$scratch/tiles/weights.bin" "$scratch/tiles/constants.bin" | RAYON_NUM_THREADS=3 "$CARGO_TARGET_DIR/release/roots" "$scratch/checked.reg"
cmp "$scratch/checked.reg" qwen3-4b-proof/demo/device.reg
```
