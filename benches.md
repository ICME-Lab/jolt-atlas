# GPT-2 proof benchmarks

Measured on 2026-11-23 on an Apple M3 Pro with 18 GB RAM and macOS 15.7.4.
Both CPU backends used the same build (Cargo `test` profile, Rust 1.99.1)
and five Rayon threads.

The input was one sequence of 16 synthetic tokens from the `prove` example.
Both backends used the full-size GPT-2 export with `logits` as the sole graph
output, so they proved the same statement. Each backend ran three times,
alternating which backend ran first in each pair. All proofs verified.

| Backend | Setup (s) | Prove (s) | Verify (s) | Input tokens/s | Proof (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| BitZ CPU | 0.177 | 1.91 | 0.088 | 8.38 | 1.33 |
| Akita CPU | 4.64 | 58.72 | 3.35 | 0.27 | 4.69 |
| GPU | — | — | — | — | — |

Times are medians of the corresponding `prove` output lines. Input tokens
per second is 16 divided by the median proof generation time. The Akita
`prove` time includes the lazy setup of its commitment groups. GPU timings
are pending a GPU backend.

## Reproduce

Use the Python environment from `scripts/requirements-models.txt` and
run `python scripts/download_gpt2.py` to export the model.

```sh
model_dir=$(mktemp -d)
python - "$model_dir" <<'PY'
import sys
from pathlib import Path
from shutil import copyfile

sys.path.insert(0, "scripts")
from onnx_export_utils import keep_single_output

target = Path(sys.argv[1]) / "network.onnx"
copyfile("models/gpt2/network.onnx", target)
keep_single_output(target, "logits")
PY

cargo build --locked -p jolt-atlas-core --features akita --example prove --profile test
for pcs in bitz akita akita bitz bitz akita; do
  RAYON_NUM_THREADS=5 target/debug/examples/prove --pcs "$pcs" --model "$model_dir" --seq-len 16
done
```

## CUDA PCS benchmarks

On a single NVIDIA B300 with a 4 GiB input, Akita dense opened 17 times as
fast as BitZ and used one-twentieth of the VRAM. BitZ committed faster than
Akita dense. Across commit and opening, Akita dense had six times the
throughput. In Akita, representing the same coefficients in one-hot form
sped up both operations, with the larger gain in commit.

| PCS | Input format | Input size | Commit | Opening | PCS throughput[^1] | VRAM usage[^2] | Estimated TPS[^3] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BitZ | Dense | 4 GiB | 86.86 ms | 1,907.82 ms | 2.01 GiB/s | 146.64 GiB | 130 |
| Akita fp64 | Dense | 4 GiB | 220.01 ms | 110.84 ms | 12.09 GiB/s | 7.53 GiB | 320 |
| Akita fp64 | One-hot | 4 GiB | 29.18 ms | 56.87 ms | 46.48 GiB/s | 2.33 GiB | – |

### BitZ opening breakdown

GKR was the main bottleneck and accounted for more than 90% of opening
time. Swapping the rows and columns of the 4 GiB input had little effect
on commit or opening performance.[^4]

| Operation | Time |
| --- | ---: |
| Column aggregation | 50.94 ms |
| GKR, including product tree construction | 1,769.05 ms |
| Post-GKR sumcheck | 20.48 ms |
| Ring switch | 19.48 ms |
| Ligerito | 47.18 ms |

### Akita fp64 opening breakdown

Fold response search was the main bottleneck for dense inputs. It accounted
for 70% of the opening time difference between dense and one-hot inputs.
For one-hot inputs, response search took less time and the range and norm
checks became the most expensive step.

| Operation[^6] | Dense | One-hot |
| --- | ---: | ---: |
| Evaluation claim and digit preparation | 7.74 ms | 4.87 ms |
| Opening matrix operations and compression | 7.01 ms | 3.58 ms |
| Public data absorption and row batching | 0.46 ms | 0.40 ms |
| Fold response search[^5] | 44.33 ms | 6.81 ms |
| Ring products and packing the next witness | 4.16 ms | 2.86 ms |
| Recursive commit | 6.60 ms | 3.99 ms |
| Recursive commitment absorption and ring-switch challenges | 6.83 ms | 6.32 ms |
| Ring-switch relations and weights | 0.87 ms | 0.64 ms |
| Stage 1 range and norm checks | 15.47 ms | 13.88 ms |
| Stage 2 relation sumcheck | 13.03 ms | 8.78 ms |
| Terminal EOR and evaluation trace | 0.92 ms | 0.93 ms |
| Terminal response search | 0.76 ms | 0.79 ms |
| Terminal response encoding | 2.87 ms | 2.87 ms |
| Proof assembly | 0.06 ms | 0.06 ms |
| Stage transitions and timing boundaries | 0.23 ms | 0.19 ms |

#### B300 vs. RTX 5090

Akita fp64, 4 GiB dense input, one GPU per run.

| GPU | Commit | Opening | Peak VRAM |
| --- | ---: | ---: | ---: |
| NVIDIA B300 | 220.01 ms | 110.84 ms | 7.53 GiB |
| GeForce RTX 5090 | 142.86 ms | 72.43 ms | 7.41 GiB |

The RTX 5090 was about 1.5× faster in both commit and opening.
The reason for the speedup has not been verified.

#### CPU vs. GPU opening

For the same 4 GiB dense input and schedule, Akita opening ran 10.24×
as fast on one B300 as on the MacBook's M3 Pro CPU.

| Backend | Opening | Speedup vs. M3 Pro |
| --- | ---: | ---: |
| MacBook M3 Pro CPU | 1,348.91 ms | 1× |
| NVIDIA B300 GPU | 131.73 ms | 10.24× |

Both values are medians of warm opening runs with the
`fp64_dense_recursive` schedule, including Stage 3, and with sumcheck-round
Pow removed. The CPU used an optimized native Rust release build with
11 Rayon threads. The main CUDA table uses the direct verification schedule.

### GPU changes and soundness

- BitZ now hashes the column totals in parallel on the GPU with BLAKE3
  and feeds the digest into SHAKE128. Pow remains only in Ligerito
  codeword folding. At the maximum input size, the column challenge
  contributes a soundness bound of about 123 bits. The soundness of the
  full proof with the new hashing scheme has yet to be evaluated.
- Akita runs sumcheck over the quadratic extension of fp64 with
  per-round Pow removed. For a degree-3 round, a single challenge gives
  about 126 bits of soundness.

[^1]: PCS throughput is the input size divided by the combined commit and opening time. A 4 GiB fp64 input contains 2^29 elements. The dense and one-hot Akita inputs represent the same coefficients. One-hot input size and throughput are expressed in dense-equivalent bytes.
[^2]: For Akita, VRAM usage is the highest sample across commit and opening. For BitZ, it is the larger CUDA allocation measurement from the two operations, which were measured separately.
[^3]: The TPS estimates use all 28 layers of Qwen3-0.6B at 1,024 tokens, with commitments at the same places for lookup addresses and rounding remainders. The estimate assumes that PCS accounts for one-third of proof generation time.
[^4]: The comparison table uses 2^14 rows × 2^21 columns. Swapping the axes gave the same 86.86 ms commit time and changed opening time by less than 2%. Column aggregation through ring switch was profiled separately at the same input size and shape.
[^5]: During fold response search, the prover uses the challenge to form a weighted sum of witness blocks. If the resulting response exceeds the bounds on its coefficients or norm, the prover retries with a new challenge.
[^6]: Each time is the median across multiple runs. The verifier evaluates the public setup matrix directly. The benchmark omits Stage 3.


## Qwen3-4B-Instruct-2507 GPU inference proofs (Akita, H100 and RTX 5090)

`qwen3-4b-proof/` proves all 36 layers of Qwen3-4B-Instruct-2507 on a single
GPU with Akita (`Ext2<Prime64Offset59>`, non-ZK; public token IDs). All runs
below emit bit-for-bit identical proofs (matching the canonical `demo/*.proof`
SHA-256 digests). On GPUs with less than 26 GiB free after loading weights
(such as a 32 GiB RTX 5090), the prover automatically switches to a 12 GiB
workspace (`28.74 GiB` total VRAM); on an 80 GB H100 it uses a 25 GiB
workspace (`41.74 GiB` total VRAM). See
[qwen3-4b-proof/docs/benchmarks.md](qwen3-4b-proof/docs/benchmarks.md) and
[qwen3-4b-proof/docs/reproduction.md](qwen3-4b-proof/docs/reproduction.md) for
exact setup, phase breakdowns, timing boundaries, and reproduction commands.

| Request | Shape (`live / resp / keep`) | 1x H100 SXM (80 GB, 700 W) | 1x RTX 5090 (32 GiB) | Proof size | CPU Verify (`RAYON_NUM_THREADS=3`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `history.json` (2-process warm median) | `1024 / 1001 / 1` (split) | 834.3--835.0 ms (1,199--1,200 TPS) | 850.4--850.7 ms (1,177 TPS) | 259,407 B (253.3 KiB) | 33.5--34.3 ms (Xeon 8468) / 25.6 ms (Ryzen 9950X) |
| `sum.json` (short prompt) | `32 / 12 / 1` (split) | 826.6 ms (fixed 1024 grid) | 843.0 ms (fixed 1024 grid) | 208,025 B (203.1 KiB) | 33.6 ms (Xeon 8468) / 23.6 ms (Ryzen 9950X) |
| `history.json` (paired format) | `1024 / 1001 / 1` (pair-split) | 1,473.2 ms (679.5 TPS) | 1,490.4 ms (671.7 TPS) | 463,494 B (452.6 KiB) | 73.1 ms (Xeon 8468) / 50.0 ms (Ryzen 9950X) |
