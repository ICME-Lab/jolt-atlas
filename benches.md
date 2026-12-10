# Proof benchmarks

## GPT-2: BitZ and Akita (2026-11-23)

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

### Reproduce the GPT-2 comparison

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


## Transformer benchmarks (2026-11-29)

On an M3 Pro MacBook with 18 GiB RAM, `model-specific-proving` proves
Qwen3-0.6B at 2.63–4.25 TPS across the measured 128–2,048-token lengths.
A 1,024-token computation with all 512 generated token selections checked
takes 307.37 seconds (3.33 TPS). The 2,048-token measurement takes 777.51
seconds (2.63 TPS), with one generated token selection checked.

For Qwen2.5-0.5B at 256 tokens, it is 12.92× faster than the ONNX-based
Atlas path on the same laptop, with a 96.40% lower memory footprint. The
ONNX path uses substantial swap at this length, so this is a comparison of
end-to-end performance on this machine, not a compute-only speedup.

### Conditions and metrics

- Hardware: Apple M3 Pro, 11 CPU cores, 18 GiB RAM; 11 Rayon threads.
- Both paths use optimized Cargo `test` builds and 14 fractional bits.
  `model-specific-proving` uses World BitZ, FP119, and 512 PCS rows.
  The ONNX path uses Atlas BitZ and Fp128. The Qwen2.5 comparison was
  measured at revision `810ca26e310abdde20dd730dd67d12beab78e60a`.
- Proving time includes model execution, trace recording, commitments,
  proof generation, and proof-file writes. Model loading, preprocessing,
  autoregressive token generation, and verification are timed separately.
- TPS is the padded sequence length divided by proving time. It is proof
  throughput for a supplied token sequence, not model generation speed.
- Memory footprint is macOS's peak process memory-footprint metric, not
  installed RAM or maximum RSS. Swap growth is sampled system-wide.
  Peak storage growth is the largest sampled decrease in free disk space;
  it includes temporary data and the proof and can include other processes.
- Each condition was measured once. These results are separate from the
  three-run, five-thread GPT-2 medians above. Both paths here are non-ZK.

### Comparison with the ONNX-based Atlas path

Both paths use the same Qwen2.5-0.5B weights and token IDs. At 128 and 256
positions, the input contains a 63-token prompt and 25 generated tokens;
unused positions are zero-padded. The ONNX path publishes all padded
logits. `model-specific-proving` instead proves all 25 greedy selections.
The weights and inputs match, but the proven statements are not identical.

| Implementation | Padded tokens | Prove (s) | TPS | Verify (s) | Peak memory footprint (GiB) | Swap growth (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ONNX Atlas BitZ | 16 | 5.65 | 2.83 | 0.42 | 8.26 | 0.00 |
| Model-specific World BitZ | 16 | 8.09 | 1.98 | 1.15 | 2.37 | 0.00 |
| ONNX Atlas BitZ | 32 | 9.97 | 3.21 | 0.63 | 11.44 | 0.00 |
| Model-specific World BitZ | 32 | 11.29 | 2.84 | 1.44 | 2.43 | 0.00 |
| ONNX Atlas BitZ | 128 | 47.83 | 2.68 | 1.95 | 35.81 | 11.04 |
| Model-specific World BitZ | 128 | 26.99 | 4.74 | 2.85 | 2.57 | 0.00 |
| ONNX Atlas BitZ | 256 | 664.39 | 0.39 | 3.14 | 75.54 | 36.79 |
| Model-specific World BitZ | 256 | 51.41 | 4.98 | 5.08 | 2.72 | 0.00 |

The 16- and 32-token model-specific runs check one next-token selection.
The ONNX path is faster at these lengths. At 128 tokens, the model-specific
path is 1.77× faster with a 92.81% lower footprint. Both ONNX runs at 128
and 256 tokens completed with swap; they were not impossible to execute.
The original 256-token sampler was briefly suspended near completion and
replaced by a continuation sampler; the proving timer continued throughout.

### Qwen3-0.6B across sequence lengths

Each baseline below proves the full model and checks one next-token
selection. The prompt occupies N−1 positions of the N-position sequence.

| Padded tokens | Checked selections | Prove (s) | TPS | Verify (s) | Peak memory footprint (GiB) | Proof (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1 | 36.29 | 3.53 | 3.65 | 3.07 | 0.1777 |
| 256 | 1 | 60.17 | 4.25 | 6.26 | 3.09 | 0.3739 |
| 512 | 1 | 124.06 | 4.13 | 11.81 | 3.16 | 0.8139 |
| 1,024 | 1 | 291.69 | 3.51 | 25.46 | 4.02 | 1.9236 |
| 2,048 | 1 | 777.51 | 2.63 | 60.82 | 5.00 | 5.1030 |

A separate purchasing-policy workload uses a 492-token prompt and 512
actually generated tokens, padded from 1,004 to 1,024 positions. It proves
the full model computation and all 512 greedy selections. It does not
prove that the generated recommendation correctly applies the policy or
that generation terminated at EOS; generation stopped at the 512-token cap.

| Padded tokens | Prompt tokens | Generated tokens checked | Prove (s) | TPS | Verify (s) | Peak memory footprint (GiB) | Maximum RSS (GiB) | Proof (GiB) | Peak storage growth (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 492 | 512 | 307.37 | 3.33 | 27.74 | 4.04 | 11.45 | 2.04 | 12.52 |
| 2,048 | 2,047 | 1 | 777.51 | 2.63 | 60.82 | 5.00 | 12.17 | 5.10 | 28.37 |

Neither run increased system swap. The two rows have different numbers of
checked selections; they are not a fixed-reply-length scaling comparison.
At 1,024 positions the measured time for 512 selections is 15.68 seconds
above the one-selection baseline. This is a separate workload and single
run, not an isolated measurement of selection overhead.

### Proof size and verification cost

For Qwen2.5-0.5B at 256 positions, the ONNX proof is 3.62 MiB, but the
verifier also needs the public logits tensor: 256 MiB as raw `i32` values.
The combined uncompressed size is approximately 259.62 MiB, compared with
339.26 MiB for the model-specific proof. Verification takes 3.14 and 5.08
seconds, respectively. This comparison excludes reusable model data and
is not a measurement of compressed network traffic.

The lower proving-memory footprint therefore comes with larger proofs,
more storage traffic, and higher verification cost. Proof size and
verification remain optimization targets.

### Reproduction and measurement records

For the Qwen3 one-selection baselines and isolated output-head measurements:

```sh
python3 model-specific-proving/scripts/measure.py
```

This macOS measurement driver builds the instrumented test binary, runs
128 through 2,048 positions with resource guards, and saves logs, input
tokens, probes, revision information, and resource samples under
`~/.codex/measurements/model-specific-proving/<run timestamp>/`.
It is a full benchmark run, not a quick test. The recorded scaling runs
are `20261129-114642` and `20261129-120618`; their values and observations
are retained in [PERFORMANCE.md](model-specific-proving/PERFORMANCE.md).

The Qwen2.5 comparison and the 512-selection Qwen3 workload used separate
measurement probes. Their raw logs, input token files, preparation code,
and `report-evidence.json` are in the author's local measurement archive
`report-comparison-20261129`. That archive is not checked into this
repository; the baseline driver above does not reproduce those workloads.
The public CLI supports the same prove/verify API with explicit token IDs
and a checked position range; see the
[crate README](model-specific-proving/README.md) for invocation and indexing.

## CUDA Akita fp64 dense capacity

One NVIDIA B300 opened the largest singleton input in the pinned fp64 dense
catalog, 8 GiB (2^30 field elements). Doubling the input from 4 GiB increased
opening time by 48% and peak VRAM by 67%. Commit took 2.26× as long, leaving
combined PCS throughput at 12.1 GiB/s at both sizes.

| Input | Commit | Opening | PCS throughput | Peak VRAM |
| --- | ---: | ---: | ---: | ---: |
| 4 GiB | 219.85 ms | 110.47 ms | 12.11 GiB/s | 7.52 GiB |
| 8 GiB | 497.37 ms | 163.54 ms | 12.10 GiB/s | 12.53 GiB |

Commit and Opening are CUDA-event medians from three warm replays following
one warm-up. Peak VRAM is the highest device-memory sample across the two
operations. PCS throughput uses the input size divided by the sum of the
reported times. The input generator and evaluation point match the previous
4 GiB GPU benchmark. Both proofs passed the pinned CPU verifier with
per-round sumcheck Pow removed.

The standalone results are recorded in the [measurement log](bench/akita-opening-chain/results/cuda-b300-dense-capacity.log).
A separate three-stage CUDA run with mixed dense and one-hot inputs
passed the CPU chain verifier. See the [grouped verification log](bench/akita-opening-chain/results/cuda-grouped-source-regression.log)
and [reproduction instructions](cuda/qwen/README.md#pcs-benchmark-and-cpu-verification).

### Akita CUDA grouped openings

On one B300, the 2,048-token Qwen3-0.6B schedule handled 43 groups in one
fold. At the last intermediate stage, the carry had stabilized. That stage
took 1.15 s to commit its fresh inputs and 656 ms to fold the grouped opening. Closing
the chain took 748 ms for the final opening. Commit took 63% of the
combined PCS time for the five stages, and peak VRAM was 46.95 GiB.

| Schedule | Measured stages | Max groups per stage | Commit total | Opening total | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 tokens | 4 | 12 | 1.013 s | 0.662 s | 14.20 GiB |
| 1,024 tokens | 4 | 21 | 2.058 s | 1.243 s | 23.78 GiB |
| 2,048 tokens | 5 | 43 | 5.769 s | 3.331 s | 46.95 GiB |

The inputs were synthetic dense values and native 16-way one-hot
selectors sized to the saved Qwen schedules. At 2,048 tokens, each stage
committed 288 MiB of dense inputs and 1,248 MiB of one-hot indices.
The largest incoming packed carry was 234 MiB. Times sum the per-stage
CUDA-event medians of three replays following one warm-up. Input
generation, setup, transfers and CPU verification were outside the timing.
The pinned CPU chain verifier accepted all three proofs.
See the [per-stage measurements](bench/akita-opening-chain/results/cuda-b300-grouped-capacity.log).
