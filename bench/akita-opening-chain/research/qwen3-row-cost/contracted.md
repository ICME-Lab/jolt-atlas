# Qwen3-0.6B GPU proof with a contracted matrix check

This local research kit contains the CUDA author, the independent Rust reader, the public registration and one public example in three verification profiles. It uses family s. Use the matching reader for this family. Each profile evaluates the same supplied prompt and response at Q10 once24. The complete 1,024-source example includes 1,001 greedy predictions and the stopping boundary. No model weights are included.

The early trace binds the low binary digits of the range counts. A fixed 16,384-byte bitmap contains the high parts only at padded heights 16 and 32. Every profile checks both affine products on the full padded multiset and opens the resulting linear read in the existing trace. This changes the proof and hash domains. It preserves the inference and the selected verification policy.

The prefix announces aligned blocks of signed Gate keys with a special final singleton at +2^30. Every slot has a prescribed key and label. Unused live keys have zero honest histogram weight. Arbitrary values in a malformed cover receive no special allowance. The reader checks its lengths, order, padding and address budget. This variant evaluates both functions of the public column directly after the histogram reduction. At padded heights 256 through 1024, each vocabulary displacement has an 18-bit virtual low word. The other range words remain 16 bits. An extension mark distinguishes every vocabulary slot including padding. The count descent shares 32 ordinary columns and four slabs of 24 binary digits. A fixed 36-byte list after the trace commitment carries high multiples. Short heights use the ordinary single alphabet. This changes no model values, rounding or policy decisions.

The single-byte direction labels 64 through 255 identify a regular interval, parity and scale band. Two committed 16-bit words give the index and complement. The energy test verifies a pair of conservative bounds. A separate quadratic sumcheck reduces the combined state and moment terms to reads of the same trace. Any row may use the explicit format. Explicit wide rows carry only the required high bit planes. The reader checks all labels and regenerates the interval constants. The label, the presence of a fallback and the wide corrections are public.

Range products use at most 2^30 words in each tree. At padded height 1,024 the reader checks both range poles are nonzero before accounting for 67,108,864 additional public zeros. The Gate, reflected attention and diagonal occurrence lists share trees of at most 2^28 entries. Each segment uses its own offset within the tree and every vacant occurrence has a fixed zero key and weight. Larger workspaces are required on the device.

Equality-weighted product and fraction checks pass the chosen endpoint and curvature. At layer boundaries they reuse both endpoints and pass only the curvature. The reader keeps a scaled numerator and denominator. The final range layer accounts for the variance between the two shift poles in its last check. The public pole checks and count semantics remain in force.

The matrix check uses eight extra quadratic rounds on 140 padded products. It carries linear terms to the all-ones position. One right factor is bound before the next draw. The ten remaining column rounds carry the Value term to the second all-ones position. The reader uses the physical matrix evaluations with three registered corrections and a fresh challenge to combine the outstanding trace check. The device still opens all 737 physical tiles.

## Verify the example

A little-endian 64-bit host needs Rust 1.99.1 through rustup, Python 3.11 or newer, a C toolchain, Bash and tar. Building may require network access for Cargo dependencies. Run these commands from the extracted directory.

```sh
./demo.sh check
```

This builds the reader and checks all three packets. To use a trusted prebuilt reader run `./demo.sh check /absolute/path/to/reader`. Verification from the binary is offline. Expect three JSON lines, each with 1,001 matches, a valid boundary and generated set to true. The registrations must be authenticated independently. The included SHA256SUMS checks local consistency only.

| Required profile | GPU mode | Strict check | Evaluation only | Magic | Example bytes |
|---|---|---|---|---|---:|
| Original challenge schedule | split | check | verify | Q3cudas1 | 526,638 |
| Independent application vectors | vectors-split | check-vectors | verify-vectors | Q3cudas2 | 526,929 |
| Two vector suffixes | pair-split | check-pair | verify-pair | Q3pairs2 | 847,888 |

Select the required profile in advance. Never retry a weaker policy on rejection. Verification reports the computed predictions even if the response disagrees. The strict command fails on a mismatch. On rejection discard any output.

## Generate on an H100

Use Linux, CUDA 13.2, nvcc, GNU Make, a compatible C++17 compiler, cuBLAS, libcrypto.so.3 and a supported NVIDIA driver. The prepared CUDA sources and public plans for sizes 23–30 are included. The pinned BF16 file is Qwen/Qwen3-0.6B at revision `c1899de289a04d12100db370d81485cdf75e47ca`. Conversion requires Python with NumPy and checks its SHA-256.

```sh
python3 prepare.py /absolute/path/to/model.safetensors work/model
./demo.sh cuda work/model
```

The second command expects a fresh output directory. It builds the device author, runs all three profiles, then compares each complete packet byte for byte to the example. Use a fresh extraction or move work/new before repeating. For a new request choose both an input and an expected response with the registered tokenizer. The supplied command accepts token IDs. A one-token sample is in examples/one.json.

```sh
set -eu
reader="$PWD/target/release/qwen3-proof"
pin=230f4dcab02aade2c47d3e1c1ee207a33b20beba2b9504293439e0b59998109c
"$reader" encode examples/one.json work/one.ids
(
    cd build/plan
    ./author ../../work/model ../../demo/device.reg "$pin" 1 1 1 vectors-split \
        ../../work/one.ids ../../work/one.proof
)
"$reader" check-vectors demo/device.reg "$pin" examples/one.json work/one.proof
```

The arguments before the mode are source positions T = prompt length + response length − 1, response length R, and K. Require 1 ≤ R ≤ limit ≤ 1024 and T ≤ 1024. Use K=1 for greedy and K=20 for a sampling tape. Append more input and output paths for the same shape. Verify exit status and each replay status. Rejected device requests return zero bytes. The prepared graph handles token upload, inference, proving and packet return. Initial setup and the independent reader remain host operations. The generic CPU proof command does not support this format.

The public proof discloses intermediate data. The trusted registration, exact fixed-point inference and stated policy define the claim. The kit carries no claim of BF16 equivalence, quality, zero knowledge, full coverage of all inputs, a security audit or an end-to-end bit level. The experimental list and edge capacities still apply. See O0347 in the research checkout for the comparison and O0312 for the conditional security assumptions.
