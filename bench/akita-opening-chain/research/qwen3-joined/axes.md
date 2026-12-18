# Qwen3-0.6B CUDA author and independent verifier

Family z uses the Q10 once24 model, a signed exterior, a projected histogram and extra product rounds for the model and trace axes. It includes one public example with 1,024 source positions, 1,001 supplied response tokens and the stopping boundary. All three included proof profiles use this example. The registration and input manifest are public. Model weights are obtained separately.

For this family the padded height must be 256, 512 or 1024. The Gate interval and attention gaps share the lookup trees. The negative exterior holds 245760 entries and the positive exterior 16384. An extra physical plane at full height and three virtual slices in the range tree check the exterior. Ten model rounds and nine trace rounds bind one physical value for each of these groups. The other native group covers the late histogram. The Fiat–Shamir domains and the reader are specific to this family. Choose the profile before checking the proof.

## Verify the example

A little-endian 64-bit host needs Rust 1.99.1 through rustup, Python 3.11 or newer, a C toolchain, Bash and tar. Building may require network access for Cargo dependencies. Run these commands from the extracted directory.

```sh
./demo.sh check
```

This builds the reader and checks all three packets. To use a trusted prebuilt reader run `./demo.sh check /absolute/path/to/reader`. Verification from the binary is offline. Expect three JSON lines, each with 1,001 matches, a valid boundary and generated set to true. The registrations must be authenticated independently. The included SHA256SUMS checks local consistency only.

| Required profile | GPU mode | Strict check | Evaluation only | Magic | Example bytes |
|---|---|---|---|---|---:|
| Original challenge schedule | split | check | verify | Q3cudaz1 | 438,211 |
| Independent application vectors | vectors-split | check-vectors | verify-vectors | Q3cudaz2 | 438,344 |
| Two vector suffixes | pair-split | check-pair | verify-pair | Q3pairz2 | 732,222 |

Select the required profile in advance. Never retry a weaker policy on rejection. Verification reports the computed predictions even if the response disagrees. The strict command fails on a mismatch. On rejection discard any output.

## Generate on an H100

Use Linux, CUDA 13.2, nvcc, GNU Make, a compatible C++17 compiler, cuBLAS, libcrypto.so.3 and a supported NVIDIA driver. The prepared CUDA sources and public plans for sizes 23–30 are included. The pinned BF16 file is Qwen/Qwen3-0.6B at revision `c1899de289a04d12100db370d81485cdf75e47ca`. Conversion requires Python with NumPy and checks its SHA-256.

```sh
python3 prepare.py /absolute/path/to/model.safetensors work/model
./demo.sh cuda work/model
```

The second command expects a fresh output directory. It builds the device author, runs all three profiles, then compares each complete packet byte for byte to the example. Use a fresh extraction or move work/new before repeating.

## New requests

Encode a JSON request in the format of demo/request.json. Choose T = prompt length + response length − 1 and R = response length with 129 ≤ T ≤ 1024 and 1 ≤ R ≤ limit ≤ 1024. Choose K=1 for greedy or K=20 for the supported sampling tape. The split mode in this example is for T above 256. Use single for shorter requests. The sample command uses the demonstration shape with a new output path.

```sh
set -eu
reader="$PWD/target/release/qwen3-proof"
pin=230f4dcab02aade2c47d3e1c1ee207a33b20beba2b9504293439e0b59998109c
"$reader" encode demo/request.json work/query.ids
(
    cd build/plan
    ./author ../../work/model ../../demo/device.reg "$pin" 1024 1001 1 vectors-split \
        ../../work/query.ids ../../work/query.proof
)
"$reader" check-vectors demo/device.reg "$pin" demo/request.json work/query.proof
```

Append more input and output path pairs for the same shape. Require success for the process and each replay. A failed device request returns no proof. The prepared graphs handle token upload, inference, the entire proof computation and packet return. Registration, setup, dispatch and independent verification are host tasks. Use the device author for this format.

The proof discloses intermediate data. The claim concerns an authenticated integer model and the specified token policy. It makes no guarantee of BF16 equivalence, coverage of all histories, zero knowledge or end-to-end security bits. The public example can be checked offline after building the reader. Use the application and native assumptions in the research checkout, including O0312, O0375 and O0376.
