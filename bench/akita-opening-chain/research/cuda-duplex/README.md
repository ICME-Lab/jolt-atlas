# Two GPU schedules for the Akita duplex

This is a diagnostic for [I0203](../../../../research/intents/I0203-cuda-duplex.md). All work steps use synthetic, word-aligned public prefixes. The helper in [patch.py](patch.py) retains the old Keccak-f under another name and changes just the five-word column parity in a temporary copy of the pinned CUDA header. The [least-hit and parity results](../../../../research/Akita/DuplexWork.lean) are about the arithmetic assumptions. They do not verify CUDA machine code.

## What is timed

- `original` and `cyclic` time one warp through a serial chain of permutations with all 25 final words compared. This isolates latency from high-throughput trials.
- `oldScan` and `warpScan` assign one candidate per warp. They use the original subgroup and cyclic variants, respectively. `threadScan` uses one independent state per thread. The three scans use a common decreasing bound, not a race to any valid nonce. The original header is the source of the permutation and round constants. The native Akita CUDA grind launcher uses different grid and polling choices.
- A work sample uses a resident prefix. It initializes a state, searches if the price is positive, checks the winning word and draws the specified challenges, then records a further two-word message and its challenge. It excludes graph setup and the initial upload. The timer with return includes a blocking copy of the nonce, status and entire response. The reader validates all challenge bytes locally with the ordinary Akita and Jolt code. These inputs do not include the computation between comparison sites.
- The repeated [full-level](../cuda-leaves/README.md) comparison uses the same synthetic inputs and order of cases with the old or new code. Its two outer repetitions bracket the two inner repetitions. All output bytes including the ordered closing values have to match the original host-verified corpus.

## Reproduction

Use the pinned checkout and toolchain from [the full-request driver](../qwen-fold/README.md). `plain` below is the standalone source directory made by that build. Use a separate working directory. Set `CXX` to a clang++ with NVPTX and SM90 support. The following commands run here.

```sh
set -eu
out=$(mktemp -d)
mkdir -p "$out/host/src" "$out/device"
cp "$plain/Cargo.toml" "$plain/Cargo.lock" "$out/host/"
cp host.rs "$out/host/src/main.rs"
(cd "$out/host" && cargo +1.99.1 build --locked --release)
host="$out/host/target/release/akita-fold-check"
"$host" prefix "$out/device/prefix.bin"
sh build.sh "$out/device"
sh ../cuda-leaves/build.sh "$out/ref"
cp "$out/ref/grid.ptx" "$out/device/reference.ptx"
cp ../cuda-leaves/driver.py "$out/device/leaf.py"
cp ../../results/cuda-leaves/cases.json "$out/device/"
```

On a CUDA host with Python 3.10 or later, run `python3 -B driver.py trial` inside the device directory. Only the two PTX modules, four Python files, `cases.json` and `prefix.bin` are needed. The test expects a Hopper GPU. Return the three CSVs and `device.json` under `$out/device/trial` to the local machine. The script uses the recorded reference PTX digest for the pinned build.

```sh
python3 summary.py "$out/device/trial" "$out/results" "$host" ../../results/cuda-leaves
```

[Work profiles](../../results/cuda-duplex/profiles.csv) sum two or four steps from the same sample index before taking a median. Each step has a different public input. This is an isolated comparison of local prices. The verification timing includes initialization, encoding, a continuation and host allocation. The rate on a fresh attempt depends on [I0202's hypotheses](../../../../research/intents/I0202-shift-work.md). It does not cover extraction, the remaining application calls, Akita or adaptive query counts.
