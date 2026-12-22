# Build, verify and reproduce Run 122

## CPU verification

Install Rust 1.99.1 via rustup, Python 3.11 or later, Bash, tar and a host C toolchain. Start in `qwen3-4b-proof`. A checkout needs the locked dependencies on the first build. The packaged distribution supports offline verification without CUDA or weights.

The commands check the package, verify both formats for the mathematics prompt and print a report for `sum`, a short question asking for 19 + 23.

```sh
./demo.sh check
./demo.sh verify demo/history.json demo/history.proof
./demo.sh verify-pair demo/history.json demo/history-pair.proof
./demo.sh report demo/sum.json demo/sum.proof
```

The [offline check][offline] accepted all five examples and rejected three substitutions. The [application tests][reader] rejected all 66 modified packets and the [native tests][native] rejected all 11. The boundary cases included a mismatch at the last token (index 1,000) and an early stop after 11 matching predictions. These are recorded results.

## GPU setup and proving

Use Linux, an H100, CUDA Toolkit 13.2 with cuBLAS, a C++17 compiler, make, libcrypto.so.3 and NumPy. Stay in `qwen3-4b-proof`. For a checkout, set `AKITA_CUDA` to the sibling akita-cuda repository at `75ff960192d10e8c86cd2250e402a1f981b55a40`. Skip the next block for the pre-staged archive.

```sh
./demo.sh build
(cd ../qwen3-proof/device && python3 -c 'import prepare; prepare.patch_source()')
python3 stage.py
cargo +1.99.1 build --locked --release --bin reader --message-format=json > build/reader.jsonl
python3 prepare.py build/reader.jsonl build/plan
python3 package.py
```

Supply the three BF16 shards and `tokenizer.json` from the [pinned checkpoint][checkpoint]. Conversion checks all four digests. Reserve an extra 8 GiB for converted weights and use fresh output paths.

```sh
./demo.sh build
python3 register.py /path/to/checkpoint work
./demo.sh cuda
./demo.sh prove work/weights.bin demo/history.json history.proof
./demo.sh prove-pair work/weights.bin demo/history.json paired.proof
```

On a host with enough memory, independently recompute the registration and compare it with the bundled copy.

```sh
cat work/weights.bin work/constants.bin | target/release/roots work/device.reg
cmp work/device.reg demo/device.reg
```

## Timed replay

Use the default target directory. Set `RAYON_NUM_THREADS=3` for verification. Here `a.ids` is history and `b.ids` is space. The arguments `1024 1001 1` specify the number of input positions, response tokens and leading candidates per prediction. Reuse the graph only when all three match. The GPU executable `author` can return evidence of a mismatch, so run the final verification command too.

```sh
target/release/reader encode demo/history.json work/a.ids
target/release/reader encode demo/space.json work/b.ids
(
    cd build/plan
    ./author ../../work/weights.bin ../../demo/device.reg 1024 1001 1 split \
        ../../work/a.ids ../../work/a0.proof ../../work/b.ids ../../work/b.proof \
        ../../work/a.ids ../../work/a1.proof ../../work/a.ids ../../work/a2.proof \
        ../../work/a.ids ../../work/a3.proof
)
./demo.sh verify demo/space.json work/b.proof demo/history.json work/a3.proof
```

Divide 1,001,000 by the median host time in milliseconds of the final three history replays. Repeat in a fresh process with new output paths. To check the mathematical library, run `lake build` in `research` with Lean 4.29.1.

[offline]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/bench/akita-opening-chain/results/qwen3-4b/run122/offline.log
[reader]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/bench/akita-opening-chain/results/qwen3-4b/run122/reader.log
[native]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/bench/akita-opening-chain/results/qwen3-4b/run122/native.log
[checkpoint]: https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554
