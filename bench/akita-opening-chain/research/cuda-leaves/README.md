# One complete weighted scalar level with the Akita transcript

[I0200](../../../../research/intents/I0200-cuda-leaves.md) starts from a bound ordered parent pair, n−1 old coordinates, one to four shifts and 2ⁿ synthetic unsigned words. [level.cu](level.cu) runs the final level of the product tree, ending with both children, their fresh interpolation and the resulting claim. It uses the pinned grouped Akita field and Keccak duplex, the [short reconstruction](../short-rebuild/short.cu) and the [warp grid](../warp-grid/grid.cu). There is no host challenge between the first message and the last draw. For a checkable public experiment the host explicitly supplies the earlier pair and checks both ends by evaluating the original columns. This is a linear-time boundary check on a public fixture. In the complete protocol the surrounding levels and Akita opening supply those obligations.

## Reproduce

Use an existing [standalone Q10 build](../qwen-fold/build.sh) as PLAIN and an empty temporary directory as WORK. Use the pinned Akita sources described in the [Q10 notes](../causal/README.md), clang with SM90 PTX support and Python 3.10 or later. The build uses the arithmetic and duplex headers under cuda/qwen/build/akita-grouped. Override AKITA_GPU with an absolute path if necessary. From this directory run the following preparation on the build host.

```sh
export RUST_MIN_STACK=67108864 RAYON_NUM_THREADS=3
python3 attach.py "$PLAIN" "$WORK/host"
(cd "$WORK/host" && CARGO_TARGET_DIR="$WORK/host/target" cargo +1.99.1 build --locked --release --bin akita-fold-check)
cp "$WORK/host/target/release/akita-fold-check" "$WORK/check"
python3 cases.py "$WORK" all
sh build.sh "$WORK"
```

Keep the reference writer and reader files on the host. Only grid.ptx, cases.json, cuda_api.py, arithmetic.py and driver.py are used on the H100. Run `python3 driver.py trial` from a directory containing those five files. Take the four result files in trial back to the original host and place them under OUT. Then run the checks.

```sh
cp "$WORK/cases.json" "$OUT/"
python3 cases.py "$WORK" check "$OUT"
python3 summary.py "$OUT"
```

## Interpretation

[All samples](../../results/cuda-leaves/samples.csv) use CUDA events and host wall time around the same launch and completion. Each block rotates through four orders. Capture time is recorded separately. The buffers already hold the synthetic words, old point, its inverses, split equality tables and session input. Excluded are compilation, input generation and transfers, reference computation, graph creation, result download and independent verification. Each launch initializes the proof sponge anew. The two-round plan needs a further scan for round three. Both plans regenerate from words through the fourth message. The first pair table appears at the fifth message. The ordinary three-round plan uses one thread block for up to 256 remaining pairs. Separate waits until only two pairs remain. Eager runs the ordinary three-round kernels without a graph.

The [per-shape medians](../../results/cuda-leaves/medians.csv) include logical bytes for the raw words and wide pair arrays only. They omit caches, equality data and reduction scratch traffic. The [mix](../../results/cuda-leaves/mix.csv) sums individual medians for one call each at (22,4), (23,4), (24,4), (27,4), (28,1) and six at (27,2), with 286 ordered draws. This accounts for eleven isolated final levels. No preceding levels, fractions, proof of work, PCS opening, inference or verifier are timed in that sum. The [device](../../results/cuda-leaves/device.json) records the PTX digest. The [resource table](../../results/cuda-leaves/resources.csv) gives occupancy limits, independent of achieved utilization.

The [reference check](host.rs) matches all ordinary proof bytes, every draw and the claim. It also re-evaluates the incoming products and both terminal columns, checks canonical fields, consumes the full proof, changes the statement, changes each field in both coordinates and swaps unequal children. With constant zero children or a swap the final product equality can hold after a change. The counts in [verification.csv](../../results/cuda-leaves/verification.csv) include rejections by the ordered reads. See [O0055](../../../../research/observations/O0055-device-level.md).
