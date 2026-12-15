# A count proof from histograms to terminal words

[I0217](../../../../research/intents/I0217-count-descent.md) continues [the upward tests](../device-tags/README.md) through all sixteen layers of the sumcheck. It uses the [I0216 correction](../../../../research/intents/I0216-two-points.md) for the second shift. The public histograms have the individual p1001 panel masses. Their entries and the shifts are synthetic. They do not come from a prover run. The extra zero cases exercise the two-endpoint path outside the comparison protocol.

## Replay

Set `plain` to a prepared, non-audit, standalone [I0207](../guard-budget/README.md) project including the manifest, lockfile and sources. Use a clang++ with SM90 and NVPTX support as in [the duplex experiment](../cuda-duplex/README.md). The recorded run used LLVM 19 and Rust 1.99.1. Use absolute paths. For a CPU replay alone, the last command can take the archived [raw output](../../results/count-descent) in place of `$out/trial`. Use the recorded compiler when verifying the PTX digest.

```sh
out=$(mktemp -d)
sh host.sh "$out" "$plain"
sh build.sh "$out"
# Extract the gzip-compressed bundle.tar on a Hopper host.
# Run python3 -B driver.py trial and return the four files to $out/trial.
python3 -B summary.py "$out" "$out/trial" "$out/results"
```

The archive contains PTX, driver code and a constant standalone session prefix. It excludes host proofs, checkpoints, receipts, private model inputs and verifier answers. The driver constructs its own words and shifts. The Rust replay reabsorbs the header, derives all projection and round challenges, computes every power-weighted root from the histogram, independently evaluates both terminal siblings from the original words and checks EOF. The proof and receipt must also equal those of the host writer. `checks.csv` stores both in hex. The first `planes` extension values of the proof are the roots, in copy, panel and bit order with the bit varying fastest. The receipt consists of the final point, scalar, two siblings and copy parameter, using zero for the latter in single-point runs.

## What was measured

A CUDA graph starts from u32 histogram entries and ends at a proof and terminal receipt. One 128-thread block operates on the transcript. The graph saves products beginning at four inputs in Short4 and Direct4 or eight in Direct8. Short4 builds the short words explicitly once. The direct methods extract bits from the original counts. The initial two sumcheck passes can read a retained row or reconstruct the appropriate products. Later passes read a shrinking array of extension pairs. At the last layer both shifts use one read of the original words after the correction. No challenge is supplied by the host between graph nodes.

[Timings](../../results/count-descent/samples.csv) exclude compilation, input transfer and graph setup. Setup is measured once per graph and repeated as metadata in its sample rows. One warm-up per variant precedes twelve cyclic rotations per case. The same graph and buffer pool are reused. The event interval is device time. Sync includes the host launch and synchronization. Return also includes the fixed 32 KiB copy. [Main bytes](../../results/count-descent/cost.csv) sum histogram, short input if used, retained products and two logical pair buffers. The run preallocated the maximum arrays for all cases. Neither metric includes all CUDA or application allocations.
