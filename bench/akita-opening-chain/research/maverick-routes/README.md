# Integer routing on the first archived Maverick batch

[I0228](../../../../research/intents/I0228-maverick-routes.md) asks whether the union of routes permits skipping weight reads. The comparison uses the [Ω archive](../../omega/README.md) and [FlashProve 9e2bdd8f](https://github.com/anthropics/FlashProve/tree/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c). Use the public inputs from [calibration.sh](../../omega/calibration.sh). No user model or conversation data is involved.

With an isolated work directory, point FLASH at that checkout and UNSEEN at unseen.bin. Run from this directory.

```sh
export PYTHONPATH="$FLASH/integrations/vllm/integer_model"
here=$PWD
out=$PWD/../../results/maverick-routes
tar xJf ../../results/omega/maverick.tar.xz -C "$work" config/policy.txt config/KL.bin
(cd "$work/config" && python3 -B "$here/parts.py" && cmp source.json "$out/source.json")
python3 -B pack.py "$FLASH" "$UNSEEN" "$work"
```

Only run the full probe on a provisioned GPU worker with capacity for 232.135 GB of incoming traffic. Unpack bundle.tar into an empty directory and use an unprivileged account with PyTorch, NumPy and a writable current directory. Run `python3 -Bu h100.py`. Copy the resulting results directory to `$out/h100` and use `python3 -B support.py "$out"`. The worker keeps compressed ranges temporarily in memory, checks every full shard hash and the digest of all 434 converted tensor checksums. It never writes the tensors. Only use outputs accompanied by a successful checked.json. The small check uses the existing [I0223](../roomy-pair/README.md) inputs with `python3 -B h100.py "$kit" "$inputs" ../../results/roomy/reference.json` from a temporary copy of this directory with the reference path made absolute.

Replaying the same integer products is a control for selection. The layer timer includes waiting for input, quantization, verification copies, diagnostics and synchronization at different points. File hashing and prefetch overlap computation. GPU counters cover PyTorch allocations, and the host high-water mark covers the process. These are not the measurement boundaries of an end-to-end proof.

The separate read diagnostic converts integer weights to binary64 and computes six short dot products along the output axis. It bounds the sum of absolute products by 8192 × 4095 × (2²² − 1). The device interval stops before direct integer spot checks. It omits field recombination, the local inputs, transcript and PCS. It does not generate a proof. The routed raw byte savings assume independently addressable experts and exclude the cost of authenticating them.

For the second implementation the full replay uses Linux memory-backed files for bounded prefetch. Independent receivers run only for in-flight ranges. Raw shard hashes still consume bytes in file order. Each layer warms up the official attention call three times on a side stream. The first input in the captured [CUDA graph](https://docs.pytorch.org/docs/stable/notes/cuda#cuda-graphs) must agree with its eager reference. The graph covers one complete causal request at a time. Feed-forward operations use up to twelve requests together. These operations are local to individual positions. The main process RSS excludes pages held only by receiver processes. No combined host peak is inferred from this measurement.

The disconnected and interrupted logs in the results directory lack final audits. They do not establish expert coverage, accuracy or relative performance.
