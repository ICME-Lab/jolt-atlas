# One trace proof in flight

[I0255](../../../../research/intents/I0255-overlap-trace.md) changes the scheduling of the [live trace](../live-trace/README.md). The same Rust process consumes a commitment, statement, partials and all response callbacks in exactly their previous order. The inputs of the next layer are fixed without consulting the proof bytes. Only the first response returns control to inference. Keep the signed source in the suspended Python frame until the prover finishes, including any retries. Reclaim the frame before the next commitment is submitted. The final pending proof is drained after the common model reduction.

Use the complete extracted 48-layer serial worker as PRIOR. Use an empty scratch directory for WORK. Use the same Python, PyTorch, compiled helpers and guarded worker as in the serial replay.

```sh
set -eu
mkdir -p "$WORK/send"
python3 -B package.py "$PRIOR" "$WORK"
tar xJf "$WORK/bundle.tar" -C "$WORK/send"
(cd "$WORK/send" && shasum -a 256 -c inputs.sha256)
python3 -B control.py "$WORK/send/live.py"
```

Only live.py and trace.py change in the manifest. The offline control supplies artificial callback and proof messages. The real replay includes the same device and signed-response checks as the serial worker.

Measure request_s from sending the statement through the first signed response, overlap_s from that point until checking for more work, and wait_s from resumption through proof receipt. opening_s is request_s plus wait_s. The elapsed overlap window can include both CPU work and a blocked pipe. Exclude the cost of draining from the subsequent commitment interval. The complete online interval includes all waiting, retries and writes.

Repeat the [CPU audit and client checks](../live-trace/README.md#wire-and-verification) with PROFILE=all and pub pointing to the new h100 folder. Retain the live-trace directory as the trusted catalog. Then run from this directory.

```sh
python3 -B compare.py ../../results/live-trace/all/h100 ../../results/overlap-trace/all/h100
```

Check equality of application statements independently of the PCS encodings. No assertion depends on timing or byte equality of randomized proof outputs.
