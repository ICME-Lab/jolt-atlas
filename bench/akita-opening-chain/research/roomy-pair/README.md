# One opening for two independently checked MoE requests

[I0223](../../../../research/intents/I0223-roomy-pair.md) shares a row contraction, eighteen draws and a single Akita opening. [O0077](../../../../research/observations/O0077-roomy-pair.md) describes the CPU checks. The public [I0142 assets](../roomy/README.md) fix the small block-synthetic model. Each client computes its own integer operations, routing and output tests. The Rust pipe accepts equations from this local computation only. The peer supplies no equations to this client.

## Build the CPU audit

Run from this directory with absolute paths, a fresh WORK directory and the Python environment used for [I0142](../roomy/README.md). ROOMY_BUILD is the directory with its generated Cargo.toml. TRIAL is the public `send/trial` tree from that experiment. OUT is a fresh directory. Use Rust 1.99.1. The first build chooses a four-column gap profile and commits to the model. The second pins the resulting anchor. Compare against the archived registration before trusting any replay.

```sh
bash local.sh "$ROOMY_BUILD" "$TRIAL" "$WORK" "$OUT"
cmp "$OUT/pin.txt" ../../results/roomy-pair/pin.txt
export PYTHONPATH="$TRIAL:$PWD/../roomy" RAYON_NUM_THREADS=2 RUST_MIN_STACK=67108864
ulimit -s 65520
python3 -Bu dispatch.py "$WORK/pair" "$WORK/local" "$WORK/ordered" cpu 2 3
for i in 0 1 2; do
  for view in 0-roomy 1-new; do
    for file in request answer core bridges; do
      cmp "$WORK/proofs/0-$view/$file" "$WORK/ordered/$i-$view/$file"
    done
  done
done
```

## One public replay

Use the old archive for the public products and fixed registration. Supply the desired role, request and answer independently. The example below uses the archived values. For the second view set case to example and role to 1. No other proof, peer request, private weights or reused Rust process is needed. For verification alone, run prepare.py with ROOMY_BUILD and a fresh build directory, then compile its pair target directly with PAIR_PIN set from pin.txt.

```sh
case=roomy
role=0
client=$(mktemp -d)
tar -xJf "../../results/roomy/$case.tar.xz" -C "$client" "$case/registered" "$case/request" "$case/answer" "$case/bridges"
cp ../../results/roomy-pair/joint.akita "$client/$case/"
cp "../../results/roomy-pair/$case.core" "$client/$case/core"
python3 -B pair.py verify "$WORK/pair" "$TRIAL/kit" "$client/$case" "$client/$case" "$role"
```

## H100 comparison

On the Apple build host use LLVM, Zig 0.13.0 and the Rust musl and GNU Linux targets. The old manifest must match the [archived file](../../results/roomy/h100/inputs.sha256), including the original native and Akita executables. The payload contains public data only. Regenerate the i16 weights from the public generator and verify their hash before use.

```sh
ZIG=/path/to/zig bash linux.sh "$WORK"
python3 -B pack.py "$TRIAL" "$WORK" "$OUT"
```

Extract bundle.tar with `tar xJf` in an empty private directory on the H100. Give that directory and its contents to the unprivileged job user. As that user set `ulimit -s 65520` and run `python3 -Bu h100.py` from there. Retrieve results/ and run `python3 -B summary.py "$RESULTS" "$OUT"`. Each run uses one GPU and the same two 64-position requests, with 49 predictions apiece. The queue repeats all inference and proof steps and serializes delivery in request order. It has one GPU front end and one separate resident copy of the committed model for each Rust worker.

The process rate includes startup and teardown. The subsequent rate uses seven intervals between the eight file releases. The paired active rate starts when the first pair enters the prepared queue and ends at the last ordered write, so it includes filling and draining the queue. The worker phases overlap each other and the front end. The 5 ms sampler reports whole-device NVML usage and the simultaneous sum of RSS for the process and its children. Short peaks can escape sampling and shared pages can count twice. Registration and verification have separate measurement files. Keep these public intermediates and differences in security assumptions visible when comparing prover costs.
