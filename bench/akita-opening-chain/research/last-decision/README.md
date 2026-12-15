# A checked first maximum in the last trace

[I0257](../../../../research/intents/I0257-last-decision.md) includes the unrounded vocabulary decision in the existing last trace. The [integer bounds](../../../../research/Akita/LastDecision.lean) use the symmetric 2,047 input clamp and 4,096 as the absolute model bound. They assume the projected identities and the bit tests. This experiment checks those identities for the [binary-count replay](../binary-trace/README.md) and retains its limits on transcript security and on the rest of the inference.

## Statement and layout

Each recipient supplies their expected token ID. The prover supplies an eight-byte little-endian signed score, constrained to the model bound. The client rejects an out-of-range ID, an out-of-bound score or a malformed record. It combines its own final early history, ID and score in [bind](decision.py) before generating head projection weights. Both projections, the decision and the last count proof precede the final trace mixture. The model proof uses the same projection. A new domain and 215-polynomial trace catalog apply to all layers.

The trace still uses 24 slots and 16 planes of 1,024 features by 1,024 times per polynomial. Within a slot, planes 0 to 132 have the same meanings as in the count experiment. On layer 47, [decisionD](decision.cu) places 37 digit planes of width 262,144 at linear offsets starting at 133 times 1,048,576. At active ID i other than the selected ID w the stored integer equals score minus logit i minus the indicator of i < w. The public coefficient vanishes at w, so the selected logit must equal the score. Earlier ties are impossible. The final active block covers 320 of its 1,024 rows. Input digits begin immediately after the gap planes. Eleven nonnegative and eleven subtracted digits have stride 8,192 and use 5,120 coordinates each. The unused coefficients are zero. All ten additional physical planes of this layer participate in the random bitness check. Neither zero padding nor a unique decomposition is required.

Use the same geometry on earlier layers and charge its work. The ten new planes have no meaning on them. There are 150 terminal reads per slot, seven of which read the address bits at fixed feature indices. The trace cost is 14,388 or 13,236 bytes per layer before the PCS proof. The side message includes 48 high corrections, 276 local inputs and the two head evaluations, all checked. No raw logit list is sent. The public token, slot order, model pin and verifier data remain part of the statement. The score is disclosed.

## Reproduce

Use the [toolchain and network setup](../live-trace/README.md#build) from the earlier controls. Set PRIOR to the unpacked validated binary-count worker, WORK to a fresh absolute path, AKITA to the pinned checkout and LINKER to the Zig linker. Use Clang 19 as clang++ below.

```sh
set -eu
here=$PWD
mkdir -p "$WORK/send"
ulimit -s 65520
export RAYON_NUM_THREADS=2 RUST_MIN_STACK=67108864
bash build.sh "$AKITA" "$WORK/local"
python3 -B "$WORK/local/sparse.py" "$WORK/local/pool" "$WORK/local"
ZIG="$LINKER" bash build.sh "$AKITA" "$WORK/linux"
python3 -B kernel.py "$WORK/trace.cu"
clang++ --cuda-device-only -O3 -ffp-contract=off -std=c++17 -x cuda --cuda-gpu-arch=sm_90 \
  -S -nocudalib -nocudainc -Wall -Werror -I. -I../single-root -I../model-opening "$WORK/trace.cu" -o "$WORK/model.ptx"
clang++ -O3 -ffp-contract=off -std=c++17 -x c++ -shared -fPIC -I. -I../single-root -I../model-opening \
  "$WORK/trace.cu" -o "$WORK/host.so"
python3 -B package.py "$PRIOR" "$WORK"
tar xJf "$WORK/bundle.tar" -C "$WORK/send"
sed 's/np.zeros(129,/np.zeros(143,/g' ../live-trace/control.py > "$WORK/send-control.py"
(cd "$WORK/send" && shasum -a 256 -c inputs.sha256 && PYTHONPATH=. python3 -B "$WORK/send-control.py" "$WORK/host.so")
(cd "$WORK/send" && PYTHONPATH=. python3 -B "$here/control.py")
```

Launch the worker with the [volume and lifecycle checks](../volume/README.md#automatic-idle-detection). The [eight-slot pilot](../../results/last-decision/pilot/driver.log) ran out of device memory on layer 5. Regenerate that pilot by retaining the original fixed batch size in reunite.py. The revised occurrence prover processes dense layers in groups of eight slots, routed layers in groups of six and the last layer in groups of four. Histograms, per-slot histories, trace and model order remain unchanged.

## Local verification

Set OPENING to the CPU model opening verifier and TARGET to a disposable absolute directory. The auditor independently checks all slots. The two isolated recipients take their IDs from the earlier replay. Each needs only its own messages, the supplied model pin and associated public registration and catalogs.

```sh
set -eu
ulimit -s 65520
export RAYON_NUM_THREADS=3 RUST_MIN_STACK=67108864 PYTHONPATH="$PWD/../early-inputs"
root=../../results/last-decision
pub="$root/all/h100"
pin=37891bd32838bb113b00f02de067a51e9159991d2fe6e67b130e15daa3e885c5
python3 -B reader.py "$WORK/cpu"
python3 -B "$WORK/cpu/read.py" audit all "$pub" "$pin" "$WORK/local/pool" "$root" "$TARGET"
for s in 0 23; do
  winner=$(python3 -B -c 'import sys,json;print(json.load(open(sys.argv[1]))["tokens"][int(sys.argv[2])])' \
    ../../results/early-inputs/h100/trace.json "$s")
  python3 -B "$WORK/cpu/read.py" client all "$OPENING" "$WORK/local/pool" "$root" \
    ../../results/single-root "$pub/registered.bin" "$pin" "$s" "$TARGET" "$winner"
done
```

The head calculation uses a bounded committed input. The experiment leaves its connection to the final normalized state open. The other local nonlinear, range, residual, routing and embedding equations, a complete soundness calculation and privacy remain separate questions.
