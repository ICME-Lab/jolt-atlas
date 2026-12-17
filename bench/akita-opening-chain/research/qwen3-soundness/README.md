# Device proof soundness measurements

Use Python 3.11 or later in the repository root. The following recomputes the complete call stream, offsets, application charges and native plan summaries using the captured data. It needs neither a GPU nor the weights.

```sh
dst=bench/akita-opening-chain/results/qwen3-soundness
python3 -B bench/akita-opening-chain/research/qwen3-soundness/ledger.py "$dst"
```

[Reader accounting and assumptions](../../../../research/observations/O0305-reader-schedule.md) describe which numbers can be used together. All rates are computed with rational arithmetic up to the final display logarithm. The two files `application.csv` and `openings.csv` are parameter envelopes. `reconciled.csv` and `phases.csv` contain observations for each checked history. The raw inputs are `draws.csv.gz`, `replays.csv`, `frames.csv` and `native.csv`. The first file expands to SHA-256 `d3a09a3cff39ce1c2b88c4f2e3ac5ce4c59dd461aacf8d27e91b3bb210aac655`. Field messages in `phases.csv` are attributed to the next draw. Bytes of the first seal include the magic. Frames use a four-byte length outside each body.

## Optional recapture

The reference sources are the [stage frozen for the release](../../../../research/observations/O0304-h100-kit.md). Use a clean prepared copy of that application with a single locked release build of the default hosted reader in its local `target`. The instrumentation compiles a staged copy with the same release dependencies. It traces every draw at the calling source line and every native frame, checks all packet hashes and predictions against the earlier measurements, then obtains the complete grinding plans from the caller's native catalog. A source edit that shifts call sites also requires review of the expected line numbers.

```sh
src=bench/akita-opening-chain/research/qwen3-soundness
truth=bench/akita-opening-chain/results/qwen3-device
python3 -B "$src/capture.py" "$prepared" "$scratch" "$out" "$plan" "$packets" "$truth" "$requests" "$registration"
python3 -B "$src/ledger.py" "$out" "$scratch/draws.csv"
```

Use new scratch and output directories. Supply the trusted device registration and packet and request directories. The local plan is a JSON array in `replays.csv` order. Each record has the fields `control` and `name` matching the control and case, plus `file` and `input` giving paths relative to the respective directories. Full binary histories are kept outside Git. Recapture requires those separate inputs. Checking the arithmetic of the committed trace does not.

## Model envelopes

Use the registered integer model directory from [preparation](../../../../qwen3-proof/README.md), NumPy and the separate public registration. The [model report](../../../../research/observations/O0306-integer-envelope.md) uses no response or proof packet. When the converter's bounds file is present, the last step checks every one of its rows against the independent computation.

```sh
python3 -B "$src/integers.py" "$model" "$registration" "$dst"
```
## Query sensitivity

```sh
src=bench/akita-opening-chain/research/qwen3-soundness
python3 -B "$src/owners.py" "$dst"
```

This reruns the ledger and computes the [conditional scenarios](../../../../research/observations/O0307-query-budgets.md) using the same schedule and the alternative projections. The budget for common failures and the completion allowance are hypotheses. No end-to-end or native security claim is made.

## Paired GPU measurements

Use the [H100 experiment](../../../../research/observations/O0309-paired-device.md) to compare the cost of the three explicitly requested formats. The summary needs only the committed tables.

```sh
python3 -B "$src/profile_summary.py" "$dst/paired"
```

For a new run, use a prepared application and the public replay controls for the 16 run-66 histories plus the seven invalid ID tapes. The separate plan is the same one used for capture. The first two arguments to `profiles.py` are the prepared control directory and a new staging directory. Place all eight layouts and setups in the latter's `plan` directory. Adapt the paths to the local model volume. The worker expects the verified registered model and an unprivileged CUDA process. Use an independent reader binary after retrieving the results.

```sh
bench=bench/akita-opening-chain/research/qwen3-device
truth=bench/akita-opening-chain/results/qwen3-device/run66
python3 -B "$src/profiles.py" "$controls" "$stage"
python3 -B "$bench/pack.py" "$app" "$stage/plan" "$bundle" 23 24 25 26 27 28 29 30 --author
# Run the bundled h100.py on the prepared H100 and retrieve results to "$raw".
python3 -B "$src/paired_reader.py" "$reader" "$truth" "$dst" "$plan" "$stage" "$raw" "$scratch" "$out"
python3 -B "$bench/collect.py" "$raw" "$scratch" "$stage/bench.json" "$out"
python3 -B "$src/profile_summary.py" "$out"
```

The archived worker used `--cache` for the verified setup files. The initial run under `paired/initial` retains one incorrect shape choice for provenance. Only the corrected run is used for the reported medians. The original capture code still expects the frozen V1 sources from O0304.

## Native channel and verifier completion

Use the recorded `moves.csv`, `duplex.csv` and `streams.csv` with the reader and GPU tables.

```sh
python3 -B "$src/completion.py" "$dst"
```

For a fresh trace use a new scratch directory, the [three-format application](../../../../research/observations/O0310-replay-profiles.md), the local copy of the locked spongefish 0.8.0 package, the review JSON with the run66 input paths, and the packet directory matching the verified digests. This stages diagnostic copies of the application, Akita and spongefish. The typed trace also checks the order of work sites against the parent directory’s `native.csv`, and uniqueness of the observed per-packet bindings.

```sh
python3 -B "$src/channel.py" "$app" "$spongefish" "$scratch" "$registration" "$review" "$raw" "$dst/paired" "$dst/native-channel"
python3 -B "$src/completion.py" "$dst"
```

See the [native channel observations](../../../../research/observations/O0311-native-channel.md) for what each count covers. The headroom table uses fixed-budget residual probability exponents.

## Work comparison

```sh
python3 -B "$src/owners.py" "$dst"
python3 -B "$src/completion.py" "$dst"
python3 -B "$src/work.py" "$dst"
```

[Work-factor interpretation](../../../../research/observations/O0312-work-factor.md) gives the hypotheses, formulas and limits. The last command also checks `native-channel/gates.csv` against every frame. The files under `work/` contain conditional upper bounds and comparisons to a linear envelope. A pointwise ratio can differ from a global work factor. The paired-only row is just one term, with no common losses. A negative room is a deficit, and a blank native ceiling indicates that even the independent application rate is above the chosen limit.
