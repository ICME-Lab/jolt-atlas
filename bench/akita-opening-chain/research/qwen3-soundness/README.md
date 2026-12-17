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
