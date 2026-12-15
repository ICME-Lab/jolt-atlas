# Application work and Akita work

The [typed opening report](../../results/guard-budget/pcs.csv) uses the existing production schedule at the pinned [Akita revision](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/specs/transcript-grinding.md). Keep the folding extractor cost, queries and search candidates separate. A field site of loss d and w work bits contributes d / (q · 2ʷ) to this local model, with q = (2⁶⁴ − 59)². The corresponding sparse group uses the plan's challenge-set size. Nonce width bounds the representation and search space. It does not set the security parameter. The fold branch multiplier does not appear as a number of honest trials.

## Reproduce the accounting

Use the absolute paths of the standalone source directory, the Q10 result tree and the per-case public directories as SRC, RESULTS and PACKETS. Start in this directory with a fresh temporary directory TMP. The [public control](../score-options/README.md) details the input layouts. Keep the recording build out of time comparisons.

```sh
python3 ../causal/record_events.py "$SRC" "$TMP/record"
python3 plan.py "$TMP/record"
(cd "$TMP/record" && cargo +1.99.1 build --locked --features audit --release --bin akita-fold-check)
python3 rates.py "$RESULTS" "$TMP/ledger"
```

For a fresh plan replay use the recording binary on ordinary scoresall proofs in p54, p216, wiki00, p1024, p1001, pmax and on the folded pmax control. Use the [reader environment](../score-options/README.md), set AKITA_PHASES=1 and save both output streams in LOGS under the case name with suffix .log. Use folded.log for the last. Run `python3 openings.py "$LOGS" "$PACKETS" "$COVER" "$TMP/typed"`. COVER contains pmax/public. The script parses the actual opening bytes under the typed schedule. The [run descriptions](../../results/guard-budget/plan.csv.xz) and [individual nonces](../../results/guard-budget/binding.csv.xz) can be read with Python's lzma module. Each digest identifies its state-opening file.

## Reproduce the conditional prices

[rates.py](rates.py) joins the observed challenge order with tree degrees and local visibility charges. The late pair uses a single work word. Of 4,530 challenge calls, 260 have assumed losses. Each scenario uses the larger of its stress parameter and arity there. The code uses exact integer comparisons and rational arithmetic until converting to log₂ for display.

- The shifts strategy pays only for the two large comparisons. The priced strategy pays for each listed application challenge of positive difficulty.
- The fresh column maximizes the local charge. The replay column sums once over the sites and adds a hypothetical 2⁻¹⁶⁰ codec debit per listed draw. H20, H24 and H28 add 2²⁰, 2²⁴ and 2²⁸ fresh queries charged at the maximum plus that codec term.
- The mean trial sensitivity uses H equal to the untruncated expected nonce candidate count. It excludes unguarded draws and repeated fold work. Hmax100 is the largest additional allowance in this calculation consistent with 100 bits, or −1 if the fixed total already fails.
- [F1402–F1418](../../../../research/Akita/GuardBudget.lean) explain the two-price limitation. The half-size scenario changes the two losses without changing the other work or the layout. It is an accounting comparison only.

## Run the isolated priced reader

This reader expects exactly the measured p1001 shape, ordinary full vocabulary, reduced inner edges and the table bound before each part. It is a diagnostic. Use fresh paths and the plain standalone source with the matching revision.

```sh
python3 ../causal/record_events.py "$SRC" "$TMP/events"
python3 apply.py "$TMP/events" "$RESULTS/guard-budget/application.csv" "$TMP/reader"
(cd "$TMP/reader" && cargo +1.99.1 build --locked --features audit --release --bin akita-fold-check)
python3 ../score-options/archive.py read scheduled "$TMP/reader/target/release/akita-fold-check" "$TMP/checks"
```

The same apply command on the plain Metal source without event instrumentation produces the measurement build. Use the original Metal linkage and the ordinary window-prefix-20 catalog. Run compare.py for scoresall p1001 with AKITA_TREE_EDGE=reduced and AKITA_SHIFT_WORK set to joint-116, joint-120, joint-124 or joint-128. Preserve each run as WORK/pTARGET with the reader output in events and the case directory p1001. Put compare.csv in a fresh TARGET subdirectory under an output tree containing application.csv and rates.csv with the adjacent score-options results. Run `python3 receipts.py "$WORK" "$OUTPUT"` to verify all positions, prices and wire lengths. The [four receipts](../../results/guard-budget/receipts.csv) record one deterministic first hit per transcript. The [negative tests](../../results/guard-budget/reject.csv) include selected nonce encodings in every part with work and both large comparisons.

Each trial also includes an unmodified Akita proof. The stress assumptions, possible inconsistency between different prefixes, idealization of work and hash calls, relation soundness, SIS estimate and the costs of extraction all need their own analysis. Neither a target value nor a timing receipt certifies a full proof at that number of bits.
