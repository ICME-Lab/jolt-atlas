# Replaying zero-plateau displacements

Use the original [generation setup](../quality-confirm/README.md) with all six unit tables, its full scratch cache, and [the frozen response file](../answer-proof/freeze.py) in a sibling directory. With WORK as the parent, run

```sh
set -e
mkdir -p "$WORK/repair-history" ../../results/repair-history
python3 -Bu scan.py "$QWEN" "$WIKITEXT_TEST" "$WORK/quality-confirm" ../../results/repair-history
```

The script matches question, prompt and response hashes, the sorted task list, the checkpoint's units and the six regenerated table digests. It runs Group17p10 at every input of every fixed pair. In the generated arm it recomputes exactly the 316 histories exceeding the 17-bit contract and checks their peak gaps against the original cached rollouts. The other 747 original peaks imply zero such sites. The reduced-width check uses only fixed inputs.

Use the [displacement rules](../../../../research/intents/I0499-repair-history.md) and a one-byte tag, then the unsigned LEB128 count on nonempty sets. A direct list packs positions using ceil(log₂ N) bits each among N live occurrences. A subset rank instead uses ceil(log₂ binomial(N,k)) bits. Multiple displacement classes, if needed, include a LEB128 maximum class and fixed bits per selected site. Interval alternatives are for a single nonzero class. Encode a starting position and ceil(log₂ T) additional bits for length less one. Start a new interval exactly when a forbidden gap separates two forced sites. A column layout uses the same row-major index for the first site and a length in the transposed direction. The best byte column takes a minimum per request. These are encoding lengths only. They exclude ranking and decoding costs, framing of the containing proof and evaluation of the sparse weights.

See [histories](../../results/repair-history/histories.csv), [affected heads](../../results/repair-history/heads.csv) and [panel totals](../../results/repair-history/summary.csv). The separate generation comparison retains its original eligibility rule.
