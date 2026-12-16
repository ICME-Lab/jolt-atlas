# Independent generation comparison

Use the checkpoint, pinned GSM8K data, WikiText setup and MLX environment from the [pilot](../unit-reasoning/README.md). Keep the scratch and repository siblings used by [the six units](../unit-calibration/README.md), [context masks](../sink-quality/README.md) and [common mass](../common-quality/README.md). Set WORK to the absolute parent of the scratch directories. GSM is the local main test Parquet file. For a new run start with an empty quality-confirm directory.

```sh
set -e
d="$WORK/quality-confirm"
r=../../results/quality-confirm
mkdir -p "$d" "$r"
ln -s "$GSM" "$d/test.parquet"
python3 -Bu generate.py "$QWEN" "$WIKITEXT_TEST" "$d" "$r"
```

The frozen choices are in E03049 and E03050. Ranks 256 through 1318 in ascending SHA-256 order exclude all pilot questions. The task digest is `eca272df8e3cec914fb3ce26759c9a40083472587132bf51d2d79575f84d20ae` after sorting by prompt length and then rank. Use the same non-thinking prompt, seed 2979, temperature 0.7, top 20, retained mass 0.8 and 512-token cap on every arm. The local batch cache contains token IDs. The repository keeps the prompt question digest, response token digest, length, grades and attention counters. Reusing a cache requires the same code, data and environment.

A strict success requires a stop and the correct numeric final boxed expression. The last numeric literal is secondary. For the direct attention variants the primary comparison additionally requires every real gap on the complete scored history to fit below 131072. For common mass use the shifted address. Neither reference BF16 nor the Q10 control uses this screen. Report grades before and after the test. An address test alone gives no proof of other constraints.

[compare.py](compare.py) recomputes the paired percentile interval by the exact integer coefficients of (loss + tie·X + gain·X²)ⁿ. It separately inverts two one-sided binomial tests per direct comparison to obtain a conservative simultaneous lower endpoint. All six comparisons remain in that family. [Saved outputs](../../results/quality-confirm/) include diagnostics from the earlier counting plan. Under E03098, free-generation lengths, site counts and per-success columns cannot score proof efficiency. For the proof comparison use the fixed sequences recorded by [freeze.py](../answer-proof/freeze.py).

The statistical report can be regenerated without MLX or new generations. In this directory with NumPy installed run

```sh
python3 -B -c 'from pathlib import Path; from compare import report; report(Path("../../results/quality-confirm"))'
```

To check the local generations against the saved results, run

```sh
python3 -B audit.py "$r" "$d" "$QWEN"
```

The [independent check](audit.py) decodes the cached replies, grades them against the test file and checks the digests and membership flags. It evaluates the binomial tails directly on the grid and packs the bootstrap polynomial into an integer with 11693 bits per coefficient. Each coefficient is at most 1063¹⁰⁶³ < 2¹¹⁶⁹³. The [check output](../../results/quality-confirm/audit.log) covers all primary comparisons.
