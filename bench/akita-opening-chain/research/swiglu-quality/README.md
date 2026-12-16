# Delayed projection and spherical rows

Use the [local Qwen3-0.6B checkpoint and environment](../grid-quality/README.md), [diagonal certificate](../virtual-mlp/README.md), [unit-reasoning outputs](../unit-reasoning/README.md) and the 1063 BF16 generations of [quality-confirm](../quality-confirm/generate.py). Keep the sibling directory layout. TEST is the WikiText test parquet used by the loader. GSM points to the GSM8K test file. WORK is the absolute scratch parent. The fixed panel relies on locally generated text. The reference digests must match.

```sh
set -e
d="$WORK/swiglu-quality"
r=../../results/swiglu-quality
mkdir -p "$d" "$r" "$WORK/answer-proof"
ln -sf "$GSM" "$d/test.parquet"
python3 -B ../answer-proof/freeze.py "$ROOT" "$WORK/quality-confirm" ../../results/answer-proof "$WORK/answer-proof"
clang++ -std=c++17 -Wall -Wextra -Werror -O3 -shared -fPIC support.cpp -o "$d/support.dylib"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -Bu panel.py "$ROOT" "$TEST" "$d" "$r"
python3 -Bu pilot.py "$ROOT" "$TEST" "$d" "$r" v16 defer s16
```

In a fresh directory the [panel](panel.py) exports static v16 operands plus layer-first H and Y rows for the [native checks](../swiglu-proof/trials.py). Keep those binary files, the generated sequences and any per-request scratch outside version control. Use new scratch for changed arithmetic. The integer weight hashes are checked against [diagonal.csv](../../results/virtual-mlp/diagonal.csv). A C++ census counts distinct raw signed keys, including those outside the largest dense interval, and cross-checks the first sample of each variant against NumPy.

The [arithmetic](model.py) uses [I0443](../../../../research/intents/I0443-virtual-swiglu.md). The defer case keeps the original g26 normalized rows, Gate and activation. It combines the raw Up dot with the activation, applies Down, then rounds once to residual units. v15, v16, v17, v18 and v20 use the matching Gate in the [grid](../virtual-mlp/diagonal.py) with diagonal inputs, reciprocal shift 16 and folded gains. The Q10 label is nearest SiLU on the grid with zero and linear tails outside ±16, capped at +32. All signed nearest operations break ties toward positive infinity. s16 and s17 additionally round Up and the product to Q10. A split at 22 bits lets the local integer kernel evaluate the wide Down input. Check selected complete output dots with host integer products. The independent proof author uses its own 23-bit split, whole-row sphere and range checks.

[Fixed targets](../../results/answer-proof/fixed.csv) include every supplied response token. KL means D(BF16 ∥ candidate) in nats. NLL scores just the supplied token. The reference is conditioned on the same prefix, with a one-nat top-two margin for the high-margin subset. The [report](report.py) weights by target counts with whole-request resampling. The [generation pilot](pilot.py) reuses the 256 development problems and sampler, checks all saved BF16 and g26 control statistics and scores the preassigned variant in its own trajectory. It uses the exact empirical paired bootstrap from [compare.py](../quality-confirm/compare.py). The 256 development questions and 1063 independent reference questions are disjoint. A generated response length is never credited as a proof speedup.

Run the three labels in the order shown. v16 was the primary generation contrast. The two extra arms were fixed after the initial comparison and before generating either. For each question compute the two changes in strict correctness, v16 minus s16 and defer minus g26. Resample the entire four-arm tuple jointly using the empirical integer distribution of the difference of changes. [O0171](../../../../research/observations/O0171-generated-swiglu.md) separates this analysis from the earlier comparison.
