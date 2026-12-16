# Paired behavior of proof-oriented Qwen3 grids

See [O0136](../../../../research/observations/O0136-grid-quality.md). Use the [local base checkpoint](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) with its tokenizer and the [WikiText-2 raw test split](https://huggingface.co/datasets/Salesforce/wikitext/blob/main/wikitext-2-raw-v1/test-00000-of-00001.parquet). Hashes are checked. Use the same Apple silicon environment as [the recorded versions](../../results/grid-quality/context.json), Python 3.12, and the C++17 conversion from [digit-budget](../digit-budget/README.md). Set WORK to an empty parent directory, MODEL and TEST to absolute paths.

```sh
set -eu
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$WORK/digit-budget" "$WORK/grid-quality" "$WORK/results"
clang++ -O3 -std=c++17 -dynamiclib ../digit-budget/allocate.cpp -o "$WORK/digit-budget/allocate.dylib"
python3 -Bu run.py "$MODEL" "$TEST" "$WORK/grid-quality" "$WORK/results"
python3 -B paired.py "$WORK/results"
```

The scratch directory retains full-vocabulary reference log probabilities and finished arms. Use new scratch space after changing inputs or arithmetic. No checkpoint, token corpus or full logits belong in the results. The BF16 digest is for the checkpoint file. Other [weight digests](../../results/grid-quality/weights.csv) cover the rounded projection codes. Q10, mixed and their floating-point controls share these codes exactly. See [the historical Q10 replay](../../results/grid-quality/replay.json).

## Evaluation

- [run.py](run.py) uses the tied language-model head, full attention, prompt chunks of up to 128 and the [fixed-point runner](../../../qwen_precision_sweep.py). MLX-LM computes the BF16 reference. The two floating-point grid controls use exactly BF16-representable replacements of only the seven projection tensors. Integer arms use Q10 embeddings, normalization gains and activations unless specified by an operator. Round by adding half then taking the floor. No integer arm is obtained by requantizing another grid.
- Concatenate test rows with no added whitespace. For i = 0 through 23 use offsets 88000 + 8000i, with lengths 512, 1024 and 2048 in rotation, a fresh cache each time and labels for the last 128 positions. The historical data at 54000 and 76000 are a separate regression test.
- [Windows](../../results/grid-quality/windows.csv) use natural logarithms and FP32 logits for log probabilities, with the entire vocabulary. KL is from the base to the candidate. Strong means a top-two base logit gap of at least one. Changed counts a new top token relative to the base. [Paired intervals](../../results/grid-quality/paired.csv) are for a minus b. Loss and KL use nats, changed and correct use percentage points. Resample eight whole windows with replacement within each length, with shared indices across arms, 20000 replicates and seed 98652. This is descriptive uncertainty for the sampled text. There is no adjustment for selecting from several arms.
- [Generations](../../results/grid-quality/generation.json) include eight chat tasks with thinking disabled and two completion-style retrieval tasks from [the earlier prompts](../../../qwen_fixed.py). Use greedy selection with a 64-token cap and the two stop tokens 151643 and 151645. The reported emitted count includes stop tokens. Require an observed stop and an exact case-sensitive match after stripping outer whitespace. Flag any repeated contiguous eight-token span. Retain truncations and raw responses, with asterisks escaped in JSON. This demanding format check does not score semantic correctness.

The experiment measures inference behavior. It does not establish the absence of overflow on arbitrary requests or include a proof, GPU timing comparison, model registration or paid compute.
