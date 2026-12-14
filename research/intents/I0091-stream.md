---
id: I0091
from: [I0031, I0034, I0038, I0081, I0086, I0088, I0089, I0090, F0175, F0178, F0201, F0208]
keywords: [streaming commitments, causal replay, range tags, batched sumcheck, Akita openings]
---

# How much causal recomputation after generation can overlap with proving?

Arrange quantization digits in order across four tables covering 10 layers, 10 layers, eight layers and the vocabulary. Zero-pad each to 2²⁴ entries. Commit each table as it becomes ready. One huge table would increase the number of variables and leave the point undetermined until the final stage. Sharing a 24-variable point across four tables and checking their ranges with separate coefficients keeps the same number of sumcheck rounds. Handle widths and padding with a single nonnegative sum.

See the [batching conditions](../Akita/Stopped.lean). Sum the four signed matrices and combine the range distributions after multiplying each by its own random table coefficient. One set of [two-round aggregates](I0088-word-fold.md) suffices. Later folds read the original digits. Open each table’s final value. Some earlier state must therefore be retained.

Between the first commitment and the last token, we can record each table commitment. Sumcheck challenges remain unavailable until the model, request, all auxiliary values and commitments are fixed. Check whether streaming and saved files yield identical final proofs.

## Experiment

See the [reproduction instructions](../../bench/akita-opening-chain/research/qwen-fold/README.md) and [per-table records](../../bench/akita-opening-chain/results/qwen3-fold/checks.log). In two examples, one Japanese and one English, all proof bytes matched between a run saving all digits first and a batch run starting only from the registered model and finalized IDs. The first two table commitments completed immediately after layers 10 and 20 respectively. Computations after layer 28 produced the final two tables. The four commitments total 1,024 bytes. Reduction takes 24 rounds, followed by a single opening of 42 groups including weights.

As with the short tables, we read retained raw digits. After two rounds, the four extension field evaluation tables require 256 MiB in total. Four range tags leave the initial maximum variable count at 24. The integer sum of width violations is at most 2³⁰. Sharing simultaneous reflection across the 4096 four-cell patterns reduces range polynomial evaluations from 603,979,740 directly to 151,013,628. This comparison counts evaluations only.
