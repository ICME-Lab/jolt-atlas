---
id: O0200
from: [I0443, I0453, I0454, I0459, I0487, F3019, F3316, F3317, F3318, F3319, F3320, O0179, O0181, E03467, E03468, E03469]
keywords: [Qwen3, SwiGLU, fixed norm, polynomial obstruction, integer output, uniform error, cubic approximation]
---

# Fixed-radius integer inputs exclude a single cubic for every tested FFN output

For each of 28 layers of the [Qwen3 v16](O0170-swiglu-quality.md) arithmetic, use a=0,…,1023 with b=a+1 and c=a+2 modulo 1024 on the [integer circle](../intents/I0487-cubic-circle.md). Keep all 3072 hidden channels. Invoke the same gate table, tail, cap and final Down rounding. For each of the 1024 output components evaluate the mass of its ten rounded codes.

The [layer scan](../../bench/akita-opening-chain/results/cubic-circle/layers.csv) found 27937211 of 29360128 absolute masses above 84. All 28672 layer-output pairs have at least one such circle. For each such observation, any replacement consisting of a real polynomial of total degree at most three in the same normalized inputs followed by one rounding must disagree somewhere on that circle. In 141653 circle-output pairs from 12 layers the integer error must reach at least 1024 codes. These counts concern overlapping input configurations.

On zero-based layer 27, a=0, b=1, c=2 and output 35, the mass was 349411570, forcing at least 2079831 codes of absolute error. [All ten values](../../bench/akita-opening-chain/results/cubic-circle/witness.csv) and their raw numerators are included for the largest case per layer. The [independent scalar pass](../../bench/akita-opening-chain/research/cubic-circle/README.md) matched all 280 selected outputs. F3320 verifies the numerical implication conditioned on those values.

These are legal inputs of the local integer normalizer. They concentrate almost all energy on at most two channels. They give no frequency estimate, downstream quality change or obstruction to a rule retaining a nonlinear subset or using intermediate rounded features. No change was made to a request.
