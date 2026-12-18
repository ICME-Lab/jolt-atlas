---
id: I0649
from: [I0432, I0609, I0612, I0623, I0624, I0625, I0628, I0645, F4263, F4264, F4265, F4266, F4267, O0332, O0333, O0336, O0350, E04635]
keywords: [Qwen3.5-0.8B, Gated DeltaNet, rational scale, value column, head precision, integer allocation, recurrent decoder]
---

# Does the first recurrent head budget work at every depth?

The [first block](../observations/O0333-column-plan.md) used integer scales tᵢ with aᵢ tᵢ=64G for powers of two aᵢ. [F4263](../Akita/ChannelScale.lean) also holds when aᵢ is a different positive integer or tᵢ is rational. The state still uses only the bounded integer obtained by rounding tᵢ Vᵢ with positive half ties and clipping to ±4096. At fixed R=512 the stabilizer permits G through 2048 while the energy permits Σ aᵢ²≤417. In particular one coordinate cannot exceed 17 if the other 127 pay at least one.

## Before test propagation

For each of the 288 value heads take peaks Pᵢ over the four WikiText-2 validation windows of [O0333](../observations/O0333-column-plan.md) on the continuous checkpoint path. Freeze before reading the new held metrics. Impose 5·64GPᵢ≤4·4096aᵢ. Compare the largest G on a common scale, with aᵢ from powers of two, with all positive divisors of 64G or with arbitrary integer aᵢ. Also compare the deterministic proxy Σaᵢ²/G² for column rounding variance, without assuming rounding errors are actually independent. If divisibility is required then the allowable set is not monotone. Search every G. Use exact cross multiplication to compare the objective and the smaller G on ties. Record every failed guard.

## At held prefixes

Test the state update with the registered innovation primes, a fixed exponent window and the weighted Q11 post-write direction over all 18 recurrent blocks. Keep the drive and remaining operators explicitly specified. Compare to the [continuous recurrent path with integer FFNs](../observations/O0350-ffn-transfer.md) and to the checkpoint reference. Price clipping, key-window changes, the old first block map and any failure of a guessed horizon separately. A rational scale can change table and range verification even when the post-write read is identical. No quality on Qwen4 follows from these trials.
