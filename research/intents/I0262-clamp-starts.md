---
id: I0262
from: [I0001, I0242, I0244, I0250, I0259, I0261, F1614, F1615, F1685, F1690, F1692, E02137, E02141]
keywords: [Maverick, rotary embedding, query key value, QKV, signed quotient, clamp, width flag, typed lookup, Akita]
---

# Can the unused gate capacity check every input of attention?

The aligned low word of [I0244](I0244-aligned-shift.md) determines a field value G. For Q and K the desired integer quotient is floor(G/2048). For V use G directly. The quotient must lie in [−32768,32640) and its value clipped to [−2047,2047] enters [attention](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/model.md#6-attention). A direct table for all Q and K keys would need 133,955,584 entries. The separation of output and remainder tests in [zkLLM](https://hongyanz.github.io/publications/CCS_zkLLM.pdf#page=6) suggests looking for smaller exact relations here. The [gate construction](I0261-gate-intervals.md) has room for only 16 more occurrences and 428 more rows.

For each inner quotient A in [−2048,2048), use j=0 and c=clamp(A). Partition the outer quotients into blocks beginning at multiples A of four with j=1 and c=clamp(A). The extra singleton at −2048 aligns both outer intervals. Put m=2048 for Q/K and m=1 for V. Check

    G = m A + R
    (2,A,j,c) is a permitted start
    (kind,R,j,0) is a permitted residual with 0 ≤ R < m(1+3j).

Use kind 3 for Q and K, and 4 for V. Use the same j in both lookups and bind all four columns. For every accepted start the complete quotient interval must give c. Test negatives by floor division, including the smallest allowed G. Establish exact recovery from the low-word equation for the measured shifts, conditional on the operand bounds. Check that all positions agree with the reference arithmetic, including the layers without rotary encoding.

## Reclaiming public rows

A SiLU table can already be constant well before its high byte reaches the clamp. Change the central interval in g=gw+128 to [−16640,16640). Replace just the positive unit-slope base by −16128 and apply the same reflection. Test the two longer plateaus. Ensure that the interval up to 82048 still overlaps the slope-two interval starting at 65280. This would leave 98,900 gate and scalar rows. Check whether 19,424 starts and 10,245 residuals fit with the existing digest scheme, bit checks, two poles and one trace opening per layer. All table changes require fresh binding.

## Accounting

Compare 62 live roles with the previous 48. Test the last copy correction on the new support, the folded table at independent points and changes to either instance of j. Measure the additional terminal and proof data, peak memory including overlap, online and verification costs. The statement still needs a proof of the normalized operand, the score and attention output computation and the residual increments. Investigate using both bounded norm inputs and the adjacent state to bound the increments without adding ten top-digit tests.
