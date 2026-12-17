---
id: I0625
from: [I0001, I0424, I0450, I0555, I0583, I0608, I0609, I0612, I0623, I0624, F4121, F4156, F4254, F4261, E04462, E04463]
keywords: [Gated DeltaNet, vector quantization, mixed precision, channel scale, outliers, query radius, direct read, energy, stabilizer]
---

# Can the query radius pay for a few large value channels?

The first trained projections suggest a trade between error at small values and clipping large ones. Use the same clipped absolute integer bound of 4096, constant gain 16 and [key-window recurrence](I0623-key-window.md). Let the encoder for value channel i have scale tᵢ. Choose one positive G per value head and fixed positive integer multipliers aᵢ with tᵢ aᵢ=64G. The state still processes the unmodified small integer codes. Replace only the input to the final direction check by xᵢ=aᵢ lᵢ, where l is the [post-write read](I0609-direct-query.md). This restores its physical units exactly on that same approximate trajectory. In a floating recurrence with the same drives, each column evolves independently. Rounded innovations, value rounding and saturation can still change the trajectory.

## Recover one stabilizer

Put M=512sR. Each raw read uses physical denominator M·16·tᵢ·√128. The weighted read thus uses M·1024·G·√128, giving exactly the earlier stabilizer with gain G. The [direct certificate](../Akita/QueryRadius.lean) consumes an energy cap and a separate stabilizer budget. Once energy is bounded it can take c=1 for this second check, even at 4096 steps. In particular R=896 allows 1≤G≤1170 at every mantissa, including any common integral value scale 64,128,…,74880 in steps of 64.

## Spend the spare energy

Under the same column bound 4646000 at the original state gain, it suffices that

    (512·511·R·4646000)² Σᵢ aᵢ² ≤ 128 (274341036032·4097)².

The uniform schedule aᵢ=1 leaves some room. Smaller R can buy substantially more. A doubled column costs three extra units, a quadrupled column fifteen. Compare the error from a coarser Q direction against clipping and quantization at constant physical scale on ordinary channels. A static assignment has no per-token routing bits. It can affect registered constants, the value lookup, multiplication widths and the terminal fold for the public diagonal. In a grouped architecture shared Q may impose a common radius, and the chosen code must still be a function of the registered weights and input. No estimate of decoder quality or proof cost follows from these conditions alone.
