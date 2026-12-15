---
id: I0339
from: [I0001, I0266, I0312, I0313, I0335, I0336, I0337, I0338, F2204, F2353, O0127, E02580, E02589]
keywords: [information lower bound, low bits, dyadic split, discrete convexity, shared histogram, optimal threshold, quantization]
---

# When is a shorter early word worth a larger late table?

Consider a [low-residue representation](I0335-split-gaps.md) with a full alphabet of B>0 shifted gaps and b low bits per gap. A joint early word for a>0 positions has ab bits. Give each position one virtual high symbol in an alphabet of size H. Assume that the word and the symbols together determine the original a values for every possible tuple.

## An exact representation bound

There are Bᵃ input tuples and at most 2ᵃᵇ Hᵃ possible encodings. Hence B≤2ᵇ H. [F2375–F2377](../Akita/BandPrice.lean) show that

    H_b = 1+floor((B−1)/2ᵇ)

is both necessary and sufficient. Group all the low residues in the early word and use the high quotients. A partial last band suffices for honest inputs. For soundness choose the padded upper endpoint 2ᵇ H_b for the integer lift, with the prescribed zero tail beyond B, or require the partial band separately. Require 2ᵇ to divide the fine width if reading the label from the quotient alone.

This is a tight bound on the specified representation, even with nonlinear joint encoding. It does not establish a lower bound on the proof of inference. The prover and verifier may exploit other side information such as the score equations, causal support, exact attainable states, or the limited outputs that must survive a reduction. The argument gives no lower bound on an encoding of just those outputs.

## Price one common alphabet

Charge N b early bits for N positions, and c bits per late symbol once for the [whole occurrence set](I0337-shared-histogram.md). The early and late terms can occupy different phases. This count measures their combined data volume, without taking a peak.

    P_b = N b + c H_b
    P_{b+1} + c floor(H_b/2) = P_b + N.

The saving is antitone by [F2378–F2379](../Akita/BandPrice.lean). On a consecutive set of allowable widths from zero to a cap, take the first b with N≥c floor(H_b/2), or stop at the cap. [F2380](../Akita/BandPrice.lean) characterizes all ties. In particular if N≥c floor(B/2) then the direct gap minimizes this price. Changing N by merging requests can reverse the choice without changing a single integer operation of the model.

| Shape at 1024 positions | B | N | Cap | One minimizing b |
|---|---:|---:|---:|---:|
| Clipped, reduced window | 819584 | 20992000 | 7 | 2 |
| Twice the population | 819584 | 41984000 | 7 | 1 |
| 24 times the population | 819584 | 503808000 | 7 | 0 |
| Clipped, full domain, 24 times | 1072693505 | 503808000 | 7 | 7 |
| Q10, observed domain | 761179292 | 235110400 | 20 | 8 |
| Q10, observed domain, 24 times | 761179292 | 5642649600 | 20 | 4 |
| Q10, local bound | 8560336707 | 235110400 | 20 | 12 |

[F2381](../Akita/BandPrice.lean) checks these substitutions with c=128. The multiples are geometric scenarios. They are not claims about the coverage, capacity or distribution of a full batch. Charge the exceptions, guard totals, row terms, low-code histogram, word rounding, padding, occurrence work, extra transcript stages and all Akita operations before choosing an architecture.
