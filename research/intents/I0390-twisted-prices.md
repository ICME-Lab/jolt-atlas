---
id: I0390
from: [I0001, I0230, I0266, I0301, I0310, I0312, I0383, I0385, I0386, I0387, I0388, I0389, O0082, O0113, O0120, O0123, F2617, F2630, F2640, F2644, F2650, E02755, E02756]
keywords: [Frobenius, channel axis, low-bit weights, multilinear evaluation, signed response, model registration, Qwen3, Maverick]
---

# When do fewer lags outweigh the wider symbols and shorter folds?

A dense map W of n output rows and h input channels can occur in a dense layer or a sequence of routed experts. Compare the [four shapes](../../bench/akita-opening-chain/results/orbit-prices/inputs.csv) used for [mixed orbits](I0301-orbit-prices.md). Use one query per layer after fixing its mask and its n output claims. Price these separately from any proof required to reach that point.

## Readings

Let S divide n, g=n/S and d divide h. First pack groups of S output rows. Contract g groups with independent signed short symbols of weight kₐ, leaving S·h scalar weights. If g=1 use the identity. The corresponding output word is determined by the prior claims. Compare three continuations.

- Direct retains the row response.
- Shared splits into d blocks. With rank r over the mask field, use the [r common right vectors](I0312-shared-fibers.md). Bind d·r readings in ring words. Their specified linear combination is the known output. Check the r readings on one response with independent short symbols of weight k꜀ for each block.
- Twist uses [F2617](../Akita/TwistedChannels.lean) with 2d−1 ring words including the known middle. Test them using one symbol of weight k꜀ and its signed permutations. Keep the full width even when [F2650](../Akita/LagSpace.lean) would allow fewer.

For each nontrivial draw choose the least weight giving conditional loss at most 2⁻¹³² with the full uniform signed shell. Use [the pivot allowance](I0385-short-kernel-grid.md) for the twist. Price one response of S·h/d coefficients at one byte per balanced octal digit, with the smallest digit count covering the two-sided cap g·d·kₐ·k꜀·max|W|. The other bound readings cost 16 bytes per extension scalar at S scalars per ring word. These are logical quantities before digit commitments, image authentication, norm tests or recursion. The [energy calculation](I0387-twist-energy.md) gives a different scale for a typical coefficient. A small expected value alone cannot relax this cap.

Compare the number of shifts, scalar products and registered [reference norm entries](I0388-twist-certificate.md) separately. An MLE on whole feature axes has rank one, but a point on the token axes leaves a vector of activation sums. Test which regimes match the [Q10 integer trace](../../bench/akita-opening-chain/research/qwen-fold/trace.py) and what the [Maverick routes](../observations/O0082-maverick-routes.md) alone can tell us.
