---
id: O0096
from: [I0249, I0250, O0092, O0093, F1630, F1631, F1632, F1633, F1634, F1635, F1636, F1637, E02050, E02051, E02052, E02053]
keywords: [complementary exponents, pairing, virtual low digit, lift, quadratic sumcheck, grand product, LogUp]
---

# One exceptional weighted axis suffices for every measured layer

Each [layer](../../bench/akita-opening-chain/results/late-scale/layout.csv) has 49 full roles of width 1,024 and every other layer also has 128 router rows. Pad to 64 roles and pair the roles at identical row and time positions. With R live roles at least R−32 pairs must contain two real roles. For any sum S of exponent lifts the maximum number of such pairs is the sum of the smaller counts in each complementary pair of bins, plus half the count rounded down in a self-complementary bin. A constant sum fails in [12 of the 48 layers](../../bench/akita-opening-chain/results/late-scale/pairing.csv).

Give half of the 32 pairs sum S₀ and the rest S₁. The first-half multiplicities of disjoint complements can be enumerated. For each choice, the second-half complements are again disjoint. A surplus real-real pair can be split across two half-compatible singletons by replacing a dummy-dummy pair. For the nonnegative exponent restriction all remaining real exponents above S₀ need space in the second half, taking S₀ ≤ S₁. Prefer second-half matches that cover more such endpoints. Each half needs at least one real-real pair. This bounds the sums by twice the maximum real exponent.

The [enumeration](../../bench/akita-opening-chain/results/late-scale/coverage.csv) covered 231 sum pairs. No single pair sufficed across the layers. The best pair (8,10) covered 33. The [selected cover](../../bench/akita-opening-chain/results/late-scale/matching.log) uses five distinct pairs with nonnegative dummy exponents. Allowing arbitrary inverse powers on padding gives a four-pair cover. These counts apply to this allocation of roles. The schedule uses a separate permutation for each layer. [I0248](../intents/I0248-reunite.md) is needed if later projections require the same role point across layers.

## Change of coordinates

Use the original product or raw fraction tree including its neutral dummy children. After the copy correction, fold the last level for twenty row and time bits. Only then multiply each of the 64 surviving children by its inverse lift. For an old high pair coordinate r, use weights (1−r)2^S₀ and r2^S₁. Send one endpoint whose opposite weight is nonzero and the quadratic coefficient. This also works if the two weights sum to zero. The unscaled padding child has denominator one. Its new contribution of one divided by its lift cancels in the correction. The [Lean results](../Akita/LateScale.lean) use [standard axioms](../../bench/akita-opening-chain/results/late-scale/axioms.log).

The [test](../../bench/akita-opening-chain/results/late-scale/check.log) checked the inverse layout for every role and the resulting count of 59,265,515,520 sites. It used synthetic integers at rows 0, 127, 128 and 1,023 and times 0 and 1,023 within each role. At this size, 96 root pairs matched the histograms at the two original poles. All 96 terminal checks passed, with 384 changes rejected. A full scalar last level would rescale 73,728 values across 48 layers and 24 slots after the dense rounds. The test neither produced the complete upper proofs nor measured device performance.

From [late-scale](../../bench/akita-opening-chain/research/late-scale) run `python3 -B pair.py` followed by `python3 -B check.py`. Keep assertions enabled.
