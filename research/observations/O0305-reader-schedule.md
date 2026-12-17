---
id: O0305
from: [I0599, I0600, F1469, F2978, F3912, F4008, F4009, F4010, F4011, F4012, F4013, F4014, F4015, O0304, E04243, E04245, E04247, E04248, E04249, E04250, E04251]
keywords: [Qwen3-0.6B, verifier schedule, GKR, conditional soundness, Fiat-Shamir, proof of work, adaptive stopping, opening catalog]
---

# From the device reader to a conditional error ledger

## Scope and reconciliation

For the [frozen packet format](O0304-h100-kit.md), a trusted device registration selects the [device path](../../qwen3-proof/src/protocol.rs). It accepts vocabulary routes 0 and 2. A strict claim requires all supplied decisions and the boundary. The target is the registered integer model. The caller must independently authenticate the request and the registration pin.

The [replay](../../bench/akita-opening-chain/research/qwen3-soundness/README.md) took 16 histories from run 66 and four route-0 histories from run 48. An independent count from the reader layout matched the source line, number of coordinates, bytes since the preceding draw, absolute position and final frame lengths on [all 20](../../bench/akita-opening-chain/results/qwen3-soundness/reconciled.csv), for 59,285 calls in total. On the 1,001-target public example:

- The 18,867,495-byte first seal includes the header, advice, dictionary support, vocabulary evidence, early root and counts. Then 24,347 extension elements, one 256-byte late root and three framed openings of 224,676 bytes together give 19,481,979 bytes.
- The [5,958 calls](../../bench/akita-opening-chain/results/qwen3-soundness/phases.csv) yield 2,052,771 extension elements. The device XOF uses 255,859 additional bulk addresses. Neither this number nor a count of elements is a count of independent algebraic tests.
- Inspection of [all catalog runs](../../bench/akita-opening-chain/results/qwen3-soundness/native.csv) covers 23 through 30 variables. The three openings in this example use 26, 29 and 30. Verification uses one Lagrange claim for each and the reader checks EOF.

## Application experiment

Assume fixed model and early candidate tables, a late histogram candidate fixed at its own root and truthful terminal access to all three multilinear tables. Allow a malicious prover to change all subsequent messages based on the prefix. Assume independent uniform challenges in an extension field of cardinality q = (2⁶⁴ − 59)². Assume the integer and algebraic constraints cover the intended semantics, including unused rows, padding and all omitted terms. These premises are separate obligations. Express each price in units of 1/q.

For t live sources set b = max(4, ceil(log₂ t)), n = 2ᵇ, v = b + 10 and k = ceil(log₂ targets). The [ledger](../../bench/akita-opening-chain/results/qwen3-soundness/application.csv) uses t = targets = n for each dimension. The last row also covers 1,001 targets at t = 1,024. Within a dimension the formula is nondecreasing in t and k.

| Test | Price at full length | Reason |
|---|---:|---|
| Prescribed direction and final H | 12 | Affine predecessor residuals plus ten channel coordinates and a linear time test |
| Range comparison | (2³⁰−1)²/q | The public mass check fixes the same degree of two monic products. Test two poles on the same sources |
| Range descents | 9,296 or 1,162 | Eight depth-27 trees or the first wrong one |
| Range terminal list | 1 | All discrepancies fixed before fresh tags |
| Exact vocabulary scores | 22 | One affine batch, k quadratic rounds, one fresh merge |
| Update and masses | 21 | b time and ten channel coordinates times one stage tag, with linear mass tags |
| Lookup label identity | 4 | The four other coefficients precede z. An absent key has a nonzero constant multiplicity, with degree at most three. Otherwise an incorrect z² coefficient witnesses degree at most four |
| Lookup comparison | (329,744,384−1)²/q + 1 | Two rational poles and a fresh line mixer after the histogram and total. The support cap is 84·1024·t + 448·t(t+1)/2 + 25·2¹⁸ |
| Fraction descents | 7,026 or 1,106 | Depths 26,25,26,26,26,25,18 or the first wrong one |
| Dictionary | 37 | Linear mix of total and kernel, then 18 quadratic rounds. Every packed limb and public evaluation is checked |
| Fraction terminals and update | 1 | One fixed vector before the separate key, weight and discharge tags |
| Moments | 42 | Causal share before the affine energy checks, v quadratic rounds and an affine terminal |
| Matrix | 62 | Two sets of ten cubic rounds with fresh endpoint tags. Splitting off a claimed subtotal leaves a false summand when the original equality is false |
| Trace | 40 | v quadratic rounds. Coefficients are checked against the reader's linear forms |
| High restrictions | 27 or 10 | All three padded vectors precede the 27 coins. Select one unequal vector using [F3912](../Akita/DeviceAuthor.lean) |

The [range tree](../../qwen3-proof/src/gkr.rs) begins at two roots with one interpolation. Its layer j = 1,…,d has j cubic rounds and one child interpolation. Cost 1 + 3d(d+1)/2 + d. Each fraction layer j = 0,…,d−1 has a scalar projection, j cubic rounds and one child interpolation. The final projected factorization adds one tag and d cubic rounds. Cost 1 + 3d(d+1)/2 + 2d. The [mixed kernel identity](../Akita/MixedPoles.lean) requires nonzero denominators when the true rational values are used. A true zero denominator together with an accepted nonzero denominator already requires a false root. No division is justified at that pole.

The [stopping rule](../Akita/FirstFault.lean) allows a different prefix at each root. If a true product or kernel would fail, accepting it either requires a first false root, a false dictionary check or another explicitly counted test. Each root's discrepancy is known before that descent. Once an unequal endpoint survives there is no more random descent cost from later trees in that family. The endpoint remains in a fixed list before the next affine mix. Conditioning on later roots in advance would lose this argument. A false root is compared to the true pair, including its denominator, even if the claimed fraction has the right quotient.

Summing all listed prices gives 113.9818 bits on the long case. Selecting one false root per family and one unequal stack gives 116.7002 bits. These are negative logarithms of conditional upper bounds. They do not measure the actual error probability. The Lean results justify the probability rules. A verified refinement from every accepted reader trace to those rules remains open.

## Native prices and what is still missing

The [three plans](../../bench/akita-opening-chain/results/qwen3-soundness/openings.csv) have 1,217 priced sites, of which 24 are sparse folds. For local loss d and work g use d/q or d/2ᴷ before work and multiply by 2⁻ᵍ for a joint work and challenge attempt. The [pinned specification](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/specs/transcript-grinding.md) counts a whole sparse fold once. The bounded response search earns no discount. The local joint maximum is 2⁻¹²⁸. Adding local prices would give 113.4083 bits ungated or 118.3740 bits for one joint attempt per site. These are two arithmetic reference points. An adversary can precompute successful work. One must specify how its previous queries and any fresh verifier calls are charged.

The [security status](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/intro.md#security-status) leaves extraction-tree size, full-tree costs, solver resources and verifier completion open. The application additionally needs common candidate tables fixed at the correct times, integer implications and a reduction for the actual SHA3/SHAKE chain. A local price, a sum over ideal tests and the work factor against repeated queries answer different questions. None alone certifies 100 or 120 bits for an accepted packet.
