# Audit the fallback calls

Run `python3 -B ledger.py ../../results ../../results/round-prices` here to reproduce the [join](../../results/round-prices/calls.csv) against the prior full p1001 proof. The [degree observations](../../../../research/observations/O0068-round-prices.md) use the [Lean results](../../../../research/Akita/RoundPrices.lean). The code checks all 4,530 locations in execution order and separately checks the immediately preceding messages at 156 univariate steps. A base atom is eight bytes. Two atoms make one extension element.

## Interpolation

The [ordinary round](../../src/segment/sumcheck.rs) reconstructs P(1) from the entering claim and P(0). The nine-coefficient model and gate protocol in [the reader](../qwen-fold/main.rs) interpolates by differences. The [key reader](../qwen-fold/qa_selected.inc) uses up to twelve coefficients. Given both degree caps and a wrong entering sum, F1459 prices the transition to a true evaluation. A dishonest endpoint claimed after that draw must still transfer to its own opening or further check. A decoder alone cannot demonstrate that transfer.

| Part | Rounds | Degree condition |
| --- | ---: | --- |
| Initial embedding | 10 | Product of two affine restrictions. Reserve one extra unit per coordinate for independent tracking of a fixed multilinear projection. |
| Model and gate | 24 + 9 | Digit tests through degree eight with a single affine weight. See F0228 and the projection at I0191. |
| Late bins, high planes and high slots | 16 + 2 + 20 | Dot product of two affine restrictions, including each separate slope term. |
| Key scatter and row selection | 19 + 19 | Cubic scatter and ten address bits with two further factors. See F0870–F0871. |
| Attention | 7 + 10 | Two affine factors on low bits and at most three on the time axes. |
| Residual | 20 | Quadratic identities multiplied by a multilinear weight, including the public row mask. |

The [roles](../../results/round-prices/roles.csv) account for the primary univariate checks separately from other uses of their coordinates. The one-unit entry on each embedding round is reserved for the later channel projection. Further uses would require their own proof of simultaneous repair, or a further term. A cap on the degree of the transmitted polynomial is insufficient on its own.

## Other draws

- The channel and address selectors use 10 and 19 multilinear coordinates. This assumes at least one fixed nonzero residual on the original cube. A wrong claim sent after selection must pass a subsequent check, as in F1463.
- The input, model, time and slot combinations use F0945 or F1455. The independent coefficients cost one under the fixed affine residual hypothesis. Tensor tags increase that to 6, 7, 6 and 5, respectively. The counter combination costs 17 under F0175 or 13 under F1455. Both choices require genuine common committed data.
- The energy, source, output, stamp, stage, row, transfer and identity combinations use one conditional unit each. For each such draw, any surviving error must appear as a nonzero coefficient or an uncancellable constant. This requires grouping all uses of a shared coefficient into its true signed residual. The 57 four-element stage draws include the first stage's input link, one common coefficient on a joined read and the independent row coefficients for the later scale copy. The time draw is separate. F0946 applies only to fixed copy errors.
- The 6-element address link uses one shared parity challenge and five pair tags. Fix all but the parity and a single bad pair tag and use F0874. No separate tag is assigned to the 10-bit key endpoint sumcheck.
- Keep the two original 32-unit reserves on model time and the digit point. The estimator does not resolve every use across the linked state and attention claims. These two values are sensitivity assumptions. Further equalities of the fixed candidate to extracted openings and the associated cost of extraction are still open.

The [price calculation](../../results/round-prices/prices.csv) covers only these 260 calls. It uses the common field order and an independent work part at each positive price (F1465). F1466 works with different finite response spaces and adaptive continuations under a bound on every prefix. Neither the numerical comparison nor the type of this experiment supplies the correspondence of real transcripts to that model.
