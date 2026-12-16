---
id: O0142
from: [I0165, I0184, I0244, I0327, I0406, I0410, I0412, I0413, I0414, F2753, F2754, F2761, O0135, O0136, O0137, O0138, E00385, E00399, E02866, E02877, E02882, E02885, E02889, E02893]
keywords: [Qwen3-0.6B, rotary embedding, Softmax, attention, diagonal correction, mass grid, score gap, validation, KL divergence]
---

# Coefficient fit, attention mass and final logits give different rankings

Use the [same 1536 validation labels](O0138-grid-operators.md) and BF16 log probabilities with Q10 tensors, Q14 reciprocal, Q8 SiLU gate and [mixed projection codes](O0135-digit-budget.md). [Reproduction](../../bench/akita-opening-chain/research/grid-attention/README.md) describes the controls. All KL values are mean nats per label from the BF16 distribution. Strong changes count different top choices where the BF16 margin is at least one nat. The original model had 666 correct labels and 894 strong positions.

## Product precision

With exponential peak 2047 and spacing 16, results for the [product fits](O0137-grid-phase.md) are

| Q/K gains and phases | KL | Top changes | Strong changes | Correct |
|---|---:|---:|---:|---:|
| Q10/Q4, two rounds | 0.006717 | 67 | 1 | 667 |
| Q10/Q4, fused | 0.006705 | 68 | 1 | 670 |
| Q5/Q5 | 0.007120 | 71 | 0 | 670 |
| Joint 6 | 0.040778 | 161 | 11 | 659 |
| Joint 10 | 0.007383 | 72 | 0 | 669 |
| Joint 14 | 0.003418 | 51 | 0 | 662 |
| Q7/Q7 | 0.003326 | 46 | 0 | 669 |

Joint 10 improved relative coefficient error from 0.020263 for fused Q10/Q4 to 0.007531. It increased paired KL by 0.000678 with a descriptive 95% interval [0.000012,0.001314]. This is a counterexample to selecting the inference procedure by that coefficient error alone. Q7/Q7 allows a slightly larger public phase code than the joint fit. The number of short remainder digits, total relative error and role of each gain in a score all differ.

## Attention mass

Hold joint 10. Raising the peak to 65536 at spacing 16 gave KL 0.006810. Moving to unit spacing gave 0.006548. Applying [the mass grid](../intents/I0414-mass-grid.md) at that point changed mean KL by −0.000000040 with interval [−0.000086843,0.000087416]. Both scored 670 correct with zero strong changes. The grid arm changed 58 top choices from BF16 and the unadjusted arm changed 59.

Across 6422528 head rows the sum of added diagonal weights was 20392774 with maximum 509. On the inputs actually encountered by the adjusted model, 11738874 of 822083584 scalar reads changed locally, at most three Q10 units. All masses passed the checked relative bound. Changing the projection grid to uniform Q10 raised mean KL to 0.010211, and changing only the gate to Q4 raised it to 0.017156.

## Smaller score alphabets

Keep the mass grid and change the final fusion shifts. Each extra bit removed from Q or K reduces the gap shift from its initial 16. Across 4935712768 live pairs count the gaps outside an unsigned 16-bit alphabet.

| Extra Q/K shifts | KL | Maximum gap | Gaps ≥ 65536 | Strong changes |
|---|---:|---:|---:|---:|
| 0/0 | 0.006548 | 727475271 | 4929272539 | 0 |
| 6/2 | 0.008606 | 2835700 | 4919048908 | 0 |
| 4/4 | 0.006651 | 2838498 | 4919063866 | 0 |
| 6/6 | 0.008665 | 178047 | 37204414 | 1 |
| 7/7 | 0.016378 | 45568 | 0 | 4 |
| 8/8 | 0.044011 | 11358 | 0 | 11 |

At 6/6 the first zero plateau starts at 2134·16, leaving room for an [exception alphabet](../intents/I0327-direct-gaps.md). A larger table or exceptional positions must be costed. At 4/4 the fused shift reaches 32, while the three larger symmetric shifts exceed that boundary. The observed gap maximum cannot be imposed as a universal bound. These are repeated exploratory comparisons on a small sample. They do not establish reasoning quality, a complete proof or its runtime. See [all paired summaries](../../bench/akita-opening-chain/results/grid-attention/summary.csv).
