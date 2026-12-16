---
id: I0485
from: [I0001, I0085, I0127, I0131, I0133, I0204, I0257, I0281, I0305, I0405, I0478, O0059, O0121, E03441, E03442]
keywords: [greedy decoding, vocabulary projection, signed gap, row norm, coarse input, exact winner, tie break, sparse correction]
---

# Can an inexact projection certify every winner of the original model?

The [Q10 head](I0085-greedy.md) can need [29 bits for an ordinary gap](../observations/O0121-head-images.md). The [representative cover](I0204-folded-cover.md) transfers such tests between positions. Instead use a coarse input for each position, including an isolated one. Preserve the exact original logits at the proposed winner and at every exception. The coarse input is merely a certificate. It has no numerical role in the inference rule.

For a normalized y, let aᵢ=Wᵢ·y and w be the proposed winner. For the first maximum after Q10 rounding use

    Tᵢ = 1024 floor((a_w+512)/1024) + 511 − 1024 [i<w].

For unrounded integer logits use Tᵢ=a_w−[i<w]. Check a_w directly. Choose s>0, any integer u and e≥0 with ‖y−su‖²≤s²e². Use registered upper bounds Rᵢ²≥‖Wᵢ‖² with Rᵢ≥0. Check

    0 ≤ floor(Tᵢ/s) − e Rᵢ − Wᵢ·u < 65536

on ordinary entries. A nonnegative value proves aᵢ≤Tᵢ by Cauchy. A high overflow needs a different encoding but poses no risk of a wrong maximum if proved nonnegative. An underflow can require the exact comparison. Always permit the original direct proof. This question concerns the cost of establishing these claims, including the model products for the exceptional pairs. No restriction on the honest prompt is introduced.
