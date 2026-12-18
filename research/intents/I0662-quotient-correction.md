---
id: I0662
from: [I0001, I0183, I0347, I0432, I0454, I0458, I0486, I0561, I0658, I0660, I0661, F3100, F3136, F3138, F3307, F4518, F4519, F4520, F4523, F4525, F4527, F4528, E04705, E04707, E04709, E04710, E04715, E04716]
keywords: [exact deletion, boundary correction, rounding bias, sparse exception, normalized quadratic, reachable residue, variable quotient, quality tradeoff]
---

# When can the prover omit a whole hidden contribution to a rounded output?

Combine the [matrix bound](I0660-registered-quadratic.md) with [the exact information needed by a quotient](I0661-reading-classes.md). The hidden component e can include the fixed bias. Suppose we must certify

    y = floor((e+ch)/(cd)),    c,d > 0.

Assume e is only consumed by y and has an independently proved bound J ≤ floor(e/c) ≤ J+w with 0 ≤ w < d. The cheap computation h may depend on the same inputs. With r=(h+J) mod d, the possible increment above floor((h+J)/d) is one bit. Can it be requested only for r≥d−w? Is the set exact if both endpoint values can occur independently of h?

## Model-independent stress case

Use the integer form z=xᵀWx with W having diagonal 102 and both off-diagonal entries 1. Assume |‖x‖²−50|≤1. Verify the interval in Lean and compare the following uses.

- With c=512 and divisor 1536 the nearest quotient should use only the cheap path, for every h.
- With c=512 and divisor 8192 the unchanged rule should require a comparison only at one residue out of sixteen. Exhibit two admissible inputs requiring opposite decisions there.
- As a separate optional integer rule, allow a change to the fixed bias. Find the smallest absolute adjustment that forces the whole certified interval into a single cell, and bound what it changes.

The shell is a hypothesis. It is not an empirical statement about a trained layer. A residue count is not an expected cost. A proof must still authenticate the cheap path, the shell, any chosen positions and every comparison that remains. A second consumer of z can invalidate the proposed deletion.

## Results

[F4529–F4531](../Akita/QuotientCorrection.lean) prove the exact reduction. Write r=(J+h) mod d and j=floor(e/c). Then

    y = floor((J+h)/d) + [r ≥ d−w and e ≥ c(J+d−r)].

The bracket is 0 or 1. The extreme coarse words J and J+w give distinct answers precisely on the w indicated residues. On a real input distribution every occurrence could lie in that set. A sparse implementation would have to prove that no required comparison was skipped. If the preexisting trace already contains r, a threshold test of r uses that trace. The saving comes from removing work on e, subject to the costs of conditioning and authenticating the inputs.

For the matrix above [F4532–F4537](../Akita/QuotientCorrection.lean) give 4947≤z≤5253 and the following rules for every signed h.

| Original expression | Equivalent expression |
|---|---|
| floor((512h+z+768)/1536) | floor((h+11)/3) |
| floor((512h+z+4096)/8192) | floor((h+17)/16) + [(h+17) mod 16 = 15 and z≥5120] |
| floor((512h+z+3962)/8192) | floor((h+17)/16) |

At h=14, rows (7,0) and (5,5) give z=4998 and 5150. With bias 4096 the outputs are 1 and 2. This prevents a blanket deletion of the comparison on that domain. With the alternative bias 3962 the old output decreases by exactly the bracket. The shift of −134 minimizes absolute change among biases making the two endpoints of the certified interval share a coarse quotient. The proof is local to this arithmetic operation.
