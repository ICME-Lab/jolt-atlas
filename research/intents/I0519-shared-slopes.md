---
id: I0519
from: [I0001, I0151, I0170, I0406, I0432, I0435, I0471, I0509, I0513, I0517, F3224, F3231, O0213, O0231, O0232, E01357, E03654, E03655]
keywords: [shared reciprocal square root, integer root, nonadjacent form, Qwen3-0.6B, propagated quality, rank switch, GSM8K]
---

# How many real roots does a separable slope projection require?

The [adaptive branch](I0513-bounded-scale.md) used 19 integer root comparisons for the nonadjacent part of each ordinary row. The [native experiment](../observations/O0232-centered-normalization.md) takes longer to verify this rule. Generating many responses to check its quality is a separate cost. Exploit the fact that all 19 numerators differ by powers of two.

## One root

Let d=4S+4295. When 25S≤(96·65536)² the 19 basis values are nearest(2^(22+b)/√d), with ties upward, b=0,…,18. Put

    R = isqrt(2^82 div d)
    A_b = ((R div 2^(18−b)) + 1) div 2.

This holds because dividing an integer root by a factor of its numerator before dropping fractional bits is exact. In particular R div 1024 equals isqrt(2^62 div d). Use that prefix first, then scan bits 9 to 0. Keep the tentative k if k²d≤2^82. All candidates lie below 1024 times the coarse root plus 1024.

For v=kd, w=k(v mod 2^26), u=k(v div 2^26)+(w div 2^26), the test is

    u<2^56 or (u=2^56 and w mod 2^26=0).

Each operation fits an unsigned 64-bit word for the stated candidates. [F3485–F3489](../Akita/SharedSlopes.lean) give the truncation, nearest formula, bracket, limbs and bounds. See the [axiom check](../../bench/akita-opening-chain/results/shared-slopes/axioms.log). On wide rows retain the [separate rank-one rule](I0509-reverse-scale.md). Its ceiling multiplier is at most two in this domain. Use all signed gains with at most five nonadjacent digits. This change concerns derivation of the same scalars. The number of column projections may be unchanged.

## Evidence needed for quality

Compare against the independent [C++ run](../observations/O0231-scale-history.md) on every fixed target, checking full hidden and final normalization outputs, integer counters, prediction digests and average loss. Also propagate the changed arithmetic through generation in the [original r20 evaluation](../observations/O0213-quality-confirm.md), retaining the same BF16 and old r20 comparison streams. Require a stop and a correct last simple boxed number for strict success and the same address bound. Use the same seed, 512-token cap, exact paired intervals and conservative sensitivity calculation. The existing tasks and results influenced the exploration. Treat the new test as exploratory. Generation lengths have no role in proof efficiency on the supplied responses.

The [cross-check and generation panel](../observations/O0238-shared-slopes.md) support using the shared-root procedure for the rank switch. All tested Metal normalizations agreed with the C++ calculation. The three-point sensitivity against BF16 leaves room for this accuracy experiment. It does not isolate the cost of root derivation in a proof.
