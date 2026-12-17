---
id: I0619
from: [I0001, I0165, I0170, I0268, I0419, I0562, I0611, I0613, I0617, F4128, F4130, F4140, F4141, F4143, F4145, F4147, F4148, F4149, F4150, F4151, F4159, F4194, O0029, O0036, O0317, O0319, O0325, E04410, E04414, E04415]
keywords: [hidden QK normalization, dyadic divisor, integer factor, complementary exponent, square slack, rotary guard, quadratic moments, head contraction, GPU]
---

# Can the Q/K head code disappear into quadratic products?

The [earlier Q10 experiment](../observations/O0029-norm-rows.md) removed 688,128 public head labels. The [latest long vector](../observations/O0325-selected-channels.md) again has 2,064,384 bytes of such labels. Its exact rule uses a shaped divisor. The previous [implicit root](I0611-row-return.md) has two problems. Four bits need a Boolean check and a degree-four reconstruction. Selecting the correct guard appears to require products across all 128 channel coordinates. Can both costs fit into one existing quadratic reduction?

## Prove the exponent without the bits

Let B=65,536. Use the four slack pairs A,C,L,U in [the hidden head](../Akita/HeadWitness.lean), with b,r,w as before. Put H=A+C, d=64H+r. Add unsigned words q and v. Require (q+1)v=32,768. A product of two words with the first incremented is below the base prime, so both factors must be powers of two over the integers. A field element s obeys s(s−1)=sq=sb=0. Since w=2q−1+s−r, nonnegative r,w force s=1 at q=0. Thus s selects the direct rule exactly. No observed input property is needed. The upper bound on H is still checked before the lift of H².

With a field alias D₀=64sH use the remaining row equation

    d − B(1−s) − D₀ − q(2b+1−s) = 0.

The alias can be stored as a word on genuine rows because the direct divisor is small. No word test is needed for an alias if the field relation suffices at every use. Together with H²+4A=128S+17180 the seven row equations have degree at most two. Each relation needs its own binding argument. None follows merely from testing the aggregate range histogram.

## Before the channel fold

With a signed output o, high a and rotary input N, write c=2b+1−s. The low and complementary words are

    l = N+(d−1+s)/2−do−ca
    g = a+B−q−1+s+s(N−a)−D₀(o+1/2).

In the direct case g=l+B−d. Otherwise it is a+B−q−1. A field half is needed on the right. Contract each terminal's coefficient over its 128 channels first. Can the weighted terms across all channels, the six remaining constraints and the root equation then use just six row products with left factors H, q, s, d, c and D₀? There are two time and channel weights, one for each range terminal. Keeping the exact projections after folding requires a transpose onto the original trace, including the selected high channels before rotation.

With four carry planes and one plane per word, thirteen in place of four leave 957 of the existing 960 range planes occupied at full length. The six extra products should be counted along with any new trace slots, challenges, opening bytes and scratch memory. Compare the cost of the contractions on the device with the verification saving from removing the public root work. The 18 earlier inputs happen to have no direct small divisor. Exhaustive boundary controls and the integer argument remain necessary.

## After the comparison

The [seven-product reduction](../Akita/HeadFold.lean) includes both the root and complementary product. The [measured version](../observations/O0326-hidden-heads.md) spends two more unsigned word columns on s and D₀. It uses 959 of 960 padded range planes. Both halves of the transpose use the same channel basis, including the selected high columns. On the long vector this removes the entire 2,064,384-byte public label list for about 11 ms on the H100. One remaining plane motivates the [other direction moments](I0620-direction-slack.md).
