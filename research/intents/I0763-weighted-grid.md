---
id: I0763
from: [I0199, I0588, I0589, I0592, I0732, I0750, F1292, F1296, F1297, F4365, F5574, F5575, O0404, O0408, E05392, E05393]
keywords: [range product, ordered draws, short reconstruction, marked shift, curvature, two rounds, H100]
---

# Can two weighted messages precede the first full write of range leaves?

Keep the [GPU author](../../qwen3-4b-proof/device/sumcheck.cuh) and independent reader on exactly the Q4Head38 transcript. The two 30-bit source trees each end on 2²⁹ sibling pairs. In the last layer an eight-word group consists of four pairs A,B,C,D. The raw words lie in [0,2²⁰). The shift Z is either the common pole or that pole minus the extension generator. The groups in a suffix block share the shift.

For p(x)=x₀x₁, c(x,y)=p(y−x), an inherited second coordinate y, and a fresh first draw r, the first message is the weighted sum of

    (1−y)c(A,B) + y c(C,D).

Select (U,V)=(A,B) when y≠0 and (C,D) otherwise. The second message consists of the weighted sums of

    interp(r, p(Z−U), p(Z−V), c(U,V))
    interp(r, c(A,C), c(B,D), p(D−C−B+A)).

The [earlier trace identity](I0750-trace-grid.md) gives the curvature. To recover the selected endpoint retain the sums of coordinates and the products of U and V. The pole enters once per full block with low weights summing to one. Thus five products of differences, two sums and two products suffice before either draw. Both endpoints are defined even at y=0 or 1. Changing which endpoint the reader expects would change the transcript.

Give 4096 consecutive groups to a block at this shape. All weights inside the block come from the low twelve remaining bits. The high part multiplies the result once per block. Each thread or pair of threads can accumulate products of a 64-bit coordinate with a signed statistic in a double word, reducing only after the loop. Check signed carries explicitly. After the two messages and the two actual draws, restore both entries of each group directly from the four short inputs with the same two low bits. The two unsigned limb sums use four terms of at most 32 by 20 bits. Fuse the third message as in [I0592](I0592-fold-carry.md).

The old first expanded fold wrote 2²⁹ extension elements per tree and the next kernel read them. The new order replaces those two transfers with a second short pass and small partial sums. The highest reserved allocation can stay the same. Test the additional arithmetic and register pressure on the complete replay, including controls for both mark types.
