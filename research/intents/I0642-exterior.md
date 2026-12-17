---
id: I0642
from: [I0001, I0261, I0443, I0622, I0626, I0630, I0631, I0635, I0638, I0641, O0338, O0340, O0345, O0346, F4292, F4293, E04604, E04607]
keywords: [Gate alphabet, signed exterior, affine tail, private dictionary, histogram, two rounded labels, integer lifting, repeated keys, fixed capacity]
---

# Can a Gate list disappear into a single block?

The [aligned support](I0630-gate-cover.md) still sends a sorted list and makes a direct evaluation expensive. Reconsider the [saturated intervals](I0261-gate-intervals.md) with two rounded labels, the early signed trace and the [joined column](I0641-joined-column.md). The Gate input remains the raw integer. Preserve the exact labels of the registered model. Here private means covered by the early commitment. The protocol is unmasked.

## Fixed core and witness slots

The mass alphabet plus [−2224128,4198400) uses exactly 25 blocks. Check that the registered zero plateau extends beyond its left end. Its right end is above 16·2^18. Insert one more block in the existing 26-variable late table. Reserve 245760 entries for more negative keys and 16384 for larger positive keys. The short-capacity fallback and the threshold for using this layout remain open. Test the old support lists. Sorting can remain a device choice.

For unsigned 16-bit words l,h write b=l+65536h. Use −2224129−b on the negative side with two zero labels. On the positive side put

    v=513+b, w=8v−4+y, x=1024w+e−512, d=1024y+e−512.

Require y,e,1023−e,d,8191−d to be unsigned words. Prove that x=8192v−4096+d and that v,w are precisely the two positive rounded labels. Include the boundary and the converse for every permitted Gate integer. Estimate the signed bounds for every legal witness, even one with additional keys. Verify that the registered key embedding does not identify different labels, the short linear equations lift and each extra key contributes to the degree bound.

## Avoid revealing either count

Fill every unused position with a valid key and zero honest histogram weight. Repetitions are allowed only because the mixed label is a function of the key. Check that arbitrary signed histogram limbs still give the required aggregate over each fiber. No injectivity claim is available for the histogram itself. Include all repeated positions in the denominator tests.

Both exterior keys and labels now have linear reads from the early words. Price their two different points. The key enters the final equation for the joined fraction tree. The positive label enters the projected column equation at the original histogram point, with its own sign and coefficient. Both must be enforced even when the other coefficient vanishes. Check reuse of the spare words in the full range tree, short-height capacity, verifier work and the option of retaining the public cover for exceptions.
