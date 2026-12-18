---
id: I0653
from: [I0053, I0261, I0630, I0638, I0641, I0642, I0643, I0644, F4293, F4400, F4401, F4406, F4408, F4413, F4415, F4417, O0348, O0351, E04656]
keywords: [Gate support, private dictionary, high word, aligned page, zero plateau, histogram, Qwen3-4B-Instruct-2507, multilinear evaluation]
---

# Can repeated high words remove most of a 4B Gate witness?

In the [signed exterior](I0642-exterior.md) a negative extra slot uses one early low and one early high word. A lookup needs the key and the label. There is no need to open the same quotient separately for every occurrence if allocation permits a shared high word. Use the [histogram projection](I0643-histogram-column.md) and the same mixed rational reduction. The binding condition remains that all used Gate keys are represented. Multiplicities on duplicate keys may be arbitrary if their sum is right and every copy has the correct label.

## A fixed layout

Reserve 25 blocks of size 2¹⁸ for the mass table and original contiguous Gate interval. Add j slices of size D=16384 to the negative core. Keep D slots for the positive tail. Use the other positions in 31 or 32 total blocks for negative slots. A negative key x has b=−2224129−jD−x≥0. Group by H=⌊b/65536⌋ and take pages of s=2ᵖ slots with consecutive low indices within the page, allowing arbitrary low-word values. Round each occupancy upward to a multiple of s. Fill an incomplete page with duplicates and unused pages with a valid key. Keep the entire layout fixed for a profile. Use a disclosed list fallback if it does not fit.

For 4B only the Q8 SiLU label is needed. In positive slots take v=4100+l+65536h and x=1024v+e−512. Require low and high words and two word queries for 0≤e≤1023. The smallest legal x is 4197888. Ensure the registered affine branch extends that far. Do not assume a malformed witness uses only keys observed in replay. Also run the negative allocation on the [two-label 0.6B lists](../observations/O0348-exterior.md) retaining their full positive checks.

## Comparison

At each total width, minimize the number of signed source words over layouts with j≥0 and s dividing D. Fit a common shape to the eight g26 histories. Check its capacity on the two changed 4B registrations. Compare to an all-history shape and the ordinary two-word control. Count unused slots, early accesses, virtual complements and table cells separately. Describe the degree, position offsets and change in the final linear read. An empirical fit does not remove the fallback.
