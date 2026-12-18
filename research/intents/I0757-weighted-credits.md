---
id: I0757
from: [I0597, I0735, I0750, F3918, F3921, F3993, F3994, F3995, F3996, F5579, F5580, O0302, O0380, O0404, E05352, E05353]
keywords: [weighted histogram, atomic addition, packed carry, wrap counter, signed dot, H100, limb reduction, coalescing]
---

# How few writes can accumulate one extension weight?

For the 4B late histogram, compare the existing independent split halves with two approaches that consume the old atomic word.

* Add each component unreduced to its own 64-bit accumulator. Its wrap flag credits the matching 32-bit component in a separate 64-bit counter. Read the two whole sums and apply the modulus correction after the last update. A correction of the final sum can itself cross the modulus.
* Separate two 48-bit lows and pack the two 16-bit highs into offsets 0 and 32 of another 64-bit word. Credit each of the two low-word wraps, a lower packed wrap and a whole packed wrap to separate fields in one more 64-bit accumulator. Reading the high half requires subtracting the lower packed wrap count. Check that the three atomic streams may have different linearization orders.

A single hot bin may receive every contribution. Use an absolute cap per request, with no assumption about key distribution. All counter writes must finish before the read. Test gate and attention histograms separately. Reduced writes can lose time if waiting for atomic return values is expensive.

Another application of delayed reduction is the projection of each physical model row. A lane of a warp sees 80 ordinary signed 16-bit values spanning five 512-column tiles. Center both 32-bit halves of each component, accumulate the four signed products and a shared signed sum. Restore the bias before the separate exceptional weights. Compare registrations, packet bytes, peak allocation and complete proof times under identical draws.
