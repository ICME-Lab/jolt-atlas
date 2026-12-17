---
id: I0590
from: [I0587, I0117, I0129, F0410, F0414, O0290, O0292, E04189]
keywords: [trace reduction, sumcheck, integer witness, coefficient plane, centered padding, high water mark, CUDA]
---

# Can the final trace sumcheck avoid both a full value table and a physical reread?

The GPU can keep each integer trace plane in its original representation. The final linear-form check currently materializes both factors expanded into the extension field, then holds another half-sized pair array at the first fold. The coefficient side includes sparse corrections at already known coordinates. The value side is cheap to decode.

Consider preserving the coefficient array through its last sparse edit, reading the integer values twice for the first message and its fold, and materializing only the folded pairs. Record the changes to reserved and actually used space separately. Compare the full history and smaller grids, including just above a power of two.

The [padding obstruction](I0117-low-projection.md) matters even if the original coefficients vanish on every padded row. The physical committed plane is zero there. A centered logical variable still has its bias. Check which linear corrections can be carried across every fold without changing terminal messages or authentication. If the signed evaluation is recoverable from the folded logical result and sparse terms, the per-plane reread might be removable as well.

[The first round](../observations/O0293-integer-trace.md) removed one complete field array while preserving packets across the overlapping inputs. F3947 and F3948 also allow recovery from the logical terminal by subtracting the bias and a sparse correction sum. Compare the cost of visiting that support with the signed-plane reread before changing authentication.
