---
id: I0713
from: [I0001, I0268, I0695, I0697, I0698, I0704, I0705, I0706, I0708, I0712, F3039, F4510, F4985, F5117, F5124, F5135, F5160, F5183, F5301, F5308, F5312, E05091, E05093, E05095, E05097, E05098, E05100, E05102, E05103]
keywords: [coupled address, signed half, normalization, adjacent rounding, virtual direction, full box, local width, four squares]
---

# What is the smallest local address budget for the two directions?

For the current integer divisor d of [the ceiling rule](I0705-ceiling-direction.md), take 1024 channels, R=8192 and an externally bounded source. Require the same public divisor and the same two score signs. A retained set is a constraint on which positions the prior comparison can change. Aim to preserve [every feasible retention request](I0712-forced-changes.md) and its optimum prior score on the old high band.

A full direction pair looks like a 15-bit quantity. A separate remainder needs 30 more bits. Yet the sign of the remainder is constrained when the current direction hits ±R, and a useful change can occur only near a boundary. Can the same function for the two residual addresses carry all this information in 44 bits? Test whether the virtual address can be moved to the direction without an extra range opening.

For a lower bound require that a complete fixed local decoder recovers the scalar source from the three addresses at a fixed divisor. Use actual bounded rows to distinguish this claim from a count of formal input pairs. Independently price the extra scalar functions when every point of the mixed box must be safe for rounding. Authentication and proving time are separate questions.

## A mixed box on the high band

Take d from 402653184 to 805306367 inclusive. This includes [the reference band](I0695-shift-cell.md). For unsigned b,u below 16384 and l below 65536, let f(v) be −1 below 8192, +1 from 57344 and zero in between. Use the same f for both explicit words.

```text
h = b−8192−f(u)
k = h+f(l)
y = 49152u+(d−805306368)(1+f(u))+l−8192−8192f(l)
X = dh+y−⌊d/2⌋
```

Each half covers 8192 consecutive chunks of length 49152. The outer pieces of the l word duplicate 8192 positions at each end of a chunk, allowing optional steps. The upper test forces the residual to point inward at h=±8192. The [support lemma](../Akita/UsefulStep.lean) shows that any nonlosing legal change is within the first or last 8192 positions of the full interval. The [local decoder](../Akita/HalfAddress.lean) covers all such choices and every raw address rounds correctly. Some raw steps would lose score. This has no effect on completeness.

The d f(u) terms cancel in X. [The field read](../Akita/HalfWire.lean) recovers b virtually using the public inverse of d. The 14-bit range of b is still checked. The [full equivalence](../Akita/HalfPacket.lean) preserves every retained set and, by construction, attains the best constrained score. With no required retentions it projects to the ceiling of the same rational optimum. It uses [the shared score tests](../Akita/DirectionChecks.lean) and the existing pooled guard.

The logical local width is 44 bits instead of 48. This is still three range positions, with two explicit addresses and one derived address. It does not measure wire size or proving time. [I0714](I0714-loose-directions.md) studies when even the derived address test can be omitted. A related construction duplicates only the true boundaries, allowing the score difference to bound the squared norm. The fixed local lower bound is a separate question.
