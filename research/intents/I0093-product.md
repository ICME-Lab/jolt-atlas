---
id: I0093
from: [I0021, I0027, I0087, I0089, I0092, F0058, F0192, F0197]
keywords: [quantized multiplication, rounding carry, low digits, SiLU, MLP]
---

# Can a short carry verify rounding of a quantized product?

Let A be the output of the [seven-cell formula](I0092-seven.md) and U the signed 20-bit up value. Represent U+2¹⁹ with six octal digits from the low end and two top bits. Divide A·U by 16 and round. Sending only the low difference z∈[−8,7] cannot establish that the field expression (A·U−z)/16 represents an integer quotient.

Let u be the low two digits of U and take the short representative A₀=(1−s)((L mod 16)+a)−D for A. For L mod 16, reduce the 10 constants first and then interpolate. Both A−A₀ and U−u are multiples of 16. Since u ranges over 0…63 and A₀ over −4…78, we can check A₀u=16t+z over the integers using a small carry t. Encode t+64 in three digits and z+8 in two.

Downstream operations can then read J=(A·U−z)/16 as the correctly rounded product. The proved ranges for A and U let us omit the 30-bit check for J. G and A share seven cells, U uses seven and the product uses five for 19 cells in total. There is no need to store J itself. [Gate](../Akita/Gate.lean) contains the local correctness argument.
