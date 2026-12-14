---
id: I0054
from: [I0024, I0026, I0043, I0052, F0026, F0051, F0052]
keywords: [MoE, expert routing, active rows, linear independence, Fold recovery]
---

# Can Fold uniquely preserve the original rows when restricted to active rows per expert?

Consider inputs supported only on selected rows. With a subring of dimension 64, if token t occupies position (b,j), the corresponding Fold column is c_b X^j. If the columns restricted to the tokens used by an expert are independent, we may recover the values that expert needs even for contexts longer than 64. Include the cost of binding selection, row assignment, and merging.

Compare with avoiding allocation of all rows in the first place. When reusing coefficients or tables, investigate collisions that arise if we drop the conditions.
