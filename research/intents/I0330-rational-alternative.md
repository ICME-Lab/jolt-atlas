---
id: I0330
from: [I0329, F2323, E02551, E02554]
keywords: [linear inequalities, rational feasibility, rational Farkas lemma, Fourier Motzkin elimination, dual certificate]
---

# What alternative is sufficient for a finite alphabet?

In the [rectangle certificate](I0329-axis-bounds.md), testing a proposed obstruction by summing the inequalities is easy. To know whether a more complicated proof is worth exploring, the converse matters. State the finite alternative over ℚ so both its solutions and counterexamples admit finite denominators. No appeal to continuity, rounding of an optimizer or unattained optimum is needed.

Let A be a rational matrix, b a rational vector and S a finite set of variables. Either the inequalities Σ_{v∈S} Aᵢᵥ xᵥ ≤ bᵢ have a rational solution or one nonnegative rational combination of the inequalities cancels every selected variable and has a negative right side, exclusively.

Use [Fourier–Motzkin elimination](https://courses.grainger.illinois.edu/cs586/sp2022/main.pdf#page=34). Eliminate v by combining each negative row i and positive row j in the ratio Aⱼᵥ to −Aᵢᵥ. Keep the zero rows. Set invalid index combinations to zero to simplify finite indexing. Any obstruction after elimination pulls back to the original system. For the return step all lower bounds on v now lie below all its upper bounds. Take the greatest lower endpoint if present, else the least upper endpoint if present, else zero. With no variables left a negative constant row itself gives the obstruction.

[F2327–F2330](../Akita/RationalAlternative.lean) prove the alternative by this route. It is a mathematical existence argument. The number of rows need not stay small. Use the resulting marginal formulation for exploring actual values. Any chosen public integer certificate needs separate bounds to be useful at the Akita characteristic.
