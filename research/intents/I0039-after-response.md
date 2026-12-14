---
id: I0039
from: [I0011, I0012, I0023, F0001, F0003, F0005, F0009]
keywords: [partial evaluation, Fold response, additive maps, challenge ring, retained state]
---

# Which later reads can a partial evaluation and one response support together?

Consider one opening for a single group. Let xᵢ denote the original digits of block i and H(xᵢ) its partial evaluation and inner image. Assume H is a common linear map over the challenge ring. Retain each H(xᵢ) and z = Σ cᵢ xᵢ. We consider reconstructed values. If separately retained digits or compression data allow further distinctions, include that information in the analysis.

Can we express the condition for determining a later read Σ Lᵢ(xᵢ) solely in terms of the directions H annihilates? As with columnwise reads, Lᵢ may be additive without being linear over the challenge ring. When rereading the same map separately for every block, we also want to determine how much additional information is necessary.
