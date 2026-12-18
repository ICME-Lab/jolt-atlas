---
id: I0746
from: [I0098, I0181, I0611, I0736, I0744, I0745, F5489, F5553, O0396, O0398, E05312]
keywords: [long request, QK, half rectangle, score regeneration, GKR, device tape]
---

# Can a fixed-size fraction workspace measure the actual long causal reduction?

Use the continuous teacher-forced forward of O0396. Retain the rotated query vectors, grouped keys, projected values and full-row shifts. Choose fixed coefficients for an isolated experiment with the actual affine weight form w(t,k)=a(t)+b(t)V(k). Check the full causal domain, including both halves of the diagonal. The coefficients do not represent the earlier transcript of a long LLM proof.

Reflect about the full sequence length n. A rectangle has n/2 by n sites for each of h consecutive heads. A stored site (t,k), t≥n/2, refers to itself for k≤t and (n−1−t,n−1−k) otherwise. Restore the first half diagonal separately. At 4096, 8192 and 16384 positions h is 32, 8 and 2 respectively. Keep h=128 at 1024. There are at most 2²⁸ sites in each slab. The diagonal is one extra slab with neutral padding.

Rebuild the scores from Q and K twice. Form the histogram and fix its digest before the pole. Rebuild the leaves and use I0744 separately per slab. Count all generated field messages and the cost of regeneration. Check both the rational sum against the histogram and the returned point against the original vectors. For each feature coordinate use an inclusive prefix with the original key weights in the second half and an exclusive prefix with reversed key weights in the first. The shift, intercept and slope require only the corresponding constant and projected-value prefixes. This independent test must never assume that the retained gap equals the regenerated one.

A separate reader can replay the paired reduction and the device transcript. The reference histogram and QK endpoints are conditional inputs to such a check. A digest in a timing harness is insufficient to prove their relationship to model execution. Account for the missing authenticated openings, table evaluation and coordinate checks separately. The baseline sends separate trees. Test a cut or high-axis batching against this baseline.
