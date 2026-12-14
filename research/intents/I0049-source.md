---
id: I0049
from: [I0009, I0046, I0048, F0029, F0035, F0037, F0038]
keywords: [coordinatewise extraction, branch density, projection, inner images, kernel vectors]
---

# Can we extract the same original table if responses and partial evaluations vary after projection?

Assume the same bound inner image across all branches. Can using a different pair of accepting branches for each coordinate allow extraction at lower density than requiring a common center for every coordinate? If the extracted tables differ across projections, we have a candidate short kernel vector. If they agree, we can check whether the table satisfies the equations before projection.

Here we study existence given a set of branches satisfying the necessary equations. Consider separately how to find branches efficiently from actual transcripts and how to stay within the branch count specified in the paper.

## Existence and computational cost

In [coordinatewise extraction](../Akita/Dense.lean), if the fraction of exact branches among all candidates exceeds 1/q, a comparison pair exists for each coordinate. Otherwise, for a coordinate with no pair, the values remaining after removing that coordinate would uniquely determine the accepting branch. Allowing different pairs for each of N coordinates requires up to 2N branches. Extraction with N + 1 branches and a common center has different conditions.

Applying the [projection dichotomy](../Akita/Projection.lean) yields one of the following outcomes when the fraction of exact branches across all projection and Fold combinations exceeds 1/a + (1 − 1/a)/q. Here a counts choices for a projection coefficient and q counts choices for a sparse challenge.

- An extracted value satisfying all original equations.
- Two distinct extracted values with the same inner image. Clearing denominators coordinatewise yields the kernel vector of F0038 from a coordinate where the values differ.

To represent the linear relation between the two tables, take the direct product of the original tables and likewise the direct product of the inner maps. The equation comparing the two responses depends on the projection. Partial evaluations need not agree across different projections. This conclusion is stronger than a count that assumes we can uniquely fix the original table in advance. Translating it into protocol security still requires binding to a common inner image, numerical shortness bounds, and the cost of obtaining branches.
