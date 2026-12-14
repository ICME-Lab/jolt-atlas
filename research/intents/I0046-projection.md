---
id: I0046
from: [I0009, I0043, I0045, F0019, F0023, F0025, F0028]
keywords: [independent Fold challenges, random projection, partial evaluations, residuals, detection probability]
---

# Can we avoid an extra scan of M while keeping the randomness independent?

Draw projection coefficients β after fixing ZZ. For each row, form one linear expression by mixing the 128 combinations of Θ with β. If we leave the columns intact and M is correct, its partial evaluation e equals the result of applying the same projection to each digit of ZZ and subtracting the offset. The prover computes e from ZZ and fixes it before drawing Fold randomness. Check the responses for M and ZZ against e and e + k, respectively. If we can compute e independently of M, we may need to reread M only for response generation.

When we split the columns of M into several slices, ZZ determines the sum of partial evaluations. Bind the sum and check all slice responses separately. Even without other information, we can obtain the last slice by subtraction. How much additional computation is necessary?

Suppose the original residual is fixed before β and the partial evaluations can depend on β but are independent of the subsequent sparse randomness. How often can errors escape detection? Separate the stage requiring every individual check from the stage that further combines them linearly at random.

## Scope of the count of undetected errors

The [projection count](../Akita/Projection.lean) assumes a choices for each coefficient of β and q choices for each Fold challenge, with invertible differences between distinct values in each set. If at least one false equation is fixed before projection and the projection acts on its entire residual, the fraction passing all checks is at most 1/a + (1 − 1/a)/q. The partial evaluations may be chosen arbitrarily after projection. The count excludes other projections across segments, response-dependent rejection, resampling, recursive aggregation, and commitment binding.

The independent approach can preserve the original separation of random draws. We need additional binding for the linear expression over columns, the sum of partial evaluations, and their connection to later checks. Simply invoking the existing single-point opening may be insufficient.
