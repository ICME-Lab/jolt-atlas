---
id: I0640
from: [I0001, I0456, I0568, I0575, I0581, I0582, I0599, I0614, I0638, I0639, O0029, O0036, O0312, O0346, F0202, F3113, F3852, F3853, F3854, F3885, F3886, F3888, F4174, E04585, E04593, E04594, E04595, E04596]
keywords: [matrix terminal, partial sumcheck, bilinear projection, public selector, delayed summand, trace residual, two shifts, CUDA Graphs]
---

# Can a row-to-column reduction send one projected factor?

In the long [mixed packet](../observations/O0346-mixed-slabs.md) 91968 bytes per lane are the matrix check. At its common row point the producer sends all three fields of each of 783 terms. After ten more column challenges it sends all three fields of each of 867 reads plus 737 physical tile evaluations. Several are prescribed or linear in the remaining trace. Keep all 737 physical evaluations at exactly this point, with the public edits applied only to obtain logical values.

## Delay the 643 linear rows

Write the claim following the ten cubic row rounds as

    L + Σᵢ (βᵢ·Aᵢ)Bᵢ.

L is the sum for all 643 terms with public right one. The other 140 terms cover 84 Up/Down pairs and 56 Value/output pairs. Put their two factors in separate arrays with zero padding to 256. Apply eight quadratic rounds to these active factors. By the [deferred update](I0575-deferred-updates.md) the omitted second endpoint carries L automatically at the product θ of the eight challenges. A zero coordinate is a normal challenge.

Now write the left endpoint as X+Y where X uses the 84 matrix inputs and Y the 56 direct Value reads. Write Z for the right endpoint. The reduced claim G should be θL+(X+Y)Z. Bind one scalar d for Z. The [Down test](I0456-routed-ffn.md) applies with arbitrary previously fixed summand θL. Draw λ after d and reduce

    G+λd = θL+dX+λZ+dY.

Use fresh random coins in all modes. Treat the values, registration, auxiliary roots and the earlier linear obligations as fixed whenever required by that test.

## Delay the 56 Value inputs

The first three terms each expand into existing columns with coefficients determined by public selectors, the term challenges, d and λ. Each logical matrix product still uses its own shift selector before folding. Carry dY as a single delayed summand of the cubic column checks. Its final coefficient is d times the product of the ten column challenges. Each product of coordinates is already the all-ones entry of an equality table. No division, second scalar or new evaluation point is needed.

After the 737 physical tile values, bind and derive a fresh γ. Correct each logical matrix value at the common row and column point, reconstruct the public shift and known channel factors, and send the remaining linear column check to the existing trace at weight γ. Include the delayed Value coefficient in the same scaled check. Test the branch with independent factor verification, especially the late d and γ order, a mixed tile correction, tied final channels and padded terms. Assess the new transcript under the same conditional assumptions as [O0312](../observations/O0312-work-factor.md).

Using only the active pairs removes four fields compared with folding all 783 terms. The cubic carry removes one more. Predict a 13040-byte matrix section including the original one-field share and 737 physical openings, or 78928 bytes less per lane. Price the eight new quadratic challenges, fewer vector draws, extra device work and independent reader costs against [the weighted trees](I0639-weighted-device.md).
