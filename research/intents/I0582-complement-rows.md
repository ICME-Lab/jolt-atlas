---
id: I0582
from: [I0001, I0154, I0216, I0272, I0437, I0456, I0533, I0565, I0568, I0575, I0580, I0581, F0731, F0732, F0738, F2975, F2978, F2979, F2981, F3113, F3852, F3884, F3886, F3887, F3888, F3889, F3890, O0268, O0271, E04086, E04087, E04088, E04089]
keywords: [common row weight, complementary vector, equality polynomial, weighted sumcheck, Boolean challenge, cubic fallback, virtual FFN, mixed poles, Akita]
---

# Can the shared hidden direction absorb a whole factor of the row polynomial?

The [separate-weight reduction](I0581-tile-stars.md) checks arbitrary projected Gate and Up terms at a cubic cost. If all of their occurrence projections share a single row vector, many time projections can merge before any model arithmetic. This also changes what the row sumcheck must transmit.

## Where the common factor comes from

Use the [guarded joint column](I0580-joint-column.md) with [mixed poles](I0437-mixed-poles.md). Make each hidden stripe a complete group of 1024 consecutive rows with the same layer, tile and time, wholly inside one chunk. Every active hidden site, including both tails, needs its true Gate and the weight computed on that stripe. A list used for a tail must leave this weight test intact. Keep dummy stripes and the public type term separate. Pack the attention slots independently.

In each chunk the final product descent reads the actual address g and the weight μ at a common leaf point. Use the same ten row coordinates x across chunks. At each of these ten steps bind every message for the step before a fresh independent draw. Every individual claim is fixed at this draw. If any one is false, select the first such claim in a fixed order and apply its individual degree bound. Keep the previous message and terminal checks and their other costs. Only the last descent needs these shared coordinates. A public choice of their order must match the stripe orientation and the actual leaf layout, including the sibling coordinate when applicable.

The hidden address is the linear Gate product. Its z-dependent weight is one plus the time coefficient times U(z)D(z) at that same row. The type term and the one contribute known constants. Multipliers on different chunks and on the two claims can differ. All row dependence of their external coefficients is the same equality vector h at x. Gather the time coefficients separately into one H combination for Gate and one for Up on each tile. Neither the O coefficient from attention nor any star selector is required to share h. If physical tiling breaks a stripe, a hidden mask deletes individual rows, a second unresolved read has a different direction or a grid has fewer active rows, justify each additional factor or use I0581.

## Use the complementary vector

For each good bit x outside {0,1} use the four quantities

    g = (1−x,x)     u = (x,1−x)     d = (1,1)     ω = x(1−x).

For a Boolean bit use

    g = (1,1)       u = (1,1)       d = (1−x,x)   ω = 1.

Take tensor products over bits and write Ω for the product of all scalars. At every row g u = Ω, g d = h and Ω ≠ 0. Thus, for ordinary terms L and hidden terms H,

    Ω Σᵢ (Lᵢ + hᵢ Hᵢ) = Σᵢ gᵢ (uᵢ Lᵢ + Ω dᵢ Hᵢ).

Only products and additions are needed. Reweight the known selector of each ordinary dot product by u. For O apply u to the V side. For grouped vocabulary moments apply u to both public coefficients a,b of y(ay+b), leaving y unchanged. The sparse model values, every weight matrix and all output factors still see the original row draw r. Public terminal coefficients use the product r(i)u(i), which need not sum to one. Evaluate constants with the actual sum. Never apply the complement to both factors.

## Before or after the tile reduction

When folding tiles first, apply Ω to the total. Ordinary star terms in that reduction need the same scale. At the row boundary move this scale onto the known selectors as above. For each hidden tile put Ω d on the Gate and Up sides and leave the mixed right operand unchanged. For O put u on the left side. The tile messages can use the scaled original Boolean total, then the row reduction must use the representation obtained by separately weighting the left terms before summing them across tiles and weighting the ordinary selector. The same identity holds for every cross term because the right operand is unchanged. Retain d as a separate factor on any bad bit. When all bits are good only the collapsed Gate and Up vectors and their right operand need survive into the row check. Alternatively postpone the tile reduction through the star rounds and start with the same row conversion on individual tiles.

For each good bit use the [weighted quadratic](I0154-weighted-rounds.md) with endpoint difference and leading coefficient whenever the dense part permits. On a Boolean bit use an ordinary cubic round. For grouped moments a formerly constant leading coefficient can vary after applying u. Allow a weighted cubic at every such good bit. Replacing the ordinary update by a weighted one keeps the cubic correction t(t²−1). Include the independent dense merge before the shared row. After the last row either use the projected right scalar or fold the tile axis together with the eight remaining vocabulary tile bits of the grouped moment. In the latter case delay all already collapsed linear terms, then the whole tile result through the time rounds. Bind any claimed right operands and the grouped residual before independent linear tests. The model channel check remains quadratic.

A direct path with only seven star bits can group the 140 tiles into two panels of 128. After the shared draws, send two right scalars with independent tests, saving one scalar over an extra quadratic round. For a general number of panels price their additional arithmetic and tests. Compare to the row-merged vocabulary control alone. A byte saving on the communication between two subclaims is a separate issue from the cost of the full model and trace openings, all other column terms and actual CUDA throughput.

[F3891–F3896](../Akita/ComplementRows.lean) and the [axiom audit](../../bench/akita-opening-chain/results/complement-rows/axioms.log) check the selector products, equivalence for a false as well as a true claim, the post-tile cross terms, and the weighted cubic rule and its three-root bound. The common hidden direction remains a layout hypothesis.

[O0281](../observations/O0281-complement-rows.md) reached one row and channel point for all 625 logical matrices under generated directions. Delay tiles through the row in a first dyadic prototype. The direct choice is still open. Early panels save 16 or 15 extension elements per request versus waiting, while expanding the tile pair arithmetic by about three orders of magnitude. First establish how to produce and bind the hidden directions and how to handle every finite label.
