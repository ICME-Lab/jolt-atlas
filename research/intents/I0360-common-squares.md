---
id: I0360
from: [I0001, I0075, I0154, I0162, I0165, I0211, I0219, I0254, I0256, I0263, I0266, I0289, I0358, I0359, F0154, F0406, F0534, F0734, F0738, F0809, F0931, F1221, F1484, F1487, F1712, F2003, F2006, F2008, F2482, F2489, O0026, O0109, E02645, E02648, E02649]
keywords: [RMSNorm, sign check, energy reduction, one Akita point, adaptive scalar, equality round, two address bits, shared mask]
---

# Can a single Akita point verify four square totals?

The [matched product construction](I0359-sign-products.md) handles a prescribed product target and many square constraints simultaneously. Its final projections may have different points. Suppose instead only the four square totals matter. Keep one common mask w over rows. Write X,Y,U,V for the proposed sums of x²,y²,u²,v² with that mask. Fix the four sources and targets before the test. A target can itself be the value of a separately authenticated linear form.

## Spend one scalar

1. Draw s uniformly. Bind H, intended as Σᵢ wᵢ(xᵢ yᵢ−s² uᵢ vᵢ).
2. Draw an independent p. Use A=(1−p)x+py and B=(1−p)u+pv. Demand

       (1−p)²(X−s²U) + p²(Y−s²V) + 2p(1−p)H
         = Σᵢ wᵢ(Aᵢ+sBᵢ)(Aᵢ−sBᵢ).

3. Run an ordinary quadratic equality reduction when w is an equality mask. Unweighted channel sums also accept a normalized mask with all coordinates 1/2 and a known factor in odd characteristic. Other masks require their own treatment.
4. At the resulting row point r bind A(r),B(r) and check their two factors directly. Draw z afterwards. On an Akita table with leading address bits 00,01,10,11 for x,y,u,v, the check of (1−z)A(r)+z B(r) is exactly one evaluation at (z,p,r). No division by s or by a mask entry is required.

## Failure bounds

If any of the four fixed totals is false, at most two s hide both endpoint errors. For each remaining s an arbitrary prior H leaves a nonzero quadratic discrepancy in p. Thus the loss is at most 4/q. Choosing H after p permits correction at every p with 2p(1−p)≠0. With d common equality coordinates freshly projecting the four fixed error tables, the initial loss including s,p is bounded by (d+4)/q. For signs these are individual square errors. For RMSNorm these are differences of energy totals per row, each already summed over features. Finish the channel sums as well as the row sums.

The final scalar projection costs at most 1/q. Budget separately the intervening quadratic rounds, other source claims, PCS security and transcript conversion. [F2491–F2498](../Akita/CommonSquares.lean) and the [axiom report](../../bench/akita-opening-chain/results/common-squares/axioms.log) cover the stated identities, conditional projections, adverse timing and physical point.

## When does this help?

- For [binary counts](I0256-binary-trace.md) set every signed square to one. The product H uses two weighted XOR signs per row. The ordinary [random dummy test](I0351-dummy-digits.md) already enforces bitness if its own degree budget is accepted.
- Four [Q10 head energies](I0165-norm-rows.md) have equal channel counts. Their row totals and signed values must still be authenticated. A low and high reconstruction can use one point per limb group at the same coordinates. A common point across existing commitments does not imply a single physical polynomial.
- For the [two clipped state norms](I0263-norm-sums.md) recover four field energies from the two pairs (Y,Δ) by the invertible relation S=2²⁸Y+Δ. The integer lift still uses Y and Δ with their original bounds. State and upper-word operands are related linear forms on different digits. This example satisfies the gate identity. It does not automatically have the four equal physical panels.

## Compare with an ordinary signed table

Take n=2ᵈ rows, d≥1. Count extension multiplications in a materialized schedule. Ignore scalar control operations, weight construction and opening work. One square, multiplication or fold counts as one operation. Allow one weighted endpoint plus the weighted curvature when both endpoints are unknown, as in [I0289](I0289-projected-fractions.md). A first ordinary coordinate with both endpoints known costs three operations per pair of square inputs. Later square coordinates cost five. On 4n cells this is 3·2n+5·(2n−1)=16n−5.

The new rule can form H with two products and two weightings per row, prepare A,B,sB with three further multiplications and run a two-array product with six operations at each of n−1 pairs. This totals 13n−6 up to scalar work. When s=0 the second operand B need not be recovered from the sum and difference. Bind its separately evaluated value or keep B during the folds, charging this exceptional case. With unit signs, initial selection from a short alphabet changes both ledgers. The [Q10 energy window](../observations/O0026-energy-window.md) already delays three rounds and shares them with linear terms. A new isolated reduction could lose that gain. A claim of a faster proof requires the cost of the shared rounds and the true early arithmetic in both alternatives.
