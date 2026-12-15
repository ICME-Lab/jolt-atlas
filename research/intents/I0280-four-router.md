---
id: I0280
from: [I0001, I0258, I0262, I0266, I0269, I0270, I0279, F0058, F1670, F1671, F1672, F1674, F1861, F1893, F1896, E02300, E02301, E02304, E02305]
keywords: [integer lift, saturation, complementarity, first maximum, expert routing, diagonalization, affine dimension, short source, Akita]
---

# Can the range proof itself supply the missing quadratics?

[The seven-block bound](I0279-diagonal-router.md) fixes which polynomials must be represented on every field input. The actual statement only concerns the integer graph. Change the polynomial tests while keeping the same eight range memberships and the common opening coordinate. Assume the [original high quotient and low-bit procedure](I0258-router-ranges.md). Use the prime 18446744073709551557, with range keys accepted as the embedded integers in [0,131072). The authenticated projected membership assumption matters. No shortness of a field element is inferred merely from the honest encoding.

## Saturation

Let y be a signed 16-bit high quotient, k its clamp to [−C,C], C=2047, u=y−k and z=y−2k. The honest positive and negative parts p,n of u satisfy

    (C−k)p + (C+k)n = 0
    4C(p+n) = 4k(p−n) = y²−z².

Store y and z. Use k=(y−z)/2, u=y−k, d=(y²−z²)/(4C), p=(d+u)/2, n=(d−u)/2 on Boolean sites. Check the five keys

    k+C, C−k, p, n, 2(y+32768).

The first pair fixes an integer k. The next two supply p,n and hence y=k+p−n as small integers. The last key can only encode twice the shifted y. Its division is safe because y already has an integer lift. The difference of squares now gives the first equality over the integers. Each summand is nonnegative, so p>0 implies k=C and n>0 implies k=−C. This also forces the correct distance at either endpoint. For another saturation width C>0 the same argument applies if the lifts and honest word sizes fit, 4C is invertible and 16CB is below the modulus for the tested distance cap B. One must price those keys. [A dense Q/K/V graph](I0262-clamp-starts.md) already uses just two typed reads and [its sparse version](I0270-sparse-branches.md) can use fewer sources.

## Selection

Let l be the three retained bits, s=8k+l, v the authenticated winning score, and r the selected indicator. Store just

    a = s−32767r+16384
    b = s−32769r+16384.

Use r=(a−b)/2, s=(a+b−32768)/2+32768r, l=s−8k. The original raw word W is 8u+s. Use v and s in [−16376,16383]. The final three keys and two checks are

    l, 7−l, v−sᵢ−Lᵢ   where Lᵢ=Σ_{j>i} rⱼ
    Σᵢ rᵢ=1
    rᵢ(v−sᵢ+32768(rᵢ−1))=0.

The first two keys establish the s bound. The last is a tie correction and an integer certificate for Lᵢ. It puts Lᵢ between −163830 and 32759. Together with L₋₁=1 this forces every adjacent difference rᵢ to be an integer of magnitude at most 196589. The short product in the last test lifts to zero. A nonzero rᵢ forces rᵢ=1 and v=sᵢ because |v−sᵢ|<32768. Mass and the row length then imply a unique marked site. Its suffix is zero. Every earlier suffix is one, forcing strict precedence. Conversely the first winner gives gaps from 0 through 32759. Dropping the attainment test would again admit an inflated v.

Four times the last polynomial is 4(v−32768)r−(a−16384)²+(b−16384)². Thus a complete projection of all eight keys, mass, selection and W needs only weighted single-block terms of degree at most two plus constants. Use the prefix transpose for the last key even for an arbitrary submitted r. Form each product on Boolean inputs first. When extending the sum, use the full physical polynomial for the current block and its square with the corresponding multilinear coefficients as in I0279. The degree including the weight is three. The earlier time reduction of a routed product still charges one selector evaluation and may have degree four. A commitment to squared values is unnecessary.

## What four means

At fixed v=16383 consider one site with (y,l,r) equal to (0,0,0), (0,1,0), (1,0,0), (2048,0,0), (2047,7,1). A different site can win in each of the first four cases. The resulting points (y,k,s,r) satisfy no common nontrivial affine equation. If m per-site field sources with fixed affine decoders recover all four outputs, their affine image has dimension at most m, so m≥4. This restriction allows arbitrary encoders. It excludes shared side information, specialized support and nonlinear decoders.

For 128 experts the total becomes 512 signed entries per time instead of 896 for the seven squares. The original non-diagonal layout used 640 such entries plus seven bits. Two independent halves fit arithmetically in 1024. Saving a physical Akita polynomial requires compatible occupants, common coordinates, binding all linear projections and a consistent allocation across slots. The number of range occurrences is unchanged.

[The proofs](../Akita/FourRouter.lean) give the integer clamp lemma F1898, field recovery F1899–F1900, the identities and honest widths F1901–F1902, the transpose, lift and first maximum F1903–F1906 and the affine obstruction F1907. [The axiom checks](../../bench/akita-opening-chain/results/four-router/axioms.log) concern these claims. Neither the lookup reduction nor the cryptographic composition or execution time follows from the arithmetic proof.
