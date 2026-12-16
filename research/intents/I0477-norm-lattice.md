---
id: I0477
from: [I0001, I0147, I0192, I0412, I0419, I0425, I0432, I0443, I0457, I0474, I0475, I0476, F0049, F0058, F3120, F3250, F3251, F3252, F3253, F3258, F3259, F3260, O0189, O0190, E03368, E03379, E03381, E03382, E03383, E03384, E03386, E03387]
keywords: [Qwen3-0.6B, Q12, integer lattice, E8, doubly even code, parity, modular Gram, energy wrap, low-bit correction, register quantization]
---

# Which Q12 heads need a second projection?

[The registration screen](../observations/O0189-raw-head.md) reduced precision on 129 heads to fit S=‖WY‖² in the base field. That loss was visible at the [fixed positions](../observations/O0190-head-cells.md). Work at scale 4096 on every head and set ε=4295·4096²/32 and R=S+ε. The field supplies a residue of R. Recover the [normalization interval](I0476-head-cells.md) even for R≥P. The proofs assume authenticated integer Y and W, and the [gain-weighted radius](I0474-raw-head.md) for each specified matrix.

## Change the columns at registration

Choose D in {1,2,4,8,16}. For every column w require D∣wᵀw and for every pair of columns require D∣2wᵀw′. Check R<DP with the actual rounded weights. Then D∣R for all integer inputs by F3264. The canonical representative of R/D in the field is the exact nonnegative integer by F3265. This reuses the same raw energy equation, without another projection or a low digit of R.

[QuIP#](https://arxiv.org/abs/2402.04396) explores lattice codebooks for weight compression. Here the block direction is chosen to force a property of an entire future projected vector. Use [Construction A on the extended Hamming code](https://www.math.rwth-aachen.de/homes/Gabriele.Nebe/LATTICES/E8_code.html) or [the two cosets of E8](https://link.springer.com/content/pdf/10.1007/JHEP03%282021%29160.pdf#page=69). Minimize the ordinary squared error to the scaled BF16 column within each rule. Select the first passing rule in ascending order of D.

- For D=2 choose the nearest integer vector of even sum. If a correction is needed, move one coordinate away from the initial nearest value at the smallest increase in squared error. Ties can cost zero.
- For D=4, in blocks of eight coordinates use parity words given by the 16 affine functions on three bits. Each word has weight zero, four or eight. The set is linear. Since a square is its parity modulo four, each norm is zero modulo four.
- For D=8 use blocks with common parity and sum divisible by four. All odd squares are one modulo eight. For an even block divide by two and use the first rule. This is twice the integer or half-integer description of E8.
- For D=16 double the D=4 lattice. In every case the set is closed under addition, so subtracting two individual norms from the norm of the sum proves the doubled cross condition.

Write D=2^(2s+l) with l=0 or 1. For each endpoint compute the original scale from 2^(19+l)(R/D), using k−s instead of k. This requires only two tables for all exponents. The head coefficient shift ν is selected against the original cap on R. The registered bounds of [F3260–F3261](../Akita/HeadCells.lean) still apply since 256·4668+2048<1200000, even at shift 12.

## Keep the Q12 columns exactly

Take V at one of the earlier safe scales and W at the original Q12 grid. Let a=2 or 4 be the ratio, D=a² and E=W−aV. Let T=‖VY‖²+ε/D. The short correction follows from F3266.

    R = D T + C,      C = ⟨EY,(2W−E)Y⟩.

Given a registered radius H(A) on ‖AY‖, use B=H(E)·min(H(2W−E),2H(W)+H(E)) as the cap on |C|. It does not require a separate C source. Prove the two squared energies, or reduce one to a check on E and W. Charge the extra projection. Computing E at a verifier point from a field evaluation of W alone would be unjustified.

For the chosen label [L,U] require 0≤L≤U<DP, U−L<2⁶¹ and the appropriate exponent for the head. Split crossing intervals at P and 4P. Bind the allowed pieces to the head class. Check the two field distances d=R−L and e=U−R with 61-bit bounds. Then d+e=U−L over the integers by F3267. The extra relation is one signed word group per row

    K = T − floor(L/D)   in the field.

For a signed b-bit range require D·2^(b−1)+B+(U−L)+D−1 < P. This ensures

    DK + C = L mod D + d

as ordinary integers. Consequently L+d−R is a multiple of DP and has magnitude below DP, giving the desired cell by F3268. Honest K has magnitude at most floor((B+U−L+D−1)/D). All bounds must use the admitted label class. Arbitrarily choosing a label several periods higher is excluded by the class and exponent checks.

See [Lean](../Akita/NormLattice.lean), [axiom audit](../../bench/akita-opening-chain/results/norm-lattice/axioms.log) and [O0191](../observations/O0191-norm-lattice.md). The arithmetic changes the Q/K procedure relative to shaped g26. Exact Q12 here refers to preserving its registered projection weights and the new raw-head rule. It does not preserve the first rounding of g26. The evidence favors screening the lattice construction as a low-overhead option. Tighter model-only caps could reduce the number of heads requiring either construction.
