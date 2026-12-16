---
id: I0536
from: [I0001, I0072, I0100, I0272, I0313, I0436, I0443, I0455, I0532, I0533, I0534, F0534, F0666, F0949, F1806, F1808, F1811, F1812, F3574, F3582, F3583, F3586, F3590, F3591, E03738, E03744, E03754, E03755, E03756, E03762]
keywords: [increment column, top guard, linear functional, column lookup, short digit, weighted histogram, attention, virtual FFN]
---

# Can the message above the selected level use only small digits?

[The three-factor rule](I0532-level-product.md) needs all coefficients of the projected polynomial before evaluation. Its [time-first contraction](I0533-level-ffn.md) forms the levels through L in the ordinary inference pass and then needs the terms at higher levels as well. The last cumulative label in those extra terms can be large.

## Change the table basis

For cumulative labels eᵢ on a fixed address, write d₀=e₀ and dᵢ=eᵢ−r eᵢ₋₁ in radix r. For consistent nearest labels and even radix require |dᵢ|≤r/2 at every positive level. This includes either half sign. Check the finite table and tails, or recompute the bound for the actual definition. With E the polynomial of cumulative labels, use the increment polynomial

    d=(1−rz)E+z^(L+1) r eᴸ,     Φ(P)=Σ_{k=0}^L r^(L−k) [zᵏ]P.

Then Φ(wd)=[zᴸ]wE. This is an exact change of the proof. At L=2 the first three coefficients of U d are the first three of U E with r times the previous one subtracted. Both additional coefficients are small before projection, U₁d₂+U₂d₁ and U₂d₂. In every term at degree above L, both indices must be positive. With signed radix-eight digits, |Uᵢ|≤4‖H‖₁ for i>0. The last two magnitudes are bounded by 32‖H‖₁ and 16‖H‖₁. Evaluate the costs of [signed temporal contractions](I0455-split-contraction.md) and include all three original inference planes. This argument gives no smallness after an arbitrary field projection.

## Guard in the top position

Take one occurrence polynomial a and a registered function b of its fixed key. Require one shared coefficient of a to equal one. For the Gate choose a=w+z^(2L+1), b=d. Here w is the projected product of Up and Down with degree ≤2L. Use Φ on the product of degree at most 3L+1. This saves L coefficients relative to the previous padded column bound of 4L+1. The same top guard would also work with the original cumulative table and a single selected coefficient.

For [attention](I0534-level-value.md), include the sum and predecessor weights u,v and predecessor label f. Put

    a=w+u+z^(2L+1)v+z^(2L+2),    b=d+z^(L+2) f.

Use Φ on the low coefficients plus coefficient 3L+3 of the product. The former gives the centered value and u eᴸ, the latter gives v f. Degree is at most 3L+4. Remove the constant diagonal separately. The fine threshold and its two inequalities remain necessary.

Bind the whole summed polynomial before the column challenge z, checking the target by its specified linear functional. At that point form one late histogram using a(z), then take two independent poles. If a fixed key is missing, its fiber has a nonzero coefficient at the common guard position for fewer occurrences than the characteristic. A wrong polynomial also agrees only on a degree-bounded set. For degrees A and B of the occurrence and label factors, field size Q, N occurrences and dictionary size D the ideal error contribution is at most

    (A+B)/Q + (N+D−1)²/Q².

[F3598–F3604](../Akita/IncrementTest.lean) cover the basis change, functionals, arbitrary common unit coefficient and ideal reduction. [Axiom audit](../../bench/akita-opening-chain/results/increment-test/axioms.log). This assumes fixed keys, functions, masks and claimed projection, one fixed histogram after z, valid degree checks, rejection of zero denominators and true terminal evaluations. Other sumchecks, PCS, integer lifting and noninteractive security are separate.

[Two independent variables](I0539-two-faces.md) allow different matrix refinements at a cost of five or six free field elements. The exact carry perturbation depends on the same table increments.
