---
id: I0378
from: [I0048, I0049, I0296, I0361, I0376, I0377, F0036, F0038, F2501, F2503, F2581, F2584, F2591, E02719, E02722]
keywords: [two-axis Fold, special soundness, secant, quadratic extraction, kernel norm, weak opening]
---

# Can a common inner difference avoid multiplying both gap bounds?

Use [the two message boundaries](I0376-nested-gram.md) and [three retained rows](I0377-fork-rectangle.md). Consider one original coordinate. Fix H and B as in the linear and quadratic tests. Let size be a natural-valued function with size(u−v)≤size(u)+size(v). On each relevant line require that all three challenge differences are units with operator bounds Dₐ or Dᵦ on the original size. Let M bound submitted responses. The offsets on each inner line may depend on the outer point.

## A local triple

For response values z,u,v at a,t,r suppose H(u−z)=(t−a)E and H(v−z)=(r−a)E. These are exact differences at a single coordinate. Then

    k = (r−a)(u−z) − (t−a)(v−z)
      = (r−a)u − ((t−a)v − (t−r)z)

is in the kernel of H with size at most 3DM. This uses all three actual differences and the common base. If k=0 then x=(t−a)⁻¹(u−z) has Hx=E and v−z=(r−a)x. If the B diagonals at the three points equal the same quadratic with leading coefficient q, [F2501](../Akita/QuadraticForks.lean) gives B(x,x)=q. Only the cleared size of x is bounded.

## Nesting with a shared inner pair

Recover three intermediate columns this way, with inner kernel cutoff 3DᵦM. Their linear images are W+sE and their diagonals are s²q+sℓ+c at the three outer symbols s. These are the properties needed from the messages fixed before the outer draw. Let d be the common inner difference. Each intermediate column y has size(d y)≤2M. Work with the outer size y ↦ size(d y). Subadditivity and the Dₐ bounds survive because the actions commute. A nonzero outer kernel h gives a nonzero original kernel d h since d is a unit.

Thus either a nonzero original kernel has size ≤max(3DᵦM,6DₐM) or the original coordinate has a weak opening x with

    Hx=E,    B(x,x)=q,    size(((t−a)d)x) ≤ 4M.

The independent quadratic tests do not require a common third inner symbol. The two-axis product remains in the multiplier of x, which matters for comparing two extracted sources and for honest response bounds. The implication concerns one coordinate under exact tests. It neither recovers a bounded integer source nor prices access to a third row with the common pair. The weighted first matrix requires a separate argument.

See [F2592–F2595](../Akita/SharedSecant.lean) and [the axiom inspection](../../bench/akita-opening-chain/results/shared-secant/axioms.log).
