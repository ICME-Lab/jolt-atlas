import Akita.NormalizedLeaf
import Akita.TwoPoints
import Akita.WeightedRound

/-! I0249 and I0250. Keep the large part of the last product level
unscaled. A complementary pairing can leave one weighted axis. -/
namespace Akita.LateScale
open Finset Polynomial NormalizedLeaf TreeEndpoints LowProjection
noncomputable section
variable {F I : Type*} [Field F]

/--
id: F1630
from: [I0249]
keywords: [constant lift, raw child, multilinear fold, commuting scalar]

Dividing each child by the same nonzero constant over a subcube
can wait until the last fold restricted to that subcube. -/
theorem delay (s : Finset I) (w a : I → F) (c : F) :
    (∑ i ∈ s, w i * (c⁻¹ * a i)) = c⁻¹ * ∑ i ∈ s, w i * a i := by
  rw [mul_sum]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F1631
from: [I0249, F1619]
keywords: [raw fraction, weighted gate, bilinear product, lift factor]

On the reduced cube both original fraction coordinates are recovered
by scaling the gate by the product of the two lifts. This covers
the scalar product in the second coordinate as well. -/
theorem convert (a b : F × F) (c d : F) (hc : c ≠ 0) (hd : d ≠ 0) :
    rescale (c*d) (join (rescale c⁻¹ a) (rescale d⁻¹ b)) = join a b := by
  rw [NormalizedLeaf.gate]
  apply Prod.ext <;> simp only [rescale] <;> field_simp

/--
id: F1632
from: [I0249, F1471]
keywords: [two comparison points, secant correction, scalar product, padded leaf]

At the gate below the copy interpolation, correct the public slope
product before changing coordinates. A constant child has slope zero. -/
theorem copies (u a b x y c d : F) (hc : c ≠ 0) (hd : d ≠ 0) :
    TwoPoints.line u (a*b) ((a+x)*(b+y)) - TwoPoints.corr u x y =
      (c*d) * ((c⁻¹*(a+u*x)) * (d⁻¹*(b+u*y))) := by
  rw [TwoPoints.bilinear, add_sub_cancel_right]
  field_simp

/--
id: F1633
from: [I0250]
keywords: [complementary exponents, role bit, weighted endpoints]

Two half-cubes with public product factors c and d change the two
weights of one coordinate. They cannot both vanish even if the
sum of the changed weights vanishes. -/
theorem axis (x c d : F) (hc : c ≠ 0) (hd : d ≠ 0) :
    ((1-x)*c ≠ 0 ∨ x*d ≠ 0) ∧
    ∀ a b : F, (1-x)*(c*a)+x*(d*b) = ((1-x)*c)*a+(x*d)*b := by
  constructor
  · by_cases h : x = 0
    · exact Or.inl (by simpa [h] using hc)
    exact Or.inr (mul_ne_zero h hd)
  intro a b
  ring

section Decode
variable [DecidableEq F]
def recover (u v s m : F) : F × F :=
  if v = 0 then (s/u,m) else (m,(s-u*m)/v)

def message (u v s m k : F) : F[X] :=
  let a := recover u v s m
  WeightedRound.wire 0 a.1 (a.2-a.1) k

/--
id: F1634
from: [I0250, F0729]
keywords: [weighted sumcheck, nonstandard weight, exceptional endpoint]

Send one endpoint and one quadratic coefficient. For every message
the decoder satisfies the required linear equation. -/
theorem consistent (u v s m k : F) (nz : u ≠ 0 ∨ v ≠ 0) :
    u*(message u v s m k).eval 0 + v*(message u v s m k).eval 1 = s := by
  simp only [message, WeightedRound.evalWire, WeightedRound.update, recover]
  by_cases h : v = 0
  · have g := nz.resolve_right (not_not.mpr h)
    simp [h]
    field_simp
  simp only [if_neg h]
  field_simp
  ring

/--
id: F1635
from: [I0250, F0729, F0732]
keywords: [weighted sumcheck, arbitrary endpoint weights, completeness]

The honest endpoint is the one whose opposite weight is nonzero.
There is no normalization by the sum of the two weights. -/
theorem complete (u v t : F) (nz : u ≠ 0 ∨ v ≠ 0)
    (p : F[X]) (hp : p.natDegree ≤ 2) :
    (message u v (u*p.eval 0+v*p.eval 1)
        (if v = 0 then p.eval 1 else p.eval 0) (p.coeff 2)).eval t = p.eval t := by
  have h : recover u v (u*p.eval 0+v*p.eval 1)
        (if v = 0 then p.eval 1 else p.eval 0) = (p.eval 0,p.eval 1) := by
    by_cases e : v = 0
    · have g := nz.resolve_right (not_not.mpr e)
      simp [recover, e, g]
    simp [recover, e]
  simp only [message, h, WeightedRound.evalWire]
  simpa using WeightedRound.complete 0 t p hp

/--
id: F1636
from: [I0250, F0730, F1634]
keywords: [conditional soundness, two samples, quadratic, exceptional weights]

With a false incoming weighted sum and a fixed message, at most
two field points inherit the correct value. -/
theorem bad (u v s m k : F) (nz : u ≠ 0 ∨ v ≠ 0)
    (p : F[X]) (hp : p.natDegree ≤ 2) (wrong : s ≠ u*p.eval 0+v*p.eval 1)
    (a : Finset F) (ok : ∀ t ∈ a, (message u v s m k).eval t = p.eval t) :
    a.card ≤ 2 := by
  have ne : message u v s m k - p ≠ 0 := by
    intro eq
    rw [← sub_eq_zero.mp eq, consistent u v s m k nz] at wrong
    exact wrong rfl
  have deg : (message u v s m k).natDegree ≤ 2 := WeightedRound.degreeBound ..
  refine (card_le_card (t := (message u v s m k - p).roots.toFinset) ?_).trans
    ((Multiset.toFinset_card_le _).trans ((card_roots' _).trans
      ((natDegree_sub_le _ _).trans (max_le deg hp))))
  intro t ht
  apply Multiset.mem_toFinset.mpr
  apply (mem_roots ne).mpr
  rw [IsRoot.def, eval_sub, ok t ht, sub_self]

end Decode

/--
id: F1637
from: [I0249, F1622]
keywords: [normalized terminal, padded identity, virtual shift]

Neutral padding receives the same lift as the rest of its role.
The correction accounts for that known term exactly. -/
theorem padded (z b : F) (s : Finset I) (w c u h g : I → F) (live : I → Prop)
    [DecidablePred live] (nz : ∀ i ∈ s, c i ≠ 0) :
    (∑ i ∈ s, w i * (c i)⁻¹ * (if live i then z-(c i*(u i+h i)-b*g i) else 1)) =
      (∑ i ∈ s, w i * (if live i then (c i)⁻¹*(z+b*g i)-h i else (c i)⁻¹)) -
        ∑ i ∈ s, w i * (if live i then u i else 0) := by
  rw [← sum_sub_distrib]
  apply sum_congr rfl
  intro i hi
  by_cases e : live i
  · have q := congrArg Prod.snd (NormalizedLeaf.leaf z (c i) (u i) (h i) b (g i) (nz i hi))
    simp only [rescale] at q
    simp only [if_pos e]
    rw [mul_assoc, q, mul_sub _ _ (u i)]
  simp [e]

end
end Akita.LateScale
