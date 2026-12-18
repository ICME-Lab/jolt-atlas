import Akita.RatioSupport
import Akita.CappedMass

/-! I0688. Test either endpoint using just two weighted resource
problems. The negative endpoint reuses the same absolute weights. -/
namespace Akita.RatioPartials
open Finset RatioShell RatioSupport
variable {I : Type} [Fintype I]

def allSums (m w : I → ℤ) (P Q H : ℤ) :=
  ∀ h, attainable m h P Q → ∀ s : Finset I, ∑ i ∈ s, h i*w i ≤ H

def safe (m w : I → ℤ) (P Q B H : ℤ) :=
  ∀ h, attainable m h P Q → ∀ s : Finset I,
    -B ≤ ∑ i ∈ s, h i*w i ∧ ∑ i ∈ s, h i*w i ≤ H

/--
id: F4808
from: [I0673, I0687, I0688, F4620, F4795, F4805, E04853, E04864]
keywords: [arbitrary subset, signed overflow, full boundary, exact budget]

In the interior all absolute products can be charged. On the
closed lower face the code is nonnegative, so only the positive
part of the column contributes to the upper extremum.
-/
theorem sufficient (m w : I → ℤ) (P Q H : ℤ) (hm : ∀ i, 0 < m i) (hq : 0 < Q)
    (ok : test m w P Q H) : allSums m w P Q H := by
  rintro h ⟨x,p,q,c⟩ s
  have sh := RatioShell.necessary m x h P Q p q hm hq c
  have nn (i : I) : 0 ≤ mag h i := abs_nonneg _
  rcases sh.1.eq_or_lt with eq|lt
  · have pos (i : I) : 0 ≤ h i := le_of_not_gt fun a => (sh.2.2.1 i a).ne eq
    have b := ok.2 (mag h) nn (by rw [triangular,eq])
    rw [show mag h=h by funext i; exact abs_of_nonneg (pos i)] at b
    exact (CappedMass.partials h w H pos).mpr b s
  · have top := ok.1 (mag h) nn (by rw [triangular]; omega)
    refine le_trans ?_ top
    apply le_trans _ (sum_le_sum_of_subset_of_nonneg (f:=fun i => mag h i*mag w i)
      (subset_univ s) fun i _ _ => mul_nonneg (nn i) (abs_nonneg _))
    refine sum_le_sum fun i _ => ?_
    unfold mag
    rw [← abs_mul]
    exact le_abs_self _

/--
id: F4809
from: [I0688, F4807, F4808, E04864]
keywords: [support function, partial accumulator, equivalence, signed normalized row]

The two magnitude tests are necessary and sufficient for every
subset sum over all attainable normalized input rows.
-/
theorem criterion (m w : I → ℤ) (P Q H : ℤ) (hm : ∀ i, 0 < m i)
    (hp : 0 < P) (hq : 0 < Q) (hh : 0 ≤ H) :
    allSums m w P Q H ↔ test m w P Q H :=
  ⟨fun ok => RatioSupport.necessary _ _ _ _ _ hm hp hq hh
    (fun h hz => ok h hz univ),sufficient _ _ _ _ _ hm hq⟩

/--
id: F4810
from: [I0673, I0688, F4621, F4807, F4808, E04853, E04864]
keywords: [full sum, order independence, subset safety, normalized accumulator]

A bound on the final output over all possible normalized rows
already bounds every partial sum on every such row.
-/
theorem full (m w : I → ℤ) (P Q H : ℤ) (hm : ∀ i, 0 < m i)
    (hp : 0 < P) (hq : 0 < Q) (hh : 0 ≤ H) :
    allSums m w P Q H ↔ ∀ h, attainable m h P Q → dot h w ≤ H :=
  ⟨fun ok h hz => ok h hz univ,fun ok =>
    sufficient _ _ _ _ _ hm hq (RatioSupport.necessary _ _ _ _ _ hm hp hq hh ok)⟩

/--
id: F4811
from: [I0673, I0688, F4621, F4809, E04754, E04864]
keywords: [asymmetric register, two's complement, signed weights, partial sums, exact width]

Signed safety reuses the strict-budget problem at the smaller
capacity. Only the two positive-part tests differ between signs.
-/
theorem signed (m w : I → ℤ) (P Q B H : ℤ) (hm : ∀ i, 0 < m i)
    (hp : 0 < P) (hq : 0 < Q) (hb : 0 ≤ B) (hh : 0 ≤ H) :
    safe m w P Q B H ↔ cap m (mag w) Q (P-1) (min B H) ∧
      cap m (plus w) Q P H ∧ cap m (plus (-w)) Q P B := by
  have flip : safe m w P Q B H ↔ allSums m w P Q H ∧ allSums m (-w) P Q B := by
    have rev (h : I → ℤ) (s : Finset I) :
        ∑ i ∈ s, h i*(-w) i ≤ B ↔ -B ≤ ∑ i ∈ s, h i*w i := by
      simp only [Pi.neg_apply,mul_neg,sum_neg_distrib]
      omega
    exact ⟨fun ok => ⟨fun h z s => (ok h z s).2,fun h z s => (rev h s).mpr (ok h z s).1⟩,
      fun ok h z s => ⟨(rev h s).mp (ok.2 h z s),ok.1 h z s⟩⟩
  rw [flip,criterion _ _ _ _ _ hm hp hq hh,criterion _ _ _ _ _ hm hp hq hb]
  unfold test
  rw [show mag (-w)=mag w by funext i; simp [mag]]
  constructor
  · rintro ⟨⟨hi,l⟩,⟨lo,r⟩⟩
    exact ⟨fun a nn b => le_min (lo a nn b) (hi a nn b),l,r⟩
  · rintro ⟨both,l,r⟩
    exact ⟨⟨fun a nn b => (le_min_iff.mp (both a nn b)).2,l⟩,
      ⟨fun a nn b => (le_min_iff.mp (both a nn b)).1,r⟩⟩

end Akita.RatioPartials
