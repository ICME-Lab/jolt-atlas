import Akita.PairedProduct
import Akita.ProjectedFractions

/-! I0437. Combine the two independently sampled reciprocal probes
before the first gate. Every original address and weight remains fixed. -/
namespace Akita.MixedPoles
open Finset LateResidues ColumnLookup
open Suffix (Q bound sectionAt)
noncomputable section
variable {F I : Type*} [Field F]

def center (a b t : F) := a+t*(b-a)
def ker (a b t x w : F) := (center a b t-x)*w / ((a-x)*(b-x))

/--
id: F2975
from: [I0437, I0216, E03051, E03052]
keywords: [two poles, partial fractions, coincident poles, shared numerator]

The mixed reciprocal identity needs no inverse of the distance between poles.
-/
theorem split (a b t x w : F) (ha : a ≠ x) (hb : b ≠ x) :
    ker a b t x w = w/(b-x)+t*(w/(a-x)-w/(b-x)) := by
  unfold ker center
  field_simp [sub_ne_zero.mpr ha, sub_ne_zero.mpr hb]
  ring

/--
id: F2976
from: [I0437, F2975]
keywords: [weighted histogram, reciprocal mixture, repeated keys]

The same mixing coefficient applies to a finite list with arbitrary repetitions.
-/
theorem total (s : Finset I) (u w : I → F) (a b t : F)
    (safe : ∀ i ∈ s, a ≠ u i ∧ b ≠ u i) :
    (∑ i ∈ s, ker a b t (u i) (w i)) =
      (∑ i ∈ s, w i/(b-u i))+t*((∑ i ∈ s, w i/(a-u i))-(∑ i ∈ s, w i/(b-u i))) := by
  rw [← sum_sub_distrib, mul_sum, ← sum_add_distrib]
  exact sum_congr rfl (fun i hi => split _ _ _ _ _ (safe i hi).1 (safe i hi).2)

/--
id: F2977
from: [I0437, F2392, E03052]
keywords: [projection, conditional risk, affine coefficient, soundness]

If either of the two residuals is nonzero, at most one coefficient
remains. The residuals need not be independent.
-/
theorem mixing [Fintype F] [DecidableEq F] (v w x y : F)
    (bad : v ≠ x ∨ w ≠ y) (s : Finset F)
    (eqn : ∀ t ∈ s, w+t*(v-w)=y+t*(x-y)) : bound (Q F) 1 s := by
  refine PairedProduct.mixBound w (v-w) y (x-y) ?_ s eqn
  by_cases h : w=y
  · exact Or.inr (by rw [h]; exact fun e => bad.elim (fun p => p (sub_left_inj.mp e)) (fun p => p h))
  exact Or.inl h

/--
id: F2978
from: [I0437, F0534, F1811, F2976, F2977]
keywords: [mixed poles, two independent shifts, support discrepancy, conditional soundness]

For a fixed false weighted histogram, a single mixed sum passes with
probability at most 1/q plus the original squared comparison bound.
Zero denominators are rejected. Later reductions are separate.
-/
theorem risk [Fintype F] [DecidableEq F] (s : Finset I) (u w : I → F)
    (D : Finset F) (c : F → F)
    (bad : ∃ x ∈ poles s u D, bins s u w x - pad D c x ≠ 0)
    (A : Finset ((F × F) × F))
    (safe : ∀ z ∈ A, z.1.1 ∉ poles s u D ∧ z.1.2 ∉ poles s u D)
    (ok : ∀ z ∈ A, (∑ i ∈ s, ker z.1.1 z.1.2 z.2 (u i) (w i)) =
      ∑ j ∈ D, ker z.1.1 z.1.2 z.2 j (c j)) :
    bound (Q F*Q F) ((s.card+D.card-1)*(s.card+D.card-1)+Q F) A := by
  classical
  let B := univ.filter (fun z : F × F => passes s u w D c z.1 ∧ passes s u w D c z.2)
  refine Suffix.join _ B _ _ _ (ColumnLookup.both s u w D c bad B
    (fun _ hz => (mem_filter.mp hz).2)) ?_
  rintro ⟨a,b⟩ h
  by_cases hz : (sectionAt A (a,b)).Nonempty
  · obtain ⟨r,hr⟩ := hz
    obtain ⟨ha,hb⟩ := safe ((a,b),r) (mem_filter.mp hr).2
    have away (x : F) (hx : x ∈ poles s u D) : a ≠ x ∧ b ≠ x :=
      ⟨fun e => ha (e.symm ▸ hx), fun e => hb (e.symm ▸ hx)⟩
    have miss : (∑ i ∈ s, w i/(a-u i)) ≠ (∑ j ∈ D, c j/(a-j)) ∨
                (∑ i ∈ s, w i/(b-u i)) ≠ (∑ j ∈ D, c j/(b-j)) := by
      by_contra! no
      exact h (mem_filter.mpr ⟨mem_univ _,⟨ha,no.1⟩,⟨hb,no.2⟩⟩)
    have cap : bound (Q F) 1 (sectionAt A (a,b)) := by
      refine mixing _ _ _ _ miss _ ?_
      intro t ht
      have eq := ok ((a,b),t) (mem_filter.mp ht).2
      have left := total s u w a b t (fun i hi => away _ (mem_union_left _ (mem_image_of_mem u hi)))
      have right := total D id c a b t (fun i hi => away _ (mem_union_right _ hi))
      exact left.symm.trans (eq.trans right)
    unfold bound at *
    rw [one_mul] at cap
    rw [← mul_assoc, mul_comm (Q F) (Fintype.card F)]
    exact Nat.mul_le_mul_right _ cap
  rw [not_nonempty_iff_eq_empty.mp hz]
  simp [bound]

/--
id: F2979
from: [I0437, I0342, E03051]
keywords: [rank one, two poles, quadratic denominator, fraction leaf]

The fresh numerator and denominator projection is one product and
a public constant, including on vacant leaves of weight and address zero.
-/
theorem gate (a b c g w r : F) :
    (c-g)*w+r*((a-g)*(b-g)) = (c-g)*(w+r*(a+b-c-g))+r*(a-c)*(b-c) := by ring

/--
id: F2980
from: [I0437, F2979]
keywords: [quadratic sumcheck, multilinear interpolation, weighted product]

An equality vector sums to one. The public correction can be removed
once from the entering claim and once from each known child endpoint.
-/
theorem weighted (s : Finset I) (h g w : I → F) (a b c r : F)
    (unit : ∑ i ∈ s, h i = 1) :
    (∑ i ∈ s, h i * ((c-g i)*w i+r*((a-g i)*(b-g i)))) - r*(a-c)*(b-c) =
      ∑ i ∈ s, h i * ((c-g i)*(w i+r*(a+b-c-g i))) := by
  simp_rw [gate a b c _ _ r]
  simp_rw [mul_add (h _) _ (r*(a-c)*(b-c))]
  rw [sum_add_distrib,← sum_mul,unit,one_mul,add_sub_cancel_right]

/--
id: F2981
from: [I0437, F2979]
keywords: [terminal read, affine recovery, shift coefficient, fraction tree]

Recover both raw multilinear reads without a division.
-/
theorem recover (s : Finset I) (h g w : I → F) (a b c r : F)
    (unit : ∑ i ∈ s, h i = 1) :
    let L := ∑ i ∈ s, h i*(c-g i)
    let R := ∑ i ∈ s, h i*(w i+r*(a+b-c-g i))
    c-L = (∑ i ∈ s, h i*g i) ∧ R-r*(a+b-c-(c-L))=(∑ i ∈ s, h i*w i) := by
  have left : c-(∑ i ∈ s, h i*(c-g i))=(∑ i ∈ s, h i*g i) := by
    simp only [mul_sub, sum_sub_distrib, ← sum_mul, unit,one_mul]
    ring
  refine ⟨left,?_⟩
  dsimp only
  rw [left]
  simp_rw [mul_add, mul_left_comm (h _) r]
  rw [sum_add_distrib,← mul_sum]
  simp only [mul_sub, sum_sub_distrib, ← sum_mul, unit,one_mul]
  ring

/--
id: F2982
from: [I0437, I0289, F2011, E03052]
keywords: [two shift cost, product reduction, field multiplication, binary tree]

Under the materialized direct-level ledger, the single-tree option
loses m+6 products before the constant-size corrections at n=4m.
-/
theorem ledger (m : ℕ) (ok : 1 ≤ m) :
    let n := 4*m
    let control := 6*(n-1)+(19*m-9)
    let mixed := 3*(n-1)+2*n+n+4*(n/2)+6*(n/2-1)
    mixed=control+m+6 := by
  dsimp only
  omega

end
end Akita.MixedPoles
