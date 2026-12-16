import Akita.ColumnLookup
import Akita.Reciprocals

/-! I0540. A cubic with a root in a larger field is used for one
comparison in the original challenge field. No lift of a prover message. -/
namespace Akita.CubicProbe
open Finset Polynomial LateResidues
open Suffix (Q bound sectionAt)
noncomputable section
variable {F L I J : Type*} [Field F] [Field L]

def den (A B C x : F) : F := x^3 + A*x^2 + B*x + C
def num (a b x : F) : F := x^2 + a*x + b
def probe (A B C a b x : F) := num a b x / den A B C x

/--
id: F3626
from: [I0540, E03798]
keywords: [fraction tree, cubic polynomial, projected numerator, polynomial division]

A single cubic gate and an affine term recover the projected leaf.
-/
theorem leaf (A B C a b x w ρ : F) :
    w*num a b x + ρ*den A B C x =
      num a b x * (w + ρ*(x+A-a)) + ρ*((B-b-a*(A-a))*x+C-b*(A-a)) := by
  unfold num den
  ring

/--
id: F3627
from: [I0540, E03799]
keywords: [field embedding, partial fractions, cubic root, reciprocal moments]

Only the three moments over the original field enter a simple
reciprocal in the larger field. The root must lie outside the keys.
-/
theorem reciprocal (φ : F →+* L) (A B C x w : F) (z : L)
    (root : den (φ A) (φ B) (φ C) z = 0) (away : z ≠ φ x) (safe : den A B C x ≠ 0) :
    φ w / (z-φ x) = -(z^2+φ A*z+φ B)*φ (w/den A B C x)
      - (z+φ A)*φ (w*x/den A B C x) - φ (w*x^2/den A B C x) := by
  have h : φ (den A B C x) = -(z-φ x)*(z^2+φ A*z+φ B + (z+φ A)*φ x + (φ x)^2) := by
    unfold den at root ⊢
    simp only [map_add,map_mul,map_pow]
    linear_combination root
  have ok : φ (den A B C x) ≠ 0 := by simpa using safe
  simp only [map_div₀,map_mul,map_pow]
  field_simp [sub_ne_zero.mpr away,ok]
  rw [h]
  ring

/--
id: F3628
from: [I0540, F0663, F0664, F0665, E03799]
keywords: [finite field embedding, distinct poles, cleared numerator, field extension]

Extending the coefficient field preserves the distinct-key degree loss.
-/
theorem lifted [DecidableEq L] (φ : F →+* L) (s : Finset F) (r : F → F)
    (wrong : ∃ x ∈ s, r x ≠ 0) (a : Finset L)
    (out : ∀ z ∈ a, ∀ x ∈ s, z ≠ φ x)
    (zero : ∀ z ∈ a, (∑ x ∈ s, φ (r x)/(z-φ x)) = 0) :
    a.card ≤ s.card-1 := by
  obtain ⟨x,hx,hne⟩ := wrong
  let w : L → L := Function.extend φ (fun i => φ (r i)) 0
  have val (i : F) : w (φ i) = φ (r i) := φ.injective.extend_apply _ _ i
  let t := s.image φ
  let q := Poles.clear t w
  have nz : q ≠ 0 := Poles.pole t w (φ x) (mem_image_of_mem φ hx)
    (by rw [val]; simpa using hne)
  by_contra! h
  apply nz
  have cap : q.natDegree ≤ s.card-1 := by
    simpa [t,card_image_of_injective _ φ.injective] using Poles.degree t w
  apply eq_of_natDegree_lt_card_of_eval_eq' q 0 a _
    (lt_of_le_of_lt (max_le cap (by simp)) h)
  intro z hz
  have off : z ∉ t := by
    rintro m
    obtain ⟨i,hi,e⟩ := mem_image.mp m
    exact out z hz i hi e.symm
  rw [eval_zero,show q = Poles.clear t w from rfl,Poles.denominator _ _ _ off]
  have e : (∑ j ∈ t, w j/(z-j)) = 0 := by
    rw [show t = s.image φ from rfl,sum_image φ.injective.injOn]
    simp_rw [val]
    exact zero z hz
  rw [e,zero_mul]

def m (s : Finset F) (r : F → F) (A B C : F) (j : ℕ) : F :=
  ∑ x ∈ s, r x * x^j / den A B C x

/--
id: F3629
from: [I0540, F3627]
keywords: [moment cancellation, cubic quotient, reciprocal sum]

Vanishing of all three moments implies vanishing of the extended
rational sum, including when some original residues are zero.
-/
theorem vanish (φ : F →+* L) (s : Finset F) (r : F → F) (A B C : F) (z : L)
    (root : den (φ A) (φ B) (φ C) z = 0)
    (away : ∀ x ∈ s, z ≠ φ x) (safe : ∀ x ∈ s, den A B C x ≠ 0)
    (h₀ : m s r A B C 0 = 0) (h₁ : m s r A B C 1 = 0) (h₂ : m s r A B C 2 = 0) :
    (∑ x ∈ s, φ (r x)/(z-φ x)) = 0 := by
  calc
    _ = -(z^2+φ A*z+φ B)*φ (m s r A B C 0) -
        (z+φ A)*φ (m s r A B C 1) - φ (m s r A B C 2) := by
      simp only [m,pow_zero,pow_one,mul_one,map_sum,mul_sum,← sum_sub_distrib]
      exact sum_congr rfl fun x hx => reciprocal φ A B C x (r x) z root (away x hx) (safe x hx)
    _ = 0 := by simp [h₀,h₁,h₂]

/--
id: F3630
from: [I0540, F0945]
keywords: [random monic quadratic, moment projection, affine residual]

For three fixed moments with a nonzero component, two independent
coefficients lose at most one field unit. The leading term is fixed.
-/
theorem mix [Fintype F] (s : Finset F) (r : F → F) (A B C : F)
    (nz : ¬(m s r A B C 0 = 0 ∧ m s r A B C 1 = 0 ∧ m s r A B C 2 = 0))
    (T : Finset (Bool → F))
    (ok : ∀ u ∈ T, (∑ x ∈ s, r x * probe A B C (u true) (u false) x) = 0) :
    bound (Q F) 1 T := by
  let q := m s r A B C
  let d : Bool → F := fun i => if i then q 1 else q 0
  have eqn (u) (hu : u ∈ T) : q 2 + AffineBatch.form d u = 0 := by
    refine Eq.trans ?_ (ok u hu)
    change q 2 + ∑ i : Bool, u i * d i = _
    simp only [Fintype.sum_bool,d,if_true,Bool.false_eq_true,if_false,q,m,
      mul_sum,← sum_add_distrib,probe,num]
    exact sum_congr rfl fun x _ => by simp only [div_eq_mul_inv]; ring
  by_cases h : ∃ i, d i ≠ 0
  · obtain ⟨i,hi⟩ := h
    exact Reciprocals.affine (q 2) d i hi T eqn
  push Not at h
  have emp : T = ∅ := by
    apply eq_empty_of_forall_notMem
    intro u hu
    apply nz
    refine ⟨h false,h true,?_⟩
    have e := eqn u hu
    change q 2 + ∑ i : Bool, u i * d i = 0 at e
    simpa [h,q] using e
  simp [emp,bound]

/--
id: F3631
from: [I0540, F0534, F3628, F3629, F3630]
keywords: [cubic probe, conditional soundness, fixed discrepancy, distinct pole count]

If one root is sampled injectively out of J and each cubic is safe,
a wrong fixed residue vector survives with probability at most
(card s − 1)/card J + 1/card F. Different roots may share the same cubic.
-/
theorem risk [DecidableEq L] [Fintype J] [Fintype F] [DecidableEq J] [DecidableEq F]
    (φ : F →+* L) (s : Finset F) (r : F → F) (wrong : ∃ x ∈ s, r x ≠ 0)
    (A B C : J → F) (z : J → L) (inj : Function.Injective z)
    (root : ∀ j, den (φ (A j)) (φ (B j)) (φ (C j)) (z j) = 0)
    (away : ∀ j, ∀ x ∈ s, z j ≠ φ x) (safe : ∀ j, ∀ x ∈ s, den (A j) (B j) (C j) x ≠ 0)
    (T : Finset (J × (Bool → F)))
    (ok : ∀ u ∈ T, (∑ x ∈ s, r x *
      probe (A u.1) (B u.1) (C u.1) (u.2 true) (u.2 false) x) = 0) :
    bound (Q J*Q F) ((s.card-1)*Q F+Q J) T := by
  let bad := univ.filter fun j => (∑ x ∈ s, φ (r x)/(z j-φ x)) = 0
  have h : bad.card ≤ s.card-1 := by
    rw [← card_image_of_injective bad inj]
    refine lifted φ s r wrong (bad.image z) ?_ ?_
    · intro y hy
      obtain ⟨j,_,rfl⟩ := mem_image.mp hy
      exact away j
    intro y hy
    obtain ⟨j,hj,rfl⟩ := mem_image.mp hy
    exact (mem_filter.mp hj).2
  refine Suffix.join T bad _ _ _ ?_ ?_
  · unfold bound Q
    rw [mul_comm (Fintype.card J),← mul_assoc]
    exact Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ h)
  intro j hj
  have small : bound (Q F) 1 (sectionAt T j) := by
    refine mix s r (A j) (B j) (C j) ?_ _ ?_
    · rintro ⟨h₀,h₁,h₂⟩
      exact hj (mem_filter.mpr ⟨mem_univ _,vanish φ s r _ _ _ _ (root j) (away j) (safe j) h₀ h₁ h₂⟩)
    intro u hu
    exact ok (j,u) (mem_filter.mp hu).2
  unfold bound at *
  rw [mul_comm (Q J),← mul_assoc, mul_comm (Q J)]
  rw [one_mul] at small
  exact Nat.mul_le_mul_right _ small

/--
id: F3632
from: [I0540, F0949]
keywords: [padded histogram, lookup multiplicity, repeated keys, linear functional]

For any common test function the difference is exactly a weighted
sum over distinct keys of the table and occurrences together.
-/
theorem difference [DecidableEq F] (s : Finset I) (u w : I → F)
    (D : Finset F) (c e : F → F) :
    (∑ i ∈ s, w i * e (u i)) - (∑ j ∈ D, c j * e j) =
    ∑ x ∈ poles s u D, (bins s u w x - pad D c x) * e x := by
  have tab : (∑ j ∈ D, c j * e j) = ∑ x ∈ poles s u D, pad D c x * e x := by
    rw [← sum_subset (show D ⊆ poles s u D from subset_union_right)
      (f := fun x => pad D c x * e x) (fun x _ h => by simp [pad,h])]
    exact sum_congr rfl fun x hx => by simp [pad,hx]
  rw [regroup s u w (poles s u D) (fun i hi => mem_union_left _ (mem_image_of_mem u hi)),tab,
    ← sum_sub_distrib]
  exact sum_congr rfl fun x _ => (sub_mul _ _ _).symm

/--
id: F3633
from: [I0540, F0956, F3631, F3632]
keywords: [late histogram, support discrepancy, cubic probe, ideal comparison]

A fixed false weighted histogram, including off-table keys, has
one rational comparison with the indicated error allowance.
-/
theorem late [DecidableEq L] [Fintype J] [Fintype F] [DecidableEq J] [DecidableEq F]
    (φ : F →+* L) (s : Finset I) (u w : I → F) (D : Finset F) (c : F → F)
    (wrong : ∃ x ∈ poles s u D, bins s u w x - pad D c x ≠ 0)
    (A B C : J → F) (z : J → L) (inj : Function.Injective z)
    (root : ∀ j, den (φ (A j)) (φ (B j)) (φ (C j)) (z j) = 0)
    (away : ∀ j x, z j ≠ φ x) (safe : ∀ j x, den (A j) (B j) (C j) x ≠ 0)
    (T : Finset (J × (Bool → F)))
    (ok : ∀ t ∈ T, let e := probe (A t.1) (B t.1) (C t.1) (t.2 true) (t.2 false)
       (∑ i ∈ s, w i * e (u i)) = ∑ j ∈ D, c j * e j) :
    bound (Q J*Q F) ((s.card+D.card-1)*Q F+Q J) T := by
  have h := risk φ (poles s u D) (fun x => bins s u w x - pad D c x) wrong A B C z inj root
    (fun j x _ => away j x) (fun j x _ => safe j x) T (fun t ht => by
      rw [← difference]; exact sub_eq_zero.mpr (ok t ht))
  exact h.trans (Nat.mul_le_mul_right _ (Nat.add_le_add_right
    (Nat.mul_le_mul_right _ (Nat.sub_le_sub_right (cardinality ..) 1)) _))

/--
id: F3634
from: [I0540, F3631]
keywords: [prime field, cubic root population, rational check, conditional error]

For up to 2^40 distinct keys at the indicated sizes the excess
over one field unit is less than one part in eight million.
-/
theorem size :
    let p : ℕ := 2^64-59
    let q := p^2
    let n := p^3-p
    (2^40*q+n)*8000000 < n*8000001 := by decide

end
end Akita.CubicProbe
