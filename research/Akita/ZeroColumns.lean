import Akita.ColumnLookup

/-! I0761. A dictionary of total zero-extended columns can certify
a weighted functional even when the witness has unknown addresses.
The conclusion does not imply membership. -/
namespace Akita.ZeroColumns
open Finset Polynomial LateResidues
noncomputable section
variable {I F : Type*} [Field F] {n : ℕ}

def first (w : Fin (n+1) → F) := ∑ i, monomial i.val (w i)
def msg (s : Finset I) (u : I → F) (w : I → Fin (n+1) → F)
    (f : F → Fin (n+1) → F) :=
  ∑ i ∈ s, first (w i) * ColumnLookup.right (f (u i))
def price (w : I → Fin (n+1) → F) (r : F) (i : I) := (first (w i)).eval r

/--
id: F5648
from: [I0761, F1802, E05375]
keywords: [zero extension, unguarded projection, paired powers, diagonal coefficient]

Without a unit guard, the tracked coefficient moves down by one.
-/
theorem center (w f : Fin (n+1) → F) :
    (first w * ColumnLookup.right f).coeff n = ∑ i, w i * f i := by
  rw [first,ColumnLookup.right,sum_mul,finset_sum_coeff]
  refine sum_congr rfl fun i _ => ?_
  rw [mul_sum,finset_sum_coeff,sum_eq_single_of_mem i (mem_univ _)]
  · rw [monomial_mul_monomial,show i.val+(n+1-1-i.val)=n by omega,coeff_monomial_same]
  · intro j _ ne
    rw [monomial_mul_monomial]
    exact coeff_monomial_of_ne _ (by omega)

variable (s : Finset I) (u : I → F) (w : I → Fin (n+1) → F) (f : F → Fin (n+1) → F)

/--
id: F5649
from: [I0761, F1803, F1805, F5648]
keywords: [degree bound, unguarded table, diagonal sum, repeated address]

For n+1 columns the honest coefficient n recovers the weighted
application and the degree is at most 2n.
-/
theorem target :
    (msg s u w f).coeff n = (∑ i ∈ s, ∑ j, w i j * f (u i) j) ∧
    (msg s u w f).natDegree ≤ 2*n := by
  constructor
  · simp only [msg,finset_sum_coeff,center]
  refine natDegree_sum_le_of_forall_le _ _ fun i _ => (natDegree_mul_le ..).trans ?_
  rw [two_mul]
  exact Nat.add_le_add
    (natDegree_sum_le_of_forall_le _ _ fun j _ => (natDegree_monomial_le _).trans (by omega))
    (natDegree_sum_le_of_forall_le _ _ fun j _ => (natDegree_monomial_le _).trans (by omega))

variable [DecidableEq F]

/--
id: F5650
from: [I0761, F0949, F1809, E05375]
keywords: [zero extension, outside dictionary, weighted residue, repeated keys]

A false read of a zero-extended column forces a wrong residue.
No bound on the number of repeats or membership is assumed.
-/
theorem discrepancy (p : I → F) (D : Finset F) (b c : F → F)
    (outside : ∀ x ∉ D, b x = 0)
    (ne : (∑ i ∈ s, p i * b (u i)) ≠ ∑ x ∈ D, c x * b x) :
    ∃ x ∈ poles s u D, bins s u p x - pad D c x ≠ 0 := by
  by_contra! H
  apply ne
  have sub : D ⊆ poles s u D := subset_union_right
  rw [regroup s u p (poles s u D) (fun i hi => mem_union_left _ (mem_image_of_mem _ hi)) b]
  refine (sum_subset sub (f := fun x => bins s u p x * b x) ?_).symm.trans ?_
  · exact fun x _ miss => by simp [outside x miss]
  exact sum_congr rfl fun x hx => by rw [sub_eq_zero.mp (H x (sub hx)),pad,if_pos hx]

/--
id: F5651
from: [I0761, F5649, F5650]
keywords: [projected dictionary, unguarded histogram, adaptive table]

The message evaluated at the column draw is the required
functional on total columns. Any different answer at this
point costs a nonzero residue even for malformed addresses.
-/
theorem mismatch (D : Finset F) (outside : ∀ x ∉ D, f x = 0) (r : F) (c : F → F)
    (ne : (msg s u w f).eval r ≠ ∑ x ∈ D, c x * ColumnLookup.readAt f r x) :
    ∃ x ∈ poles s u D, bins s u (price w r) x - pad D c x ≠ 0 := by
  refine discrepancy s u (price w r) D (ColumnLookup.readAt f r) c ?_ ?_
  · intro x hx
    simp [ColumnLookup.readAt,ColumnLookup.right,outside x hx]
  simpa only [msg,eval_finset_sum,eval_mul,price,ColumnLookup.readAt] using ne

/--
id: F5652
from: [I0761, F0534, F1806, F1811, F5649, F5651]
keywords: [adaptive table, two independent poles, zero extension, column challenge]

For a false application, allow the late histogram to depend on
the projection. The two pole tests use the identical histogram.
No condition on auxiliary-address membership appears in the conclusion.
-/
theorem risk [Fintype F] (D : Finset F) (outside : ∀ x ∉ D, f x = 0)
    (m : F[X]) (size : m.natDegree ≤ 2*n)
    (bad : m.coeff n ≠ ∑ i ∈ s, ∑ j, w i j * f (u i) j)
    (c : F → F → F) (a : Finset (F × F × F))
    (table : ∀ y ∈ a, m.eval y.1 = ∑ x ∈ D, c y.1 x * ColumnLookup.readAt f y.1 x)
    (ok : ∀ y ∈ a, ColumnLookup.passes s u (price w y.1) D (c y.1) y.2.1 ∧
      ColumnLookup.passes s u (price w y.1) D (c y.1) y.2.2) :
    Suffix.bound (Suffix.Q F*Suffix.Q F)
      (2*n * Suffix.Q F + (s.card+D.card-1)*(s.card+D.card-1)) a := by
  classical
  let t := univ.filter fun r => m.eval r = (msg s u w f).eval r
  have cap : t.card ≤ 2*n := by
    by_contra! h
    have eq := eq_of_natDegree_lt_card_of_eval_eq' m (msg s u w f) t
      (fun _ hr => (mem_filter.mp hr).2)
      (lt_of_le_of_lt (max_le size (target s u w f).2) h)
    exact bad (eq ▸ (target s u w f).1)
  refine Suffix.join _ t _ _ _ ?_ ?_
  · unfold Suffix.bound
    rw [← mul_assoc]
    exact Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ cap)
  intro r hr
  by_cases z : (Suffix.sectionAt a r).Nonempty
  · obtain ⟨y,hy⟩ := z
    refine ColumnLookup.both s u (price w r) D (c r)
      (mismatch s u w f D outside r (c r) ?_) _ (fun p hp => ok (r,p) (mem_filter.mp hp).2)
    intro eq
    exact hr (mem_filter.mpr ⟨mem_univ _,(table (r,y) (mem_filter.mp hy).2).trans eq.symm⟩)
  rw [not_nonempty_iff_eq_empty] at z
  simp [Suffix.bound,z]

end
end Akita.ZeroColumns
