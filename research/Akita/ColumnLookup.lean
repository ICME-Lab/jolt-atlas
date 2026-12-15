import Akita.DirectBins
import Akita.TwoPoints
import Akita.QwenTranslations

/-! I0272. One challenge before the late weighted commitment.
The applications supply fixed source keys, coefficients, columns and target. -/
namespace Akita.ColumnLookup
open Finset Polynomial LateResidues
noncomputable section
variable {I F : Type*} [Field F] {d : ℕ}

def left (w : Fin d → F) : F[X] :=
  1 + ∑ j, monomial (j.val+1) (w j)
def right (f : Fin d → F) : F[X] :=
  ∑ j, monomial (d-1-j.val) (f j)
def message (s : Finset I) (u : I → F) (w : I → Fin d → F) (f : F → Fin d → F) :=
  ∑ i ∈ s, left (w i)*right (f (u i))

/--
id: F1802
from: [I0272, E02215]
keywords: [weighted lookup, coefficient extraction, column projection]

The extra unit in the left polynomial cannot contribute to the tracked
coefficient. Equal column indices are the only contributing pairs. -/
theorem diagonal (w f : Fin d → F) :
    (left w * right f).coeff d = ∑ j, w j * f j := by
  unfold left right
  rw [add_mul,one_mul,coeff_add]
  have van : (∑ j : Fin d, monomial (d-1-j.val) (f j)).coeff d = 0 := by
    rw [finset_sum_coeff]
    exact sum_eq_zero fun j _ => coeff_monomial_of_ne _ (by omega)
  rw [van,zero_add,sum_mul,finset_sum_coeff]
  refine sum_congr rfl fun j _ => ?_
  rw [mul_sum,finset_sum_coeff,sum_eq_single_of_mem j (mem_univ _)]
  · rw [monomial_mul_monomial,show j.val+1+(d-1-j.val)=d by omega, coeff_monomial_same]
  · intro t _ ne
    rw [monomial_mul_monomial]
    apply coeff_monomial_of_ne
    omega

/--
id: F1803
from: [I0272, F1802]
keywords: [column sum, tracked target, repeated address]

The same coefficient recovers all weighted applications on the shared table. -/
theorem target (s : Finset I) (u : I → F) (w : I → Fin d → F) (f : F → Fin d → F) :
    (message s u w f).coeff d = ∑ i ∈ s, ∑ j, w i j * f (u i) j := by
  simp only [message,finset_sum_coeff,diagonal]

/--
id: F1804
from: [I0272, E02215]
keywords: [weight polynomial, missing key, constant coefficient]

The constant term is always one, even with zero or canceling weights. -/
theorem unit (w : Fin d → F) : (left w).eval 0 = 1 ∧ (left w).natDegree ≤ d := by
  constructor
  · rw [← coeff_zero_eq_eval_zero]
    simp [left,finset_sum_coeff]
  · unfold left
    refine (natDegree_add_le ..).trans (max_le (by simp) ?_)
    exact natDegree_sum_le_of_forall_le _ _ fun i _ => (natDegree_monomial_le _).trans (by omega)

/--
id: F1805
from: [I0272, F1804]
keywords: [univariate column reduction, degree bound, transcript length]

The largest degree of the honest message is bounded by twice the number
of columns minus one. -/
theorem degree (s : Finset I) (u : I → F) (w : I → Fin d → F) (f : F → Fin d → F) :
    (message s u w f).natDegree ≤ 2*d-1 := by
  refine natDegree_sum_le_of_forall_le _ _ fun i _ => (natDegree_mul_le ..).trans ?_
  have t : (right (f (u i))).natDegree ≤ d-1 :=
    natDegree_sum_le_of_forall_le _ _ fun j _ => (natDegree_monomial_le _).trans (by omega)
  have := (unit (w i)).2
  omega

/--
id: F1806
from: [I0272, F1803, F1805]
keywords: [column reduction, conditional soundness, univariate challenge]

Any polynomial sent before the column challenge with a false target
can coincide with the honest one at only this many challenges. -/
theorem early (s : Finset I) (u : I → F) (w : I → Fin d → F) (f : F → Fin d → F)
    (m : F[X]) (size : m.natDegree ≤ 2*d-1)
    (bad : m.coeff d ≠ ∑ i ∈ s, ∑ j, w i j * f (u i) j)
    (a : Finset F) (agree : ∀ r ∈ a, m.eval r = (message s u w f).eval r) :
    a.card ≤ 2*d-1 := by
  by_contra! h
  have eq := eq_of_natDegree_lt_card_of_eval_eq' m (message s u w f) a agree
    (lt_of_le_of_lt (max_le size (degree ..)) h)
  exact bad (eq ▸ target s u w f)

variable [DecidableEq F]
def weights (w : I → Fin d → F) (r : F) (i : I) := (left (w i)).eval r
def readAt (f : F → Fin d → F) (r x : F) := (right (f x)).eval r

/--
id: F1807
from: [I0272, F0949, F0951]
keywords: [weighted bins, one late vector, completeness, Logup]

The same weighted table satisfies the evaluation and every pole identity. -/
theorem honest (s : Finset I) (u : I → F) (w : I → Fin d → F) (f : F → Fin d → F)
    (D : Finset F) (valid : ∀ i ∈ s, u i ∈ D) (r z : F) :
    let c := bins s u (weights w r)
    (message s u w f).eval r = ∑ x ∈ D, c x * readAt f r x ∧
    (∑ i ∈ s, weights w r i / (z-u i)) = ∑ x ∈ D, c x/(z-x) := by
  constructor
  · rw [message,eval_finset_sum]
    simp only [eval_mul]
    exact regroup s u (weights w r) D valid (readAt f r)
  · simpa using LateResidues.honest s u (weights w r) D valid z 0

/--
id: F1808
from: [I0272, F0666, F1804]
keywords: [missing key, multiplicity, repeated values, nonzero weight]

For one fixed nonempty fiber, the number of column draws canceling it
is at most d. The late vector has not been chosen yet. -/
theorem missed {p : ℕ} [CharP F p] (s : Finset I) (u : I → F) (w : I → Fin d → F)
    (small : s.card < p) (i : I) (hi : i ∈ s)
    (a : Finset F) (cancel : ∀ r ∈ a, bins s u (weights w r) (u i) = 0) : a.card ≤ d := by
  let t := fiber s u (u i)
  let g := ∑ j ∈ t, left (w j)
  have size : g.natDegree ≤ d := natDegree_sum_le_of_forall_le _ _ fun j _ => (unit (w j)).2
  have ne : (t.card : F) ≠ 0 := Poles.missing (p:=p) _
    ⟨card_pos.mpr ⟨i,mem_filter.mpr ⟨hi,rfl⟩⟩,lt_of_le_of_lt (card_filter_le _ _) small⟩
  have constant : g.eval 0 = (t.card : F) := by
    simp only [g,eval_finset_sum,fun j => (unit (w j)).1,sum_const,nsmul_eq_mul,mul_one]
  by_contra! h
  have eq : g = 0 := by
    apply eq_of_natDegree_lt_card_of_eval_eq' g 0 a _ (by simp; omega)
    intro r hr
    rw [eval_zero]
    simpa only [g,eval_finset_sum,t] using (show (∑ j ∈ t, (left (w j)).eval r) = 0 from cancel r hr)
  exact ne (constant.symm.trans (by rw [eq,eval_zero]))

/--
id: F1809
from: [I0272, F0949, F1807]
keywords: [adaptive vector, repeated keys, coefficient mismatch]

A surviving missing key or a false continuation with valid support
requires a nonzero residue for every proposed late vector. -/
theorem mismatch (s : Finset I) (u : I → F) (w : I → Fin d → F) (f : F → Fin d → F)
    (D : Finset F) (r : F) (c : F → F)
    (bad : (∃ i ∈ s, u i ∉ D ∧ bins s u (weights w r) (u i) ≠ 0) ∨
      ((∀ i ∈ s, u i ∈ D) ∧
        (message s u w f).eval r ≠ ∑ x ∈ D, c x * readAt f r x)) :
    ∃ x ∈ poles s u D, bins s u (weights w r) x - pad D c x ≠ 0 := by
  rcases bad with ⟨i,hi,miss,ne⟩|⟨valid,wrong⟩
  · exact ⟨u i,mem_union_left _ (mem_image_of_mem u hi),by simp [pad,miss,ne]⟩
  by_contra! h
  apply wrong
  rw [(honest s u w f D valid r 0).1]
  exact sum_congr rfl fun x hx => by
    rw [sub_eq_zero.mp (h x (mem_union_right _ hx)),pad,if_pos hx]

/--
id: F1810
from: [I0272, F0663, F0664, F0665, F0953, F0956, F1809]
keywords: [conditional soundness, rational sum, fixed late commitment, pole count]

Once the late table is bound the pole comparison has the direct
distinct-key degree loss. Zero denominators are excluded. -/
theorem late (s : Finset I) (u w : I → F) (D : Finset F) (c : F → F)
    (wrong : ∃ x ∈ poles s u D, bins s u w x - pad D c x ≠ 0)
    (a : Finset F) (ok : ∀ z ∈ a, z ∉ poles s u D)
    (pass : ∀ z ∈ a, (∑ i ∈ s, w i/(z-u i)) = ∑ j ∈ D, c j/(z-j)) :
    a.card ≤ (poles s u D).card - 1 ∧ a.card ≤ s.card+D.card-1 := by
  obtain ⟨x,hx,ne⟩ := wrong
  let v := fun t => bins s u w t - pad D c t
  let q := Poles.clear (poles s u D) v
  have nonzero : q ≠ 0 := Poles.pole _ _ x hx ne
  have cap : a.card ≤ (poles s u D).card - 1 := by
    by_contra! h
    apply nonzero
    apply eq_of_natDegree_lt_card_of_eval_eq' q 0 a _
      (lt_of_le_of_lt (max_le (Poles.degree _ _) (by simp)) h)
    intro z hz
    have zero := LateResidues.compare s u w D c (fun _ => 0) z 0 (by simpa using pass z hz)
    simp only [zero_mul,add_zero] at zero
    rw [eval_zero,show q = Poles.clear (poles s u D) v from rfl,Poles.denominator _ _ _ (ok z hz)]
    exact (congrArg (fun x => x * ∏ i ∈ poles s u D, (z-i)) zero).trans (zero_mul _)
  exact ⟨cap, cap.trans (Nat.sub_le_sub_right (cardinality ..) _)⟩

def passes (s : Finset I) (u w : I → F) (D : Finset F) (c : F → F) (z : F) : Prop :=
  z ∉ poles s u D ∧ (∑ i ∈ s, w i/(z-u i)) = ∑ j ∈ D, c j/(z-j)

/--
id: F1811
from: [I0272, F1810, F1468]
keywords: [two independent poles, distinct keys, fixed adaptive commitment]

For one fixed choice of column challenge and submitted vector, both
poles must lie in the same small exceptional set. -/
theorem both [Fintype F] (s : Finset I) (u w : I → F) (D : Finset F) (c : F → F)
    (wrong : ∃ x ∈ poles s u D, bins s u w x - pad D c x ≠ 0)
    (a : Finset (F × F)) (ok : ∀ z ∈ a, passes s u w D c z.1 ∧ passes s u w D c z.2) :
    Suffix.bound (Suffix.Q F*Suffix.Q F) ((s.card+D.card-1)*(s.card+D.card-1)) a := by
  classical
  let t := univ.filter (passes s u w D c)
  have h := (late s u w D c wrong t (fun _ hz => (mem_filter.mp hz).2.1)
    (fun _ hz => (mem_filter.mp hz).2.2)).2
  have cap : Suffix.bound (Suffix.Q F) (s.card+D.card-1) t :=
    Nat.mul_le_mul_right _ h
  apply TwoPoints.twice t cap
  exact fun y hy => ⟨mem_filter.mpr ⟨mem_univ _,(ok y hy).1⟩,
    mem_filter.mpr ⟨mem_univ _,(ok y hy).2⟩⟩

/--
id: F1812
from: [I0272, F0534, F1806, F1808, F1809, F1811]
keywords: [adaptive late lookup, acceptance bound, independent repetition, ideal experiment]

The submitted vector may depend arbitrarily on the column challenge.
The message polynomial, keys and all weights precede that challenge.
The two rational tests must use the very same vector. -/
theorem risk [Fintype F] {p : ℕ} [CharP F p]
    (s : Finset I) (u : I → F) (w : I → Fin d → F) (f : F → Fin d → F)
    (D : Finset F) (small : s.card < p) (m : F[X]) (size : m.natDegree ≤ 2*d-1)
    (bad : (∃ i ∈ s, u i ∉ D) ∨ m.coeff d ≠ ∑ i ∈ s, ∑ j, w i j * f (u i) j)
    (c : F → F → F) (a : Finset (F × F × F))
    (table : ∀ y ∈ a, m.eval y.1 = ∑ x ∈ D, c y.1 x * readAt f y.1 x)
    (ok : ∀ y ∈ a, passes s u (weights w y.1) D (c y.1) y.2.1 ∧
      passes s u (weights w y.1) D (c y.1) y.2.2) :
    Suffix.bound (Suffix.Q F*Suffix.Q F)
      (max d (2*d-1) * Suffix.Q F + (s.card+D.card-1)*(s.card+D.card-1)) a := by
  classical
  have first (t : Finset F) (cap : t.card ≤ max d (2*d-1)) :
      Suffix.bound (Suffix.Q F*Suffix.Q F) (max d (2*d-1) * Suffix.Q F) t := by
    unfold Suffix.bound
    rw [← mul_assoc]
    exact Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ cap)
  have later (r : F) (wrong : ∃ x ∈ poles s u D,
      bins s u (weights w r) x - pad D (c r) x ≠ 0) :=
    both s u (weights w r) D (c r) wrong (Suffix.sectionAt a r)
      (fun z hz => ok (r,z) (mem_filter.mp hz).2)
  by_cases valid : ∀ i ∈ s, u i ∈ D
  · let t := univ.filter fun r => m.eval r = (message s u w f).eval r
    have h := early s u w f m size
      (bad.resolve_left (fun ⟨i,hi,ne⟩ => ne (valid i hi))) t
      (fun _ hr => (mem_filter.mp hr).2)
    refine Suffix.join _ t _ _ _ (first t (h.trans (le_max_right _ _))) ?_
    intro r hr
    by_cases z : (Suffix.sectionAt a r).Nonempty
    · obtain ⟨y,hy⟩ := z
      refine later r (mismatch s u w f D r (c r) (.inr ⟨valid,?_⟩))
      intro e
      exact hr (mem_filter.mpr ⟨mem_univ _, (table (r,y) (mem_filter.mp hy).2).trans e.symm⟩)
    · rw [not_nonempty_iff_eq_empty] at z
      simp [Suffix.bound,z]
  push Not at valid
  obtain ⟨i,hi,miss⟩ := valid
  let t := univ.filter fun r => bins s u (weights w r) (u i) = 0
  have h := missed s u w small i hi t (fun _ ht => (mem_filter.mp ht).2)
  refine Suffix.join _ t _ _ _ (first t (h.trans (le_max_left _ _))) ?_
  exact fun r hr => later r (mismatch s u w f D r (c r)
    (.inl ⟨i,hi,miss,fun e => hr (mem_filter.mpr ⟨mem_univ _,e⟩)⟩))

/--
id: F1813
from: [I0272, F1812, O0114]
keywords: [local comparison, Qwen gate, two signed inputs, conditional loss]

For d=4 and a full Q10 prefix the squared pole contribution costs
less than one additional inverse-field unit. -/
theorem qwen :
    let q := ((2:ℕ)^64-59)^2
    let n := 2*28*1024*3072
    n < 2^64-59 ∧ (7:ℕ)*q+(n+65536-1)^2 ≤ 8*q := by decide

end
end Akita.ColumnLookup
