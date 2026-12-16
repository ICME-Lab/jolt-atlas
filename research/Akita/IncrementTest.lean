import Akita.LevelValue

/-! I0536. Increment columns, leading support guards and arbitrary
linear coefficient checks on a projected product. -/
namespace Akita.IncrementTest
open Finset Polynomial LateResidues ColumnLookup
noncomputable section
variable {F I : Type*} [Field F] {L : ℕ}

def delta (r : F) (e : F[X]) (L : ℕ) :=
  (1-X*C r)*e+X^(L+1)*C (r*e.coeff L)

def recover (r : F) (p : F[X]) : ℕ → F
  | 0 => p.coeff 0
  | n+1 => p.coeff (n+1)+r*recover r p n

/--
id: F3598
from: [I0536, E03754]
keywords: [radix increment, cumulative table, degree bound, truncation]

Cancel the terminal spill exactly at degree L+1.
-/
theorem degree (r : F) (e : F[X]) (he : e.natDegree ≤ L) :
    (delta r e L).natDegree ≤ L := by
  apply natDegree_le_iff_coeff_eq_zero.mpr
  rintro (_|n) hn
  · omega
  rw [delta,sub_mul,one_mul,mul_assoc X,coeff_add,coeff_sub,coeff_X_mul,coeff_C_mul,
    coeff_eq_zero_of_natDegree_lt (he.trans_lt hn),coeff_X_pow_mul',if_pos (by omega)]
  by_cases h : n=L
  · subst n
    simp
  · rw [coeff_eq_zero_of_natDegree_lt (he.trans_lt (by omega : L<n)),
      coeff_C,if_neg (by omega)]
    ring

/--
id: F3599
from: [I0536, F3574, F3598, E03754]
keywords: [radix moment, truncated product, coefficient extraction, integer inference]

Recover the desired coefficient from any product written in increments
and any extra polynomial above the kept prefix.
-/
theorem recoverLow (r : F) (p q : F[X]) (n : ℕ) (hn : n ≤ L) :
    recover r ((1-X*C r)*p+X^(L+1)*q) n = p.coeff n := by
  induction n with
  | zero =>
    simp [recover,sub_mul,mul_assoc]
  | succ n ih =>
    rw [recover,ih (by omega),sub_mul,one_mul,mul_assoc X,coeff_add,coeff_sub,
      coeff_X_mul,coeff_C_mul,coeff_X_pow_mul',if_neg (by omega),add_zero]
    ring

/--
id: F3600
from: [I0536, I0533, F3582, F3599, E03754, E03755]
keywords: [virtual gate, increment labels, top guard, coefficient extraction]

The full Gate direction may use a leading guard with no overlap
with the weighted low coefficients.
-/
theorem gate (r : F) (w e : F[X]) (L : ℕ) :
    recover r ((w+X^(2*L+1))*delta r e L) L = (w*e).coeff L := by
  have h : (w+X^(2*L+1))*delta r e L =
      (1-X*C r)*(w*e)+X^(L+1)*(w*C (r*e.coeff L)+X^L*delta r e L) := by
    rw [show 2*L+1=L+1+L by omega,pow_add]
    unfold delta
    ring
  rw [h,recoverLow _ _ _ _ le_rfl]

def lhs (w : F[X]) (u v : F) (L : ℕ) :=
  w+C u+X^(2*L+1)*C v+X^(2*L+2)
def rhs (e : F[X]) (r f : F) (L : ℕ) :=
  delta r e L+X^(L+2)*C f

/--
id: F3601
from: [I0536, I0534, F3591, F3599, E03754, E03756]
keywords: [attention, low moment, fine mass, increment test]

The low moment returns the projected value and the fine mass direction.
-/
theorem attentionLow (r u v f : F) (w e : F[X]) (L : ℕ) :
    recover r (lhs w u v L*rhs e r f L) L = (w*e).coeff L+u*e.coeff L := by
  let t := X^L*C v+X^(L+1)
  have a : lhs w u v L = w+C u+X^(L+1)*t := by
    unfold lhs t
    rw [show 2*L+1=L+1+L by omega,show 2*L+2=L+1+(L+1) by omega,
      pow_add,pow_add]
    ring
  have b : rhs e r f L = (1-X*C r)*e+X^(L+1)*(C (r*e.coeff L)+X*C f) := by
    unfold rhs delta
    rw [pow_succ X (L+1)]
    ring
  have h : lhs w u v L*rhs e r f L = (1-X*C r)*((w+C u)*e)+
      X^(L+1)*((w+C u)*(C (r*e.coeff L)+X*C f)+t*rhs e r f L) := by
    rw [a,b]
    ring
  rw [h,recoverLow _ _ _ _ le_rfl,add_mul,coeff_add,coeff_C_mul]

/--
id: F3602
from: [I0536, F3590, F3591, F3598, F3601, E03756]
keywords: [attention, guard, predecessor, high coefficient, degree bound]

The remaining high coefficient returns the predecessor contribution.
The left leading coefficient is the fixed support guard.
-/
theorem attentionHigh (r u v f : F) (w e : F[X]) (hw : w.natDegree ≤ 2*L)
    (he : e.natDegree ≤ L) :
    (lhs w u v L).natDegree ≤ 2*L+2 ∧ (lhs w u v L).coeff (2*L+2) = 1 ∧
    (rhs e r f L).natDegree ≤ L+2 ∧
    (lhs w u v L*rhs e r f L).coeff (3*L+3) = v*f := by
  have lo : (w+C u).natDegree ≤ 2*L := natDegree_add_le_of_degree_le hw (by simp)
  have mi : (w+C u+X^(2*L+1)*C v).natDegree ≤ 2*L+1 :=
    natDegree_add_le_of_degree_le (Nat.le_succ_of_le lo)
      (by rw [mul_comm]; exact natDegree_C_mul_X_pow_le _ _)
  have al : (lhs w u v L).natDegree ≤ 2*L+2 :=
    natDegree_add_le_of_degree_le (Nat.le_succ_of_le mi) (by simp)
  have ar : (rhs e r f L).natDegree ≤ L+2 :=
    natDegree_add_le_of_degree_le ((degree r e he).trans (by omega))
      (by rw [mul_comm]; exact natDegree_C_mul_X_pow_le _ _)
  refine ⟨al,?_,ar,?_⟩
  · rw [lhs,coeff_add,coeff_eq_zero_of_natDegree_lt (Nat.lt_succ_of_le mi),coeff_X_pow,if_pos rfl,
      zero_add]
  · have d := natDegree_mul_le_of_le al (degree r e he)
    rw [rhs,mul_add,coeff_add,coeff_eq_zero_of_natDegree_lt
      (d.trans_lt (by omega : 2*L+2+L < 3*L+3)),zero_add,
      ← mul_assoc,coeff_mul_C,coeff_mul_X_pow',if_pos (by omega),
      show 3*L+3-(L+2)=2*L+1 by omega,lhs,coeff_add,coeff_X_pow,if_neg (by omega),add_zero,
      coeff_add,coeff_eq_zero_of_natDegree_lt (Nat.lt_succ_of_le lo),
      coeff_mul_C,coeff_X_pow,if_pos rfl]
    ring

variable [DecidableEq F]

def atPoint (w : I → F[X]) (z : F) (i : I) := (w i).eval z
def full (s : Finset I) (u : I → F) (w : I → F[X]) (f : F → F[X]) :=
  ∑ i ∈ s, w i*f (u i)

/--
id: F3603
from: [I0536, I0272, F0666, F1808, E03755]
keywords: [guard coefficient, arbitrary degree, repeated key, multiplicity, support check]

Any common unit coefficient protects a missing key, regardless of
its position among the occurrence coefficients.
-/
theorem guard {p : ℕ} [CharP F p] (s : Finset I) (u : I → F) (w : I → F[X])
    (d k : ℕ) (hw : ∀ i, (w i).natDegree ≤ d)
    (hk : ∀ i, (w i).coeff k = 1) (small : s.card < p)
    (i : I) (hi : i ∈ s) (a : Finset F)
    (cancel : ∀ r ∈ a, bins s u (atPoint w r) (u i) = 0) : a.card ≤ d := by
  let t := fiber s u (u i)
  let g := ∑ j ∈ t, w j
  have size : g.natDegree ≤ d := natDegree_sum_le_of_forall_le _ _ fun j _ => hw j
  have ne : (t.card : F) ≠ 0 := Poles.missing (p:=p) _
    ⟨card_pos.mpr ⟨i,mem_filter.mpr ⟨hi,rfl⟩⟩,lt_of_le_of_lt (card_filter_le _ _) small⟩
  have constant : g.coeff k = (t.card : F) := by
    simp only [g,finset_sum_coeff,hk,sum_const,nsmul_eq_mul,mul_one]
  by_contra! h
  have eq : g = 0 := by
    apply eq_of_natDegree_lt_card_of_eval_eq' g 0 a _ (by simp; omega)
    intro r hr
    rw [eval_zero]
    simpa only [g,eval_finset_sum,t] using
      (show (∑ j ∈ t, (w j).eval r) = 0 from cancel r hr)
  exact ne (constant.symm.trans (by rw [eq,coeff_zero]))

/--
id: F3604
from: [I0536, F0534, F0949, F1806, F1809, F1811, F1812, F3603, E03755, E03756]
keywords: [increment column, polynomial guard, adaptive histogram, two poles, soundness]

A fixed false polynomial or a missing key incurs one degree loss,
then the original two independent pole losses. The same late vector
is used at both poles. The product may be checked by any functional
that forces a false polynomial when the target is false.
-/
theorem risk [Fintype F] {p : ℕ} [CharP F p] (s : Finset I) (u : I → F)
    (w : I → F[X]) (f : F → F[X]) (d e k : ℕ)
    (hw : ∀ i, (w i).natDegree ≤ d) (hf : ∀ x, (f x).natDegree ≤ e)
    (hk : ∀ i, (w i).coeff k = 1)
    (D : Finset F) (small : s.card < p) (m : F[X]) (size : m.natDegree ≤ d+e)
    (bad : (∃ i ∈ s, u i ∉ D) ∨ m ≠ full s u w f)
    (c : F → F → F) (a : Finset (F × F × F))
    (table : ∀ y ∈ a, m.eval y.1 = ∑ x ∈ D, c y.1 x * (f x).eval y.1)
    (ok : ∀ y ∈ a, passes s u (atPoint w y.1) D (c y.1) y.2.1 ∧
      passes s u (atPoint w y.1) D (c y.1) y.2.2) :
    Suffix.bound (Suffix.Q F*Suffix.Q F)
      ((d+e) * Suffix.Q F + (s.card+D.card-1)*(s.card+D.card-1)) a := by
  classical
  have first (t : Finset F) (cap : t.card ≤ d+e) :
      Suffix.bound (Suffix.Q F*Suffix.Q F) ((d+e)*Suffix.Q F) t := by
    unfold Suffix.bound
    rw [← mul_assoc]
    exact Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ cap)
  have later (r : F) (wrong : ∃ x ∈ poles s u D,
      bins s u (atPoint w r) x - pad D (c r) x ≠ 0) :=
    both s u (atPoint w r) D (c r) wrong (Suffix.sectionAt a r)
      (fun z hz => ok (r,z) (mem_filter.mp hz).2)
  by_cases valid : ∀ i ∈ s, u i ∈ D
  · let t := univ.filter fun r => m.eval r = (full s u w f).eval r
    have deg : (full s u w f).natDegree ≤ d+e :=
      natDegree_sum_le_of_forall_le _ _ fun i _ => natDegree_mul_le_of_le (hw i) (hf _)
    have h : t.card ≤ d+e := by
      by_contra! h
      refine (bad.resolve_left (fun ⟨i,hi,ne⟩ => ne (valid i hi))) ?_
      exact eq_of_natDegree_lt_card_of_eval_eq' _ _ t (fun _ hr => (mem_filter.mp hr).2)
        (lt_of_le_of_lt (max_le size deg) h)
    refine Suffix.join _ t _ _ _ (first t h) ?_
    intro r hr
    by_cases z : (Suffix.sectionAt a r).Nonempty
    · obtain ⟨y,hy⟩ := z
      apply later
      by_contra! heq
      have hc : ∀ x ∈ D, bins s u (atPoint w r) x = c r x := fun x hx =>
        by simpa only [pad,if_pos hx] using sub_eq_zero.mp (heq x (mem_union_right _ hx))
      apply hr
      refine mem_filter.mpr ⟨mem_univ _,?_⟩
      rw [table (r,y) (mem_filter.mp hy).2,full,eval_finset_sum]
      simp only [eval_mul]
      exact (sum_congr rfl (fun x hx => congrArg (·*(f x).eval r) (hc x hx).symm)).trans
        (regroup s u (atPoint w r) D valid (fun x => (f x).eval r)).symm
    · rw [not_nonempty_iff_eq_empty] at z
      simp [Suffix.bound,z]
  push Not at valid
  obtain ⟨i,hi,miss⟩ := valid
  let t := univ.filter fun r => bins s u (atPoint w r) (u i) = 0
  have h := guard s u w d k hw hk small i hi t (fun _ ht => (mem_filter.mp ht).2)
  refine Suffix.join _ t _ _ _ (first t (h.trans (Nat.le_add_right d e))) ?_
  intro r hr
  apply later
  exact ⟨u i,mem_union_left _ (mem_image_of_mem u hi),by
    rw [pad,if_neg miss,sub_zero]
    exact fun e => hr (mem_filter.mpr ⟨mem_univ _,e⟩)⟩

end
end Akita.IncrementTest
