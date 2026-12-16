import Akita.GapPolynomial

/-! I0363. A recursive test for an ordered bilinear pairing.
Each suffix pair may have its own tie rule and its own data. -/
namespace Akita.CausalBands
open Finset Polynomial
noncomputable section
variable {F I : Type*} [Field F] {k : ℕ}

def band (A B : F) (p : Prop) [Decidable p] := if p then A else B
def shift (i j : Fin k) (b : Bool) :=
  i.val + (k-1-j.val) + (if b then 1 else 0)
def mask (k : ℕ) (A B : F) (P : F[X]) :=
  ∑ n ∈ range (2*k), band A B (k ≤ n) * P.coeff n
def step (s : Finset I) (b : I → Bool) (x y : I → Fin k → F) :=
  ∑ a ∈ s, ∑ i, ∑ j, C (x a i * y a j) * X^(shift i j (b a))
def old (A B : F) (s : Finset I) (b : I → Bool) (x y : I → Fin k → F) :=
  ∑ a ∈ s, ∑ i, ∑ j, band A B (j < i ∨ j=i ∧ b a = true) * (x a i * y a j)
def left (t : F) (x : Fin k → F) := ∑ i, x i*t^i.val
def right (t : F) (y : Fin k → F) := ∑ j, y j*t^(k-1-j.val)
def nextClaim (t : F) (s : Finset I) (b : I → Bool) (x y : I → Fin k → F) :=
  ∑ a ∈ s, (if b a then t else 1) * (left t (x a) * right t (y a))

/--
id: F2511
from: [I0363, E02660, E02661]
keywords: [causal mask, lexicographic order, carry, coefficient bands]

The suffix comparison is the carry into the ordered block test.
-/
theorem split (i j : Fin k) (b : Bool) :
    shift i j b < 2*k ∧ (k ≤ shift i j b ↔ j < i ∨ j=i ∧ b=true) := by
  unfold shift
  have hi := i.isLt
  have hj := j.isLt
  cases b <;> simp only [Fin.lt_def, Fin.ext_iff, Bool.false_eq_true, if_true, if_false,
    and_false, or_false, and_true] <;> omega

/--
id: F2512
from: [I0363, F2511]
keywords: [causal mask, polynomial degree, radix]

One round needs at most 2k coefficients before using the old claim.
-/
theorem cap (s : Finset I) (b : I → Bool) (x y : I → Fin k → F) :
    (step s b x y).natDegree ≤ 2*k-1 := by
  refine natDegree_sum_le_of_forall_le _ _ fun a _ =>
    natDegree_sum_le_of_forall_le _ _ fun i _ =>
      natDegree_sum_le_of_forall_le _ _ fun j _ => ?_
  exact (natDegree_C_mul_X_pow_le _ _).trans (by have := (split i j (b a)).1; omega)

/--
id: F2513
from: [I0363, F2511, F1802]
keywords: [causal mask, coefficient bands, linear functional, strict triangle]

The same two sums of coefficients work for every suffix predicate.
-/
theorem previous (A B : F) (s : Finset I) (b : I → Bool) (x y : I → Fin k → F) :
    mask k A B (step s b x y) = old A B s b x y := by
  unfold mask step old
  simp only [finset_sum_coeff, mul_sum]
  rw [Finset.sum_comm]
  apply sum_congr rfl
  intro a _
  rw [Finset.sum_comm]
  apply sum_congr rfl
  intro i _
  rw [Finset.sum_comm]
  apply sum_congr rfl
  intro j _
  have h := split i j (b a)
  simp only [coeff_C_mul_X_pow, mul_ite, mul_zero, sum_ite_eq', mem_range, h.1, if_true]
  simp only [band,h.2]

/--
id: F2514
from: [I0363, E02660]
keywords: [causal mask, bilinear fold, reversed powers, polynomial evaluation]

One evaluation uses just the two folded inputs with the new
suffix weights (t,1). There is no assumption on t or the old weights.
-/
theorem continuation (t : F) (s : Finset I) (b : I → Bool) (x y : I → Fin k → F) :
    (step s b x y).eval t = nextClaim t s b x y := by
  unfold step nextClaim left right
  simp only [eval_finset_sum,eval_mul,eval_C,eval_pow,eval_X,sum_mul]
  simp only [mul_sum]
  refine sum_congr rfl fun a _ => sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
  cases h : b a <;> simp [shift,pow_add] <;> ring

/--
id: F2515
from: [I0363, F2512, F2513, F2514, F2416]
keywords: [causal mask, interactive soundness, roots, fixed prefix]

If the bound message yields a wrong old claim then the next
claim can be right on at most 2k−1 distinct field challenges.
-/
theorem bad (A B : F) (s : Finset I) (b : I → Bool) (x y : I → Fin k → F)
    (P : F[X]) (deg : P.natDegree ≤ 2*k-1)
    (wrong : mask k A B P ≠ old A B s b x y) (a : Finset F)
    (pass : ∀ t ∈ a, P.eval t = nextClaim t s b x y) :
    a.card ≤ 2*k-1 := by
  classical
  have ne : P - step s b x y ≠ 0 := by
    intro h
    exact wrong ((congrArg (mask k A B) (sub_eq_zero.mp h)).trans (previous A B s b x y))
  apply le_trans (b := (P - step s b x y).roots.toFinset.card)
  · apply card_le_card
    intro t ht
    rw [Multiset.mem_toFinset,mem_roots ne]
    change (P - step s b x y).eval t = 0
    rw [eval_sub,continuation,pass t ht,sub_self]
  exact (Multiset.toFinset_card_le _).trans ((card_roots' _).trans
    (natDegree_sub_le _ _ |>.trans (max_le deg (cap s b x y))))

end
end Akita.CausalBands
