import Akita.RowCheck
import Mathlib.Data.Fin.Tuple.Basic
import Mathlib.Algebra.MvPolynomial.Rename
import Mathlib.Algebra.Polynomial.Roots

/-! Uniform challenges in an interactive local check, conditional on
fixed errors and correct evaluation openings. Includes shared coordinates,
independent tags and arbitrary adaptive difference polynomials. -/

namespace Akita.Tagged
open MvPolynomial RowCheck Finset Fintype

variable {m n : ℕ} {F : Type*} [Field F]

structure Table (n : ℕ) (F : Type*) where
  arity : ℕ
  coords : Fin arity ↪ Fin n
  data : Row arity → F

def index (t : Table n F) (i : Fin m) : Fin (t.arity+1) → Fin (m+n) :=
  Fin.cases (Fin.castAdd n i) (fun j => Fin.natAdd m (t.coords j))

noncomputable def check (a : Fin m → Table n F) : MvPolynomial (Fin (m+n)) F :=
  ∑ i, rename (index (a i) i) (mixed 0 (a i).data)

/--
id: F0172
from: [I0070, I0081, F0115]
keywords: [tagged sumcheck, polynomial identity, shared coordinates]

Unpack the actual tagged read. Different terms may share coordinates.
-/
theorem formula (a : Fin m → Table n F) (x : Fin (m+n) → F) :
    eval x (check a) = ∑ i, x (Fin.castAdd n i) *
      ∑ j, (a i).data j * eqWeight (fun k => x (Fin.natAdd m ((a i).coords k))) j := by
  simp only [check,map_sum,eval_rename,evaluate,zero_add,Function.comp_apply,index,
    Fin.cases_zero,Fin.cases_succ]

/--
id: F0173
from: [I0081, F0116, F0171, F0172]
keywords: [tagged sumcheck, polynomial identity, tag isolation]

Isolate a bad relation by its tag, then pick a corner of that table.
Coordinates shared with other relations need no further restrictions.
-/
theorem separate (a : Fin m → Table n F) (i : Fin m) (j : Row (a i).arity)
    (bad : (a i).data j ≠ 0) : check a ≠ 0 := by
  classical
  let x : Fin n → F := Function.extend (a i).coords
    (fun k => if j k then 1 else 0) (fun _ => 0)
  let tags : Fin m → F := fun k => if k = i then 1 else 0
  have e (k) : x ((a i).coords k) = if j k then 1 else 0 :=
    (a i).coords.injective.extend_apply _ _ k
  intro z
  have h := formula a (Fin.append tags x)
  rw [z,map_zero, Finset.sum_eq_single i] at h
  · simp only [Fin.append_left,Fin.append_right,tags,e,corner] at h
    exact bad (by simpa using h.symm)
  · intro k _ ne
    simp [tags,ne]
  · simp

/--
id: F0174
from: [I0081, F0117, F0172]
keywords: [tagged sumcheck, polynomial identity, arity bound]

The degree depends on the largest arity, not the number of tags.
-/
theorem cap (a : Fin m → Table n F) (d : ℕ) (small : ∀ i, (a i).arity ≤ d) :
    (check a).totalDegree ≤ d+1 := by
  refine (totalDegree_finset_sum _ _).trans (Finset.sup_le fun i _ => ?_)
  exact (totalDegree_rename_le _ _).trans ((RowCheck.degree _ _).trans
    (Nat.add_le_add_right (small i) _))

/--
id: F0175
from: [I0081, F0118, F0173, F0174]
keywords: [tagged sumcheck, polynomial identity, Schwartz–Zippel]

The initial error test has a single Schwartz–Zippel budget.
-/
theorem risk [DecidableEq F] (a : Fin m → Table n F) (d : ℕ)
    (small : ∀ i, (a i).arity ≤ d) (i : Fin m) (j : Row (a i).arity)
    (bad : (a i).data j ≠ 0) (S : Finset F) :
    #{x ∈ piFinset (fun _ : Fin (m+n) => S) | eval x (check a) = 0} /
    (#S ^ (m+n) : ℚ≥0) ≤ ((d+1:ℕ) : ℚ≥0) / #S := by
  refine (schwartz_zippel_totalDegree (separate a i j bad) S).trans ?_
  exact div_le_div_of_nonneg_right (Nat.cast_le.mpr (cap a d small)) (by positivity)

section Adaptive
open Polynomial
variable [Fintype F] [DecidableEq F]

/-- All continuations may depend on the challenge just received.
The difference polynomial at a node is fixed before its own draw. -/
inductive Play (F : Type*) [Field F] (d : ℕ) : ℕ → Type _
  | done : Play F d 0
  | step {r} (p : Polynomial F) (h : p.natDegree ≤ d)
      (next : F → Play F d r) : Play F d (r+1)

variable {d : ℕ}

noncomputable def miss : {r : ℕ} → Play F d r → (Fin r → F) → ℕ
  | 0, .done, _ => 0
  | _+1, .step p _ next, x =>
    if x 0 ∈ p.roots then 1 else miss (next (x 0)) (Fin.tail x)

omit [Fintype F] [DecidableEq F] in
/--
id: F0176
from: [I0029, I0081]
keywords: [tagged sumcheck, polynomial identity, one-round error]

A wrong Boolean sum gives a nonzero difference. If the next
evaluation is right, the challenge is a root of that difference.
-/
theorem one_round (p q : Polynomial F) (h : p.eval 0 + p.eval 1 ≠ q.eval 0 + q.eval 1)
    (x : F) (he : p.eval x = q.eval x) : x ∈ (p-q).roots := by
  have ne : p-q ≠ 0 := sub_ne_zero.mpr (by intro e; exact h (by rw [e]))
  exact (Polynomial.mem_roots ne).mpr (by simp [Polynomial.IsRoot,he])

omit [Fintype F] [DecidableEq F] in
/--
id: F0177
from: [I0078, I0081, F0176]
keywords: [tagged sumcheck, polynomial identity, retiring verified terms]

Removing an already verified term cannot repair a discrepancy.
-/
theorem retire (a b c : F) : a-c = b-c ↔ a = b := sub_left_inj

/--
id: F0178
from: [I0081, F0176, F0177]
keywords: [tagged sumcheck, polynomial identity, adaptive challenges]

A degree-d sumcheck tree of length n loses at most nd/q. The
bound holds pointwise for each already-fixed initial transcript.
-/
theorem adaptive (t : Play F d n) :
    (∑ x : Fin n → F, miss t x) * Fintype.card F ≤
      n*d*Fintype.card F^n := by
  induction t with
  | done => simp [miss]
  | @step r p degree next ih =>
    let q := Fintype.card F
    let e : F × (Fin r → F) ≃ (Fin (r+1) → F) := Fin.consEquiv (fun _ => F)
    rw [← Equiv.sum_comp e, Fintype.sum_prod_type, sum_mul]
    have each (x : F) :
        (∑ y : Fin r → F, miss (Play.step p degree next) (e (x,y))) * q ≤
          (if x ∈ p.roots then q^r*q else 0) + r*d*q^r := by
      by_cases hx : x ∈ p.roots
      · simp [miss,e,Fin.consEquiv,hx,q]
      · simpa [miss,e,Fin.consEquiv,hx,q] using ih x
    refine (sum_le_sum fun x _ => each x).trans ?_
    rw [sum_add_distrib, ← sum_filter, sum_const, sum_const, card_univ,
      smul_eq_mul,smul_eq_mul]
    have bd : (univ.filter (fun x => x ∈ p.roots)).card ≤ d := by
      have ss : univ.filter (fun x => x ∈ p.roots) ⊆ p.roots.toFinset := by
        intro x hx
        exact Multiset.mem_toFinset.mpr (mem_filter.mp hx).2
      exact (card_le_card ss).trans ((Multiset.toFinset_card_le p.roots).trans
        ((Polynomial.card_roots' p).trans degree))
    refine (Nat.add_le_add_right (Nat.mul_le_mul_right _ bd) _).trans ?_
    unfold q
    exact le_of_eq (by ring)

end Adaptive

/--
id: F0179
from: [I0081, F0175, F0178]
keywords: [tagged sumcheck, polynomial identity, interactive error budget]

The local arithmetic budget for 30 tags of arity at most 21 and
21 degree-nine rounds. Includes 25 draws with the stated codec distance.
-/
theorem local_budget :
    ((21+1)+21*9 : ℚ) / (18446744073709551557^2) + 25/2^161 < 1/2^120 := by
  norm_num

end Akita.Tagged
