import Akita.GuardBudget
import Akita.BinCheckpoint
import Akita.Reciprocals
import Akita.SelectedKeys

/-! I0215. Conditional bounds for mixed challenge spaces. The message
schedule alone does not establish the hypotheses on the two polynomials
or the asserted relation after a response. -/
namespace Akita.RoundPrices
open Finset Polynomial Suffix ShiftWork
noncomputable section
variable {F I A B : Type*} [Field F] {d q : ℕ}

/--
id: F1458
from: [I0215]
keywords: [sumcheck, missing endpoint, compression]

Compress the message at the missing endpoint.
-/
theorem restore (p : F[X]) (claim : F)
    (atOne : p.eval 1 = claim - p.eval 0) :
    p.eval 0 + p.eval 1 = claim := by rw [atOne]; ring

/--
id: F1459
from: [I0215, F1458]
keywords: [sumcheck, interpolation, conditional soundness]

A false incoming sum and genuine endpoint after a fresh scalar draw.
-/
theorem compressed (p r : F[X]) (a : F) (points : Finset F)
    (cap : p.natDegree ≤ d) (trueCap : r.natDegree ≤ d)
    (atOne : p.eval 1 = a - p.eval 0) (bad : a ≠ r.eval 0 + r.eval 1)
    (clear : ∀ x ∈ points, p.eval x = r.eval x) : points.card ≤ d := by
  by_contra! h
  have e := eq_of_natDegree_lt_card_of_eval_eq' p r points clear
    (lt_of_le_of_lt (max_le cap trueCap) h)
  exact bad (by rw [← e, restore p a atOne])

/--
id: F1460
from: [I0215, F1459]
keywords: [shared challenges, fixed witness, simultaneous repair]

The witness index may depend on the prefix but is selected before the reply.
-/
theorem allRepaired (p r : I → F[X]) (a : I → F) (points : Finset F)
    (cap : ∀ i, (p i).natDegree ≤ d) (trueCap : ∀ i, (r i).natDegree ≤ d)
    (atOne : ∀ i, (p i).eval 1 = a i - (p i).eval 0)
    (bad : ∃ i, a i ≠ (r i).eval 0 + (r i).eval 1)
    (clear : ∀ x ∈ points, ∀ i, (p i).eval x = (r i).eval x) : points.card ≤ d := by
  obtain ⟨i, hi⟩ := bad
  exact compressed _ _ _ points (cap i) (trueCap i) (atOne i) hi (fun x hx => clear x hx i)

/--
id: F1461
from: [I0215, F1381, F1459]
keywords: [shared challenges, union bound, simultaneous preservation]

Keeping both bad obligations is a stronger requirement.
-/
theorem anyRepaired [DecidableEq F] (p r : F[X]) (a : F) (s t : Finset F)
    (cap : p.natDegree ≤ d) (trueCap : r.natDegree ≤ d)
    (atOne : p.eval 1 = a - p.eval 0) (bad : a ≠ r.eval 0 + r.eval 1)
    (clear : ∀ x ∈ s, p.eval x = r.eval x) (other : t.card ≤ 1) :
    (s ∪ t).card ≤ d+1 :=
  BinCheckpoint.shared s t d (compressed _ _ _ s cap trueCap atOne bad clear) other

/--
id: F1462
from: [I0215]
keywords: [adaptive claims, fixed functions, projection]

If a false reply transfers a claim to another check, the current exceptional set involves only the true functions fixed before the draw.
-/
theorem echo [Fintype A] (claimed left right : A → B) (s errors : Finset A)
    (small : bound q d errors) (project : ∀ x, left x = right x → x ∈ errors)
    (reads : ∀ x ∈ s, claimed x = left x ∧ claimed x = right x) :
    bound q d s := by
  have h : s ⊆ errors := by
    intro x hx
    obtain ⟨h₁,h₂⟩ := reads x hx
    exact project x (h₁.symm.trans h₂)
  exact (Nat.mul_le_mul_right _ (card_le_card h)).trans small

omit [Field F] in
/--
id: F1463
from: [I0215, F0534]
keywords: [adaptive claims, conditional soundness, two-sided opening]

The second-stage bad set can depend arbitrarily on the first draw.
-/
theorem deferred [Fintype A] [DecidableEq A] [Fintype B] [DecidableEq B]
    {b : ℕ} (s : Finset (A × B)) (seen : Finset A) (left right answer : A → F)
    (projection : bound q d seen)
    (ok : ∀ x, left x = right x → x ∈ seen)
    (l : ∀ x, answer x ≠ left x → bound q b (sectionAt s x))
    (r : ∀ x, answer x ≠ right x → bound q b (sectionAt s x)) :
    bound q (d+b) s := by
  apply join s seen _ _ _ projection
  intro x hx
  by_cases h : answer x = left x
  · exact r x (fun h' => hx (ok x (h.symm.trans h')))
  exact l x h

/--
id: F1464
from: [I0215, F0945, F1463]
keywords: [affine tags, scalar transfer, joint opening]

Full independent scalar weights form a control for the structured tags.
-/
theorem independentRead [Fintype I] [DecidableEq I] [Fintype F] [DecidableEq F]
    [Fintype B] [DecidableEq B] {b : ℕ}
    (s : Finset ((I → F) × B)) (left right answer : (I → F) → F)
    (c : F) (e : I → F) (i : I) (nz : e i ≠ 0)
    (form : ∀ x, left x - right x = c + AffineBatch.form e x)
    (l : ∀ x, answer x ≠ left x → bound (Q F) b (sectionAt s x))
    (r : ∀ x, answer x ≠ right x → bound (Q F) b (sectionAt s x)) :
    bound (Q F) (1+b) s := by
  let rare := univ.filter fun x => c + AffineBatch.form e x = 0
  refine deferred s rare left right answer
    (Reciprocals.affine c e i nz rare (fun _ h => (mem_filter.mp h).2)) ?_ l r
  intro x hx
  exact mem_filter.mpr ⟨mem_univ _,by rw [← form, hx, sub_self]⟩

/--
id: F1465
from: [I0215, F1332]
keywords: [grinding, fixed denominator, conditional loss]

Exact common denominator for guards of varying widths at the same field.
-/
theorem scaled [Fintype A] (s : Finset A) (bad : bound q d s)
    (w m : ℕ) (le : w ≤ m) :
    bound (q * 2^m) (d * 2^(m-w)) (allowed s w) := by
  rw [bound, slice, Fintype.card_prod, Fintype.card_fin]
  calc
    _ = s.card * q * 2^m := by ring
    _ ≤ d * Fintype.card A * 2^m := Nat.mul_le_mul_right _ bad
    _ = d * Fintype.card A * (2^(m-w)*2^w) := by rw [← pow_add, Nat.sub_add_cancel le]
    _ = _ := by ring

-- Heterogeneous response spaces. The available alphabet, work bits and
-- remaining schedule may vary with the prefix subject to its tail bound.
inductive Audit (q : ℕ) : ℕ → Type 1
  | done : Audit q 0
  | draw {b : ℕ} (A : Type) [Fintype A] [Nonempty A] (d : ℕ) (s : Finset A)
      (small : bound q d s) (next : A → Audit q b) : Audit q (d+b)

open scoped Classical in
def exposure : {n : ℕ} → Audit q n → ℚ
  | _, .done => 0
  | _, @Audit.draw _ _ A ft _ _ s _ next =>
      letI := ft
      (∑ x : A, if x ∈ s then (q:ℚ) else exposure (next x)) / Fintype.card A

/--
id: F1466
from: [I0215]
keywords: [finite experiments, adaptive queries, heterogeneous alphabets]

The first exceptional response stops the experiment.
-/
theorem adaptive {n : ℕ} (t : Audit q n) : exposure t ≤ n := by
  classical
  induction t with
  | done => simp [exposure]
  | @draw b A ft ne d s small next ih =>
    letI := ft
    letI := ne
    rw [exposure, div_le_iff₀ (by positivity)]
    calc
      _ ≤ ∑ x : A, ((if x ∈ s then (q:ℚ) else 0) + b) := by
        refine sum_le_sum fun x _ => ?_
        by_cases h : x ∈ s
        · simp [h]
        · simpa [h] using ih x
      _ = (s.card:ℚ)*q + (Fintype.card A:ℚ)*b := by
        rw [sum_add_distrib, ← sum_filter]
        simp
      _ ≤ (d:ℚ)*Fintype.card A + (Fintype.card A:ℚ)*b := by
        unfold bound at small
        exact add_le_add_left (by exact_mod_cast small) _
      _ = _ := by push_cast; ring

/--
id: F1467
from: [I0215]
keywords: [Q10, univariate sumcheck, degree accounting]

The costs concern only the primary univariate steps.
-/
theorem census :
    10 + (18+9+6) + 16 + 19 + 19 + (7+10) + 2 + 20 + 20 = (156:ℕ) ∧
    10*2 + (18+9+6)*9 + 16*2 + 19*3 + 19*12 + 7*2 + 10*3 + 2*2 + 20*3 + 20*2 =
      (782:ℕ) ∧ 260-156 = (104:ℕ) := by decide

end
end Akita.RoundPrices
