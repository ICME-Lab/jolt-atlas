import Akita.Q4Owner

/-! I0815. Use the supports of (283) and Appendix E.2 Claim 2
of Akita. The cost is in invocations, with the work of one
invocation accounted for separately. -/
namespace Akita.Q4Invocations
open Q4Owner Finset
noncomputable section
set_option maxRecDepth 4096

variable {Ω I : Type} [Fintype Ω] {W : ℕ}

/--
id: F6801
from: [I0815, F6799, F6800]
keywords: [support charge, mean over tables, expected trials]

An outer support bounded on each table can be used in
the extraction recurrence without controlling the number
of programmed addresses of other coordinates.
-/
theorem mean (s : Ω → Finset I) (p : Ω → ℝ) (pos : ∀ i, 0≤p i)
    (total : ∑ i, p i=1) (a : ∀ i, (s i).card≤W+1) :
    (∑ i, p i*(s i).card)≤(W:ℝ)+1 := by
  have h : (∑ i, p i*(s i).card)≤∑ i, p i*((W:ℝ)+1) :=
    sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (by exact_mod_cast a i) (pos i)
  rw [← sum_mul,total,one_mul] at h
  exact h

/-- One added support term at a checkpoint and one per
binary scalar game in an indexed fold. -/
inductive Cost (W : ℕ) : List ℕ → ℝ → Prop
  | final : Cost W [] 1
  | node {n : ℕ} {l : List ℕ} {a b : ℝ} (s : Fin n → ℝ)
      (old : Cost W l a) (cap : ∀ i, s i≤(W:ℝ)+1)
      (step : b≤((n:ℝ)+1)*a+∑ i, s i) : Cost W ((n+1)::l) b

/--
id: F6802
from: [I0815, F6801, E05787]
keywords: [cost recurrence, extraction support, same index, tree size]

The shift by one support bound telescopes through all
arities without charging the maximum block width a second time.
-/
theorem solve {l : List ℕ} {c : ℝ} (h : Cost W l c) :
    c+(W+1:ℝ)≤(l.prod:ℝ)*(W+2:ℝ) := by
  induction h with
  | final => simp;linarith
  | @node n l a b s old cap step ih =>
    have u : (∑ i, s i)≤(n:ℝ)*(W+1:ℝ) := by
      simpa only [sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul] using
        sum_le_sum (s:=univ) (fun i _ => cap i)
    rw [List.prod_cons,Nat.cast_mul,Nat.cast_add,Nat.cast_one]
    linarith only [step,u,mul_le_mul_of_nonneg_left ih (show (0:ℝ)≤n+1 by positivity)]

def arities : List ℕ :=
  [2,2,2,1153,2,299,2,69,2,31,2,14,2,17,2,12,8]

/--
id: F6803
from: [I0815, F6596, F6700, F6802]
keywords: [two application checkpoints, eight fold vectors, expected invocation count]

There are two application and seven suffix checkpoints,
then eight indexed factors with one extra child each.
-/
theorem profile {c : ℝ} (h : Cost W arities c) :
    c+(W+1:ℝ)≤8626396803268608*(W+2:ℝ) := by
  have s := solve h
  rw [show arities.prod=4*Q4Folds.tree by decide,Q4Folds.shape.2.2.2.2.2.2.2] at s
  exact_mod_cast s

end
end Akita.Q4Invocations
