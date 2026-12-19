import Akita.Q4VisitLaw

/-! I0817. Pay for paths surviving a retry with some local
loss. No initial defect predicate or uniformity of paths
within a fixed candidate is required. -/
namespace Akita.Q4DirectCharge
open Q4RetryLaw Q4Reference Q4VisitLaw Q4Guarded Finset
open scoped Classical
noncomputable section
variable {Ω B W Y A : Type} [Fintype W] [Fintype Y] [Fintype A]

variable (p : Law Ω Y) (u : Split Ω B) (cand : Y → W)
  (v : A → Visit Ω B W) (dirty : Ω → Y → Prop)

def bill (x : Ω) : ℕ := ∑ i, charge (v i) x
def loss (x : Ω) := ∑ y, if dirty x y then p.ordinary x y else 0

def Covered := ∀ x y, 0<p.ordinary x y → dirty x y →
  ∃ i, (v i).seen x ∧ (v i).owner x=u.selected x ∧
    (v i).bad x (cand y) ((v i).draw.get x)

def price (x : Ω) := ∑ i, score (attempts p u cand) (v i) x ((v i).draw.get x)

/--
id: F6838
from: [I0817, F6828, F6836]
keywords: [reference law, score, selected address, path credit]

For each original certificate with an offending visit,
its candidate's agreement probability is present in the
sum for this original run.
-/
theorem available (x : Ω) :
    0≤price p u cand v x ∧
    ∀ w, (∃ i, (v i).seen x ∧ (v i).owner x=u.selected x ∧
      (v i).bad x w ((v i).draw.get x)) →
    ref (attempts p u cand (u.selected x)) w≤price p u cand v x := by
  have g (i : A) (w : W) :
      0 ≤ if (v i).bad x w ((v i).draw.get x) then
        ref (attempts p u cand ((v i).owner x)) w else 0 := by
    split
    · exact (mass _).1 _
    exact le_rfl
  have h (i : A) : 0≤score (attempts p u cand) (v i) x ((v i).draw.get x) := by
    unfold score
    split
    · exact sum_nonneg fun w _ => g i w
    exact le_rfl
  refine ⟨sum_nonneg fun i _ => h i,?_⟩
  rintro w ⟨i,a,b,c⟩
  apply le_trans _ (single_le_sum (fun j _ => h j) (mem_univ i))
  rw [score,if_pos a]
  apply le_trans _ (single_le_sum (fun j _ => g i j) (mem_univ w))
  rw [if_pos c,b]

variable (d : Covered p u cand v dirty)
include d

/--
id: F6839
from: [I0817, F6832, F6834, F6838, E05799]
keywords: [original path, surviving certificate, loss probability, matched comparison]

Fix all original oracle answers. The total ordinary mass
is at most one. No bound on the number of candidates enters.
-/
theorem atTable (x : Ω) : loss (keep p u cand) dirty x≤price p u cand v x := by
  obtain ⟨a,b⟩ := available p u cand v x
  have t (y : Y) : (if dirty x y then (keep p u cand).ordinary x y else 0)≤
      p.ordinary x y*price p u cand v x := by
    split
    · rename_i e
      rcases (p.nn x y).eq_or_lt with z|z
      · simp only [keep,← z,zero_mul,le_refl]
      exact mul_le_mul_of_nonneg_left (b _ (d x y z e)) z.le
    exact mul_nonneg (p.nn _ _) a
  apply (sum_le_sum (s:=univ) fun y _ => t y).trans
  rw [← sum_mul]
  exact mul_le_of_le_one_left a ((p.sum x).trans (p.prob x))

/--
id: F6840
from: [I0817, F6835, F6837, F6839, E05797]
keywords: [direct checkpoint estimate, adaptive questions, retained certificate, work]

After averaging over uniform original tables the entire
charge is the sum of prices of distinct original visits.
An ordinary path can be marked for analysis using its full
certificate, even if no efficient initial defect is known.
-/
theorem direct [Fintype Ω] :
    (∑ x, loss (keep p u cand) dirty x)*denom≤∑ x, (bill v x:ℝ) := by
  refine (mul_le_mul_of_nonneg_right (sum_le_sum (s:=univ) fun x _ =>
    atTable p u cand v dirty d x) (by positivity : (0:ℝ)≤denom)).trans ?_
  unfold price bill
  simp only [Nat.cast_sum]
  rw [sum_comm,mul_comm,mul_sum,sum_comm (f:=fun x i => (charge (v i) x:ℝ))]
  exact sum_le_sum fun i _ => (mul_comm _ _).le.trans (paid (attempts p u cand) (v i))

end
end Akita.Q4DirectCharge
