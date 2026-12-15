import Akita.AxisBounds

/-! I0330. A finite alternative over the rationals. No optimization
oracle or real separation hypothesis enters the certificate. -/
namespace Akita.RationalAlternative
open Finset
noncomputable section
variable {I J V : Type} [Fintype I] [Fintype J]

def clean (s : Finset V) (A : I → V → ℚ) (b : I → ℚ) :=
  ∀ w : I → ℚ, (∀ i, 0 ≤ w i) →
    (∀ v ∈ s, ∑ i, w i*A i v = 0) → 0 ≤ ∑ i, w i*b i

/--
id: F2327
from: [I0330, E02554]
keywords: [Fourier Motzkin, rational interval, lower bound, upper bound]

Every lower limit lying below every upper limit suffices, including
the cases with one or both lists empty. Zero coefficients stay explicit.
-/
theorem interval (a t : I → ℚ) (flat : ∀ i, a i=0 → 0 ≤ t i)
    (cross : ∀ i j, a i<0 → 0<a j → 0 ≤ a j*t i + (-a i)*t j) :
    ∃ x : ℚ, ∀ i, x*a i ≤ t i := by
  have order : ∀ i j, a i<0 → 0<a j → t i/a i ≤ t j/a j := by
    intro i j hi hj
    rw [div_le_iff_of_neg hi,div_mul_eq_mul_div,div_le_iff₀ hj]
    linarith [cross i j hi hj]
  let l : Finset I := {i | a i < 0}
  let u : Finset I := {i | 0 < a i}
  by_cases hl : l.Nonempty
  · obtain ⟨i,hi,best⟩ := exists_max_image l (fun i => t i/a i) hl
    refine ⟨t i/a i,fun j => ?_⟩
    rcases lt_trichotomy (a j) 0 with neg | z | pos
    · exact (div_le_iff_of_neg neg).mp (best j (by simp [l,neg]))
    · simpa [z] using flat j z
    · exact (le_div_iff₀ pos).mp (order i j (mem_filter.mp hi).2 pos)
  have nn : ∀ i, 0 ≤ a i := fun i => le_of_not_gt fun lt =>
    hl ⟨i,by simp [l,lt]⟩
  by_cases hu : u.Nonempty
  · obtain ⟨i,_,best⟩ := exists_min_image u (fun i => t i/a i) hu
    refine ⟨t i/a i,fun j => ?_⟩
    rcases (nn j).eq_or_lt with z | pos
    · simpa [← z] using flat j z.symm
    · exact (le_div_iff₀ pos).mp (best j (by simp [u,pos]))
  refine ⟨0,fun i => ?_⟩
  have z := le_antisymm (le_of_not_gt (fun gt => hu ⟨i,by simp [u,gt]⟩)) (nn i)
  simpa using flat i z

def mix (m : J → I → ℚ) (v : I → ℚ) (j : J) := ∑ i, m j i*v i

/--
id: F2328
from: [I0330, E02554]
keywords: [rational Farkas, elimination, nonnegative combination, cancellation]

A nonnegative row combination that eliminates a variable transfers
the absence of contradictions to the smaller system.
-/
theorem project (s : Finset V) (v : V) [DecidableEq V] (A : I → V → ℚ)
    (b : I → ℚ) (ok : clean (insert v s) A b)
    (m : J → I → ℚ) (positive : ∀ j i, 0 ≤ m j i)
    (cancel : ∀ j, mix m (fun i => A i v) j = 0) :
    clean s (fun j u => mix m (fun i => A i u) j) (mix m b) := by
  intro w hw vanish
  let w' := fun i => ∑ j, w j*m j i
  have transport : ∀ z : I → ℚ, ∑ j, w j*mix m z j = ∑ i, w' i*z i := by
    intro z
    simp only [mix,w',mul_sum,sum_mul,mul_assoc]
    exact sum_comm
  rw [transport]
  refine ok w' (fun i => sum_nonneg fun j _ => mul_nonneg (hw j) (positive j i)) ?_
  intro u hu
  rw [← transport (fun i => A i u)]
  rcases mem_insert.mp hu with h | h
  · subst u
    simp [cancel]
  · exact vanish u h

variable [DecidableEq I]
def basis (i j : I) : ℚ := if i=j then 1 else 0
def combine (a : I → ℚ) : I ⊕ (I × I) → I → ℚ
  | .inl i, k => if a i=0 then basis i k else 0
  | .inr (i,j), k => if a i<0 ∧ 0<a j then
      a j*basis i k + (-a i)*basis j k else 0

omit [Fintype I] in
private theorem positive (a : I → ℚ) (r : I ⊕ (I × I)) (k : I) :
    0 ≤ combine a r k := by
  have nn : ∀ i : I, 0 ≤ basis i k := by intro i; unfold basis; split <;> norm_num
  rcases r with i | ⟨i,j⟩
  · simp only [combine]
    split
    · exact nn _
    · exact le_rfl
  · simp only [combine]
    split
    · rename_i h
      exact add_nonneg (mul_nonneg h.2.le (nn _)) (mul_nonneg (neg_nonneg.mpr h.1.le) (nn _))
    · exact le_rfl

private theorem single (a t : I → ℚ) (i : I) (hi : a i=0) :
    mix (combine a) t (.inl i) = t i := by
  simp [mix,combine,hi,basis]

private theorem pair (a t : I → ℚ) (i j : I) (hi : a i<0) (hj : 0<a j) :
    mix (combine a) t (.inr (i,j)) = a j*t i+(-a i)*t j := by
  simp [mix,combine,hi,hj,basis,add_mul,sum_add_distrib]

private theorem drop (a : I → ℚ) (r : I ⊕ (I × I)) :
    mix (combine a) a r = 0 := by
  rcases r with i | ⟨i,j⟩
  · by_cases hi : a i=0
    · exact (single a a i hi).trans hi
    · simp [mix,combine,hi]
  · by_cases h : a i<0 ∧ 0<a j
    · rw [pair a a i j h.1 h.2]; ring
    · simp [mix,combine,h]

/--
id: F2329
from: [I0330, F2327, F2328, E02554]
keywords: [rational Farkas, finite constraints, linear feasibility, Fourier Motzkin]

If no nonnegative combination cancels the selected coordinates
while leaving a negative right side, a rational assignment exists.
-/
theorem feasible (s : Finset V) :
    ∀ {K : Type} [Fintype K] (A : K → V → ℚ) (b : K → ℚ),
      clean s A b → ∃ f : V → ℚ, ∀ i, ∑ u ∈ s, f u*A i u ≤ b i := by
  classical
  induction s using Finset.induction_on with
  | empty =>
    intro K _ A b ok
    refine ⟨fun _ => 0, fun i => ?_⟩
    have h := ok (basis i) (by intro j; unfold basis; split <;> norm_num) (by simp)
    simpa [basis] using h
  | @insert v s hv ih =>
    intro K _ A b ok
    let a := fun i => A i v
    let m := combine a
    obtain ⟨f,hf⟩ := ih _ _ (project s v A b ok m (positive a) (drop a))
    let t := fun i => b i-∑ u ∈ s, f u*A i u
    have step : ∀ r, 0 ≤ mix m t r := by
      intro r
      have eq : mix m t r = mix m b r - ∑ u ∈ s, f u*mix m (fun i => A i u) r := by
        simp only [mix,t,mul_sub,sum_sub_distrib,mul_sum]
        congr 1
        rw [sum_comm]
        exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
      rw [eq]
      exact sub_nonneg.mpr (hf r)
    obtain ⟨x,hx⟩ := interval a t
      (fun i hi => (single a t i hi) ▸ step (.inl i))
      (fun i j hi hj => (pair a t i j hi hj) ▸ step (.inr (i,j)))
    refine ⟨fun u => if u=v then x else f u,fun i => ?_⟩
    simp only [sum_insert hv, if_true]
    have eq : (∑ u ∈ s, (if u=v then x else f u)*A i u) = ∑ u ∈ s, f u*A i u :=
      sum_congr rfl fun u hu => by rw [if_neg (ne_of_mem_of_not_mem hu hv)]
    rw [eq]
    exact (le_sub_iff_add_le.mp (hx i))

omit [DecidableEq I] in
/--
id: F2330
from: [I0330, F2329, E02554]
keywords: [rational inequalities, alternative, infeasibility certificate]

A rational system is feasible exactly when it has no such obstruction.
-/
theorem alternative (s : Finset V) (A : I → V → ℚ) (b : I → ℚ) :
    (∃ f : V → ℚ, ∀ i, ∑ u ∈ s, f u*A i u ≤ b i) ↔ clean s A b := by
  refine ⟨?_,feasible s A b⟩
  rintro ⟨f,hf⟩ w hw cancel
  have h := sum_le_sum (s:=univ) (fun i _ => mul_le_mul_of_nonneg_left (hf i) (hw i))
  apply le_trans _ h
  simp only [mul_sum]
  rw [sum_comm]
  apply sum_nonneg
  intro u hu
  simp_rw [mul_left_comm (w _) (f u), ← mul_sum, cancel u hu, mul_zero]
  exact le_rfl

end
end Akita.RationalAlternative
