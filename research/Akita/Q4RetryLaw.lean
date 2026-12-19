import Akita.Q4Squeeze

/-! I0817. One retry selects a successful continuation under
the given key. A comparison also counts as a success, with
no ordinary candidate. -/
namespace Akita.Q4RetryLaw
open Finset
noncomputable section

structure Trial (W : Type) [Fintype W] where
  p : ℝ
  q : W → ℝ
  pos : ∀ w, 0≤q w
  cap : p≤1
  sum : ∑ w, q w≤p

variable {W : Type} [Fintype W] (a : Trial W)
def ref (w : W) := a.q w/a.p

/--
id: F6828
from: [I0817, E05797, E05798]
keywords: [matched retry, conditional reference law, missing comparison, zero support]

The candidate distribution at a matching success has mass
at most one, with zero assigned when the key has no support.
-/
theorem mass : (∀ w, 0≤ref a w) ∧ ∑ w, ref a w≤1 := by
  have p := (sum_nonneg (s:=univ) fun i _ => a.pos i).trans a.sum
  refine ⟨fun w => div_nonneg (a.pos w) p,?_⟩
  unfold ref
  rw [← sum_div]
  exact (div_le_div_of_nonneg_right a.sum p).trans (div_self_le_one _)

/--
id: F6829
from: [I0817, F6828]
keywords: [reference candidate, agreement probability, upper bound]

At a fixed original result, the probability of retaining
that certificate on agreement is at most one.
-/
theorem cap (w : W) : ref a w≤1 :=
  (single_le_sum (f:=ref a) (fun i _ => (mass a).1 i) (mem_univ w)).trans (mass a).2

/--
id: F6830
from: [I0817, F6828, E05798]
keywords: [first matching continuation, original certificate, retry mass, geometric series]

For positive support the loop returns a matching key almost
surely, and the candidate probabilities are exactly ref.
The retained certificate comes from the original run.
-/
theorem stop (h : 0<a.p) :
    HasSum (fun n : ℕ => (1-a.p)^n*a.p) 1 ∧
    ∀ w, HasSum (fun n : ℕ => (1-a.p)^n*a.q w) (ref a w) := by
  have g := hasSum_geometric_of_lt_one (sub_nonneg.mpr a.cap) (sub_lt_self 1 h)
  rw [sub_sub_cancel] at g
  constructor
  · simpa only [inv_mul_cancel₀ h.ne'] using g.mul_right a.p
  intro w
  simpa only [ref,div_eq_inv_mul] using g.mul_right (a.q w)

/--
id: F6831
from: [I0817, F6801, F6830]
keywords: [expected retries, continuation cost, independent attempts, triggered rerun]

When the initial success mass triggering the loop is bounded
by the success probability of one attempt, expected extra
cost is bounded by the cost of one independent attempt.
-/
theorem price (h : 0<a.p) {x c : ℝ} (e : x≤a.p) (u : 0≤c) :
    HasSum (fun n : ℕ => (1-a.p)^n*(x*c)) (a.p⁻¹*(x*c)) ∧ a.p⁻¹*(x*c)≤c := by
  have g := hasSum_geometric_of_lt_one (sub_nonneg.mpr a.cap) (sub_lt_self 1 h)
  rw [sub_sub_cancel] at g
  refine ⟨g.mul_right _,?_⟩
  rw [inv_mul_le_iff₀ h]
  exact mul_le_mul_of_nonneg_right e u

end
end Akita.Q4RetryLaw
