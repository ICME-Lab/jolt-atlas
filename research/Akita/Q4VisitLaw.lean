import Akita.Q4Reference

/-! I0817. One question may use all earlier answers in its
test. Its checkpoint reference is fixed by the exterior of
the containing subtree. -/
namespace Akita.Q4VisitLaw
open Q4RetryLaw Q4Guarded Q4Tape Finset
open scoped Classical
noncomputable section

variable {Ω B W R : Type}

structure Visit (Ω B W : Type) where
  Answer : Type
  pool : Fintype Answer
  ne : Nonempty Answer
  draw : Draw Ω Answer
  owner : Ω → B
  seen : Ω → Prop
  bad : Ω → W → Answer → Prop
  fee : ℕ
  outer : Fixed draw owner
  first : Fixed draw seen
  prior : Fixed draw bad
  cost : letI := pool
    ∀ x w (s : Finset Answer), (∀ z ∈ s, bad x w z) → Suffix.bound denom fee s

attribute [instance] Visit.pool Visit.ne

/--
id: F6835
from: [I0817, F5891, F6784]
keywords: [weighted exchange, fresh answer, exterior, real expectation]

A score function may change with the exterior of the answer.
Its average on the full tape equals the average after a
fresh independent resampling at that address.
-/
theorem exchange [Fintype Ω] [Fintype R] (d : Draw Ω R) (f : Ω → R → ℝ)
    (e : Fixed d f) :
    (∑ x, f x (d.get x))*Fintype.card R=∑ x, ∑ r, f x r := by
  let g (u : Ω × R) := f u.1 (d.get u.1)
  have s := ((Q4Tape.flip d).sum_comp g).symm
  unfold Fixed at e
  simp only [Fintype.sum_prod_type,g,Q4Tape.flip,Equiv.coe_fn_mk,e,d.read,
    sum_const,card_univ,nsmul_eq_mul] at s
  rw [mul_comm,mul_sum]
  exact s

variable [Fintype W] (σ : B → Trial W) (a : Visit Ω B W)
def score (x : Ω) (r : a.Answer) :=
  if a.seen x then ∑ w, if a.bad x w r then ref (σ (a.owner x)) w else 0 else 0
def charge (x : Ω) : ℕ := if a.seen x then a.fee else 0

/--
id: F6836
from: [I0817, F6828, F6835]
keywords: [direct checkpoint, price mixture, fixed candidates, one question]

The loss for one question, averaged against an independent
reference subdistribution, fits its original price.
-/
theorem one (x : Ω) :
    (∑ r, score σ a x r)*denom≤(charge a x:ℝ)*Fintype.card a.Answer := by
  unfold score charge
  by_cases seen : a.seen x
  · simp only [if_pos seen]
    rw [sum_comm,sum_mul]
    let p := σ (a.owner x)
    have h (w : W) : (∑ r, if a.bad x w r then ref p w else 0)*denom≤
        ref p w*((a.fee:ℝ)*Fintype.card a.Answer) := by
      let s := univ.filter (a.bad x w)
      have e : (s.card:ℝ)*denom≤(a.fee:ℝ)*Fintype.card a.Answer := by
        exact_mod_cast (a.cost x w s fun _ t => (mem_filter.mp t).2)
      rw [← sum_filter,sum_const,nsmul_eq_mul,mul_comm _ (ref p w),mul_assoc]
      exact mul_le_mul_of_nonneg_left e ((mass p).1 _)
    apply (sum_le_sum (s:=univ) fun w _ => h w).trans
    rw [← sum_mul]
    exact mul_le_of_le_one_left (by positivity) (mass p).2
  simp [seen]

/--
id: F6837
from: [I0817, F6835, F6836]
keywords: [direct local cost, simultaneous candidates, expected visits, adaptive ordering]

The subdistribution may be different for every owner and
every exterior. Pay only for actual visits on the original run.
-/
theorem paid [Fintype Ω] :
    (∑ x, score σ a x (a.draw.get x))*denom≤∑ x, (charge a x:ℝ) := by
  have e : Fixed a.draw (score σ a) := by
    intro x z
    funext r
    simp only [score,a.first x z,a.outer x z,a.prior x z]
  apply le_of_mul_le_mul_right _ (show (0:ℝ)<Fintype.card a.Answer by positivity)
  rw [mul_right_comm,exchange a.draw (score σ a) e,sum_mul,sum_mul]
  exact sum_le_sum fun x _ => one σ a x

end
end Akita.Q4VisitLaw
